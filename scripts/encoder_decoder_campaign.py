#!/usr/bin/env python3
"""Resume the 80-job parameter-matched Transformer comparison on idle GPUs."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import threading
import time
import numpy as np
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_compact_models"))

from scripts import v771_campaign as jobs
from scripts.v710_regate_jobs import build_pools
from neural_network.cli.train import SIZE_PRESETS
from neural_network.config import TransformerConfig, tech_scope_vocab_size
from neural_network.data.dataset import validate_canonical_dataset
from neural_network.models.encoder_decoder import parameter_matched_config
from pycircuitsim.models.mosfet_bsimar_full import _load_artifacts
from main import evaluation_verdict

TECHS = ("tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16")
SIZES = ("small", "medium", "large", "xl")
ARMS = ("encoder-decoder", "decoder-only")
PILOT_CASES = (
    "nn_multi_tech_dc", "nn_multi_tech_tran", "nn_ac",
    "terminal_integrity", "nn_lifted_source_dc", "inverter_energy",
)


def campaign_environment() -> dict[str, str]:
    """Keep host setup while removing inherited numerical experiment knobs."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PYCIRCUITSIM_", "BSIMAR_", "V710_", "NN_"))}
    env.update(jobs.base_environment())
    env["MPLBACKEND"] = "Agg"
    return env


def run_job(
    name: str, command: list[str], env: dict[str, str], commit: str,
    validate: Callable[[], None] | None = None,
) -> None:
    """Pass the sanitized child environment unchanged and record stable knobs."""
    identity = {key: value for key, value in env.items()
                if key.startswith(("BSIMAR_", "V710_", "PYCIRCUITSIM_"))
                or key in (
                    "PYTHONPATH", "NGSPICE_BIN", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_WAIT_POLICY",
                    "KMP_BLOCKTIME", "PYTHONUNBUFFERED", "MPLBACKEND",
                )}
    jobs.run_job(name, command, env, commit, validate,
                 inherit_environment=False, environment_identity=identity)


@dataclass(frozen=True)
class TrainingJob:
    arm: str
    size: str
    tech: str
    device: str

    @property
    def stem(self) -> str:
        return f"{self.tech}_tff_{self.size}_{self.device}"

    @property
    def name(self) -> str:
        return f"train-{self.arm}-{self.stem}"


def training_inventory() -> list[TrainingJob]:
    """The four pilot jobs are part of the complete matrix, never extra jobs."""
    pilot = [TrainingJob(arm, "small", "tsmc5", device)
             for arm in ARMS for device in ("nmos", "pmos")]
    full = [TrainingJob(arm, size, tech, device)
            for size in SIZES for tech in TECHS
            for arm in ARMS for device in ("nmos", "pmos")]
    return pilot + [job for job in full if job not in pilot]


def training_command(job: TrainingJob, python: str, data: Path) -> list[str]:
    return [
        python, "-u", "-m", "neural_network.cli.train",
        "--model", "transformer", "--transformer-architecture", job.arm,
        "--size", job.size, "--tech-scope", job.tech,
        "--device-type", job.device, "--data", str(data / f"{job.tech}_dnf_{job.device}.npz"),
        "--seed", "42", "--swa-mode", "ema", "--cuda",
    ]


def validate_bundle(
    job: TrainingJob, run: Path, data: Path, commit: str,
) -> None:
    """Load the actual runtime bundle and verify training/data identities."""
    checkpoint = run / job.arm / "checkpoints" / f"{job.stem}_best.pt"
    model, _stats, _vocab, _columns = _load_artifacts(checkpoint)
    marker = json.loads(Path(str(checkpoint) + ".complete").read_text())
    training = marker.get("training", {})
    if (marker.get("architecture") != job.arm
            or training.get("training_commit") != commit
            or training.get("training_dirty") is not False
            or training.get("seed") != 42):
        raise ValueError(f"training identity mismatch: {job.name}")
    dataset = data / f"{job.tech}_dnf_{job.device}.npz"
    completion = dataset.with_suffix(".npz.complete")
    original = json.loads(completion.read_text())
    if (marker.get("dataset") != dataset.name
            or marker.get("dataset_sha256") != original["dataset_sha256"]
            or marker.get("dataset_source_commit") != original["source_commit"]
            or marker.get("dataset_completion_marker_sha256") != jobs.sha256(completion)):
        raise ValueError(f"dataset identity mismatch: {job.name}")
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if actual != marker.get("parameter_count"):
        raise ValueError(f"parameter-count mismatch: {job.name}")
    if job.arm == "encoder-decoder":
        expected = parameter_matched_config(
            TransformerConfig(**SIZE_PRESETS[("transformer", job.size)]),
            tech_scope_vocab_size(job.tech),
        )
        if abs(actual - expected.parameter_budget) / expected.parameter_budget > 0.01:
            raise ValueError(f"parameter budget mismatch: {job.name}")


def idle_gpu(uuid: str) -> bool:
    occupants = subprocess.check_output([
        "nvidia-smi", f"--id={uuid}", "--query-compute-apps=pid",
        "--format=csv,noheader",
    ], text=True).strip()
    memory = int(subprocess.check_output([
        "nvidia-smi", f"--id={uuid}", "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    ], text=True).strip())
    return not occupants and memory < 500


def train_wave(
    inventory: list[TrainingJob], run: Path, data: Path, commit: str,
    python: str, env: dict[str, str], gpu_uuids: list[str],
) -> None:
    """Wait for idle hardware, retaining each failed attempt without retries."""
    pending: Queue[TrainingJob] = Queue()
    for job in inventory:
        record = jobs.STATE / "jobs" / f"{job.name}.json"
        if record.exists():
            previous = json.loads(record.read_text())
            if previous.get("status") == "complete":
                validate_bundle(job, run, data, commit)
                continue
            if previous.get("status") == "failed":
                raise RuntimeError(f"failed job requires diagnosis before resume: {job.name}")
            if previous.get("status") == "running" and Path(f"/proc/{previous['pid']}").exists():
                raise RuntimeError(f"previous worker is still alive: {job.name}")
        pending.put(job)
    errors: list[str] = []
    stop = threading.Event()

    def worker(uuid: str) -> None:
        try:
            while not stop.is_set() and not pending.empty():
                jobs.assert_source(commit)
                if not idle_gpu(uuid):
                    stop.wait(30)
                    continue
                try:
                    job = pending.get_nowait()
                except Empty:
                    return
                directory = run / job.arm / "checkpoints"
                directory.mkdir(parents=True, exist_ok=True)
                # Another cooperating campaign may claim the GPU between
                # polls. Recheck immediately before dispatching our worker.
                if not idle_gpu(uuid):
                    pending.put(job)
                    continue
                run_job(
                    job.name, training_command(job, python, data),
                    {**env, "CUDA_VISIBLE_DEVICES": uuid,
                     "BSIMAR_CHECKPOINT_DIR": str(directory)}, commit,
                    lambda: validate_bundle(job, run, data, commit),
                )
                pending.task_done()
        except Exception as exc:
            errors.append(str(exc))
            stop.set()

    with ThreadPoolExecutor(max_workers=len(gpu_uuids)) as pool:
        futures = [pool.submit(worker, uuid) for uuid in gpu_uuids]
        while any(not future.done() for future in futures):
            jobs.write_json(run / "state.json", {
                "stage": "training", "status": "running" if any(
                    json.loads(path.read_text()).get("status") == "running"
                    for path in (jobs.STATE / "jobs").glob("train-*.json")
                ) else "waiting_for_idle_gpu",
                "source_commit": commit, "updated_at": jobs.timestamp(),
                "pending_in_wave": pending.qsize(), "gpu_uuids": gpu_uuids,
                "supervisor_pid": os.getpid(),
            })
            time.sleep(30)
        for future in futures:
            future.result()
    if errors:
        raise RuntimeError("\n".join(errors))


def evaluate(
    run: Path, data: Path, commit: str, dataset_commit: str,
    python: str, env: dict[str, str], parallel: int, *, pilot: bool,
) -> None:
    phase = "pilot" if pilot else "full"
    lists = run / phase / "job_lists"
    command = [python, "scripts/v710_regate_jobs.py", str(lists), "--tag", "tff"]
    if pilot:
        command += ["--size", "small", "--tech", "TSMC5", "--omp", "1",
                    "--case", *PILOT_CASES]
    run_job(f"inventory-{phase}", command, env, commit)
    for arm in ARMS:
        verdict = 0
        for pool in ("clean", "canary", "simple_v2"):
            output = run / arm / "evaluation" / phase / pool
            gate_env = {
                **env, "BSIMAR_CHECKPOINT_DIR": str(run / arm / "checkpoints"),
                "NN_PY": python, "PAR": str(parallel),
                "JOBS": str(lists / f"jobs_{pool}.txt"),
                "V710_OUT": str(output), "V710_SCRATCH": str(output / "artifacts"),
                "V710_MANIFEST": str(output / "campaign_manifest.json"),
                "V710_DATASET_SOURCE_COMMIT": dataset_commit,
                "V710_EVALUATION_RUNTIME_COMMIT": commit,
                "V710_TRAINING_SOURCE_COMMIT": commit,
            }
            jobs.write_json(run / "state.json", {
                "stage": f"evaluation_{phase}", "status": "running",
                "arm": arm, "pool": pool, "source_commit": commit,
                "supervisor_pid": os.getpid(), "updated_at": jobs.timestamp(),
            })
            run_job(f"evaluate-{phase}-{arm}-{pool}",
                         ["bash", "scripts/v710_regate.sh"], gate_env, commit)
            run_job(f"collect-{phase}-{arm}-{pool}", [python,
                "scripts/v710_regate_collect.py", "--root", str(output),
                "--require-manifest"], env, commit)
            verdict = max(verdict, evaluation_verdict(output, lists / f"jobs_{pool}.txt"))
        jobs.write_json(run / arm / f"{phase}_verdict.json", {
            "verdict": verdict, "source_commit": commit,
            "scope": phase, "completed_at": jobs.timestamp(),
            "meaning": "complete pass" if verdict == 0 else "complete campaign with scientific failures/errors",
        })


def preflight(run: Path, data: Path, commit: str, python: str) -> str:
    """Freeze full data provenance and the complete comparison denominator."""
    datasets = {}
    for tech in TECHS:
        for device in ("nmos", "pmos"):
            path = data / f"{tech}_dnf_{device}.npz"
            validate_canonical_dataset(path)
            datasets[path.name] = json.loads(path.with_suffix(".npz.complete").read_text())
            with np.load(path, allow_pickle=False) as arrays:
                datasets[path.name]["osdi_sha256"] = str(arrays["meta_osdi_sha256"].item())
    commits = {marker["source_commit"] for marker in datasets.values()}
    if len(commits) != 1:
        raise ValueError("campaign requires one preserved dataset source commit")
    osdi = ROOT / "external_compact_models/bsim_cmg/build/osdi/bsimcmg.osdi"
    osdi_hash = jobs.sha256(osdi)
    if any(marker["osdi_sha256"] != osdi_hash for marker in datasets.values()):
        raise ValueError("dataset OSDI differs from the circuit reference binary")
    inventory = training_inventory()
    gate_counts = {name: len([line for line in lines if line.split()[0] == "tff"])
                   for name, lines in build_pools().items()}
    identity = {
        "source_commit": commit, "dataset_source_commit": next(iter(commits)),
        "python": python, "datasets": datasets, "osdi_sha256": osdi_hash,
        "training_jobs": [{"name": job.name, "command": training_command(job, python, data)}
                          for job in inventory],
        "gate_jobs_per_arm": gate_counts, "parameter_tolerance": 0.01,
    }
    manifest = run / "inventory.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("campaign inventory drift; use a new run directory")
    if not manifest.exists():
        jobs.write_json(manifest, identity)
    return next(iter(commits))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results/campaign")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results/data")
    parser.add_argument("--gpus", nargs="+", default=["0", "2", "3", "4"])
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    run, data = args.run_dir.resolve(), args.data_dir.resolve()
    if not run.is_relative_to(ROOT / "results") or args.parallel < 1:
        parser.error("run directory must be under results/ and parallel must be positive")
    if len(set(args.gpus)) != len(args.gpus) or any(not gpu.isdigit() for gpu in args.gpus):
        parser.error("GPU IDs must be unique physical numeric indices")
    if args.status:
        print((run / "state.json").read_text() if (run / "state.json").exists() else "not started")
        return 0
    commit = jobs.git("rev-parse", "HEAD")
    jobs.assert_source(commit)
    run.mkdir(parents=True, exist_ok=True)
    jobs.STATE, jobs.DATA = run / "jobs_state", data
    env = campaign_environment()
    env["BSIMAR_DATA_DIR"] = str(data)
    with (run / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            dataset_commit = preflight(run, data, commit, sys.executable)
            run_job("geometry-preflight", [sys.executable,
                "tests/single_devices/verify_data_geometry_coverage.py",
                "--data-dir", str(data)], env, commit)
            if args.preflight_only:
                print("PREFLIGHT: 10 datasets; 40 candidates; 40 controls; "
                      "full clean/canary/simple-v2 inventory frozen", flush=True)
                return 0
            uuids = [subprocess.check_output([
                "nvidia-smi", f"--id={gpu}", "--query-gpu=uuid", "--format=csv,noheader",
            ], text=True).strip() for gpu in args.gpus]
            if any(not uuid.startswith("GPU-") or "\n" in uuid for uuid in uuids):
                raise ValueError("cannot identify selected GPUs")
            inventory = training_inventory()
            train_wave(inventory[:4], run, data, commit, sys.executable, env, uuids)
            evaluate(run, data, commit, dataset_commit, sys.executable, env,
                     args.parallel, pilot=True)
            train_wave(inventory[4:], run, data, commit, sys.executable, env, uuids)
            for job in inventory:
                validate_bundle(job, run, data, commit)
            evaluate(run, data, commit, dataset_commit, sys.executable, env,
                     args.parallel, pilot=False)
            jobs.write_json(run / "state.json", {
                "stage": "evaluation", "status": "complete",
                "source_commit": commit, "completed_at": jobs.timestamp(),
                "next": "analyze paired reports; no automatic model promotion",
            })
            return 0
        except Exception as exc:
            jobs.write_json(run / "state.json", {
                "status": "failed", "error": str(exc), "source_commit": commit,
                "updated_at": jobs.timestamp(), "supervisor_pid": os.getpid(),
            })
            print(f"CAMPAIGN ERROR: {exc}", file=sys.stderr, flush=True)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
