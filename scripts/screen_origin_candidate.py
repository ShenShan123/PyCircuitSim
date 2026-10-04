#!/usr/bin/env python3
"""Prepare and compare the fixed 648-point NGSPICE signed-drain-origin screen."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from tests.common.base import NGSPICE_BIN, OSDI_PATH
from tests.common.circuit_benchmarks import BENCH, bench_variant, get_baked_modelcard, run_ngspice_wrdata
from tests.common.terminal_integrity import (
    AC_FREQUENCY_HZ, TerminalBias, TerminalSweep, _body, _reference_ac_currents,
    render_terminal_ac_decks, render_terminal_sweep_decks,
)
from neural_network.config import local_variant_code
from neural_network.data.dataset import _sha256
from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF, PMOS_DNF, _load_artifacts


REFERENCE_CONTRACT = "signed-origin-648-v1"
CURRENT_QUANTUM = 2.0**-42
DRAINS = (-.005, -.001, -.0001, -.00001, 0., .00001, .0001, .001, .005)
TEMPERATURES = (-25., 27., 125.)


def inventory() -> list[dict[str, Any]]:
    """Keep the interpolated 18nm/NFIN3 counterexample in the fixed denominator."""
    rows = []
    for tech in ("TSMC5", "TSMC12"):
        for device in ("nmos", "pmos"):
            base = BENCH[tech]
            sign = 1 if device == "nmos" else -1
            length = base.l_nmos if device == "nmos" else base.l_pmos
            for geometry, length, nfin in (("trained", length, 2), ("interpolated", 18e-9, 3)):
                for temperature in TEMPERATURES:
                    for gate in (0., .5, 1.):
                        for drain in DRAINS:
                            rows.append(dict(tech=tech, device=device, geometry=geometry,
                                L=length, NFIN=nfin, temp_c=temperature, gate_fraction=gate,
                                vd=sign*drain, vg=sign*gate*base.vdd, vt=base.vt))
    return rows


def _bench(row: dict[str, Any]) -> Any:
    return bench_variant(BENCH[row["tech"]], nfin=row["NFIN"],
                         l_nmos=row["L"], l_pmos=row["L"], temperature_c=row["temp_c"])


def source_snapshot() -> dict[str, str]:
    files = (Path(__file__), ROOT/"tests/common/base.py", ROOT/"tests/common/circuit_benchmarks.py",
             ROOT/"tests/common/terminal_integrity.py", ROOT/"tests/common/simple_circuit_harness.py",
             ROOT/"external_compact_models/bsim_cmg/tests/helpers.py",
             ROOT/"external_compact_models/bsim_cmg/pycmg/tech.py",
             ROOT/"external_compact_models/bsim_cmg/pycmg/parser.py",
             ROOT/"circuit_templates/L0_devices/mosfet.spice.tmpl")
    return {str(path.relative_to(ROOT)): _sha256(path) for path in files}


def reference_point(job: dict[str, Any]) -> dict[str, Any]:
    """Each point uses fresh NGSPICE processes with deterministic independent decks."""
    row, folder, card = job["row"], Path(job["folder"]), Path(job["card"])
    bt = _bench(row)
    sweep = TerminalSweep("origin", "g", row["vg"], row["vg"]+2e-6, 1e-6,
                          row["vd"], row["vg"], 0., 0.)
    _, deck, analysis = render_terminal_sweep_decks(bt, row["device"], sweep, baked_lib=card, level=75)
    values = run_ngspice_wrdata(_body(deck), "i(Vd) i(Vg) i(Vs) i(Vb)", folder, "op",
                                "set numdgt=17\n"+analysis)
    if values.shape != (3, 8) or not np.isfinite(values).all():
        raise ValueError(f"invalid origin DC reference grid at {folder}")
    if not np.allclose(values[:, 0], row["vg"]+np.arange(3)*1e-6, rtol=0, atol=1e-12):
        raise ValueError(f"origin DC reference started at a different bias at {folder}")
    current = -values[0, 1::2]
    columns = []
    for terminal in ("d", "g", "s", "b"):
        _, deck, analysis = render_terminal_ac_decks(bt, row["device"],
            TerminalBias("origin", row["vd"], row["vg"], 0., 0.), terminal,
            baked_lib=card, level=75)
        columns.append(_reference_ac_currents(deck, "set numdgt=17\n"+analysis, folder, terminal))
    admittance = np.stack(columns, axis=1)
    return dict(current=current, conductance=admittance.real,
                capacitance=admittance.imag/(2*np.pi*AC_FREQUENCY_HZ))


def validate_reference_payload(manifest: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    if (manifest.get("contract") != REFERENCE_CONTRACT or manifest.get("status") != "COMPLETE"
            or manifest.get("rows") != inventory() or manifest.get("points") != 648
            or manifest.get("terminal_order") != ["d", "g", "s", "b"]
            or manifest.get("current_convention") != "positive-leaving"
            or manifest.get("ac_frequency_hz") != AC_FREQUENCY_HZ):
        raise ValueError("origin reference inventory or physical contract changed")
    for name, shape in (("current", (648, 4)), ("conductance", (648, 4, 4)), ("capacitance", (648, 4, 4))):
        values = arrays.get(name)
        if values is None or values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError(f"origin reference {name} is incomplete or non-finite")


def load_reference(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    marker = json.loads(Path(str(path)+".complete").read_text())
    if not isinstance(marker, dict) or marker.get("manifest_sha256") != _sha256(path):
        raise ValueError("origin reference manifest checksum mismatch")
    manifest = json.loads(path.read_text())
    npz = path.with_suffix(".npz")
    if manifest.get("array_sha256") != _sha256(npz):
        raise ValueError("origin reference array checksum mismatch")
    if manifest.get("source_sha256") != source_snapshot():
        raise ValueError("origin reference evaluator source changed; prepare a new reference")
    if manifest.get("osdi_sha256") != _sha256(OSDI_PATH) or manifest.get("ngspice_sha256") != _sha256(Path(NGSPICE_BIN)):
        raise ValueError("origin reference OSDI/NGSPICE binary changed")
    cards = manifest.get("modelcard_sha256")
    if not isinstance(cards, dict) or not cards or any(_sha256(Path(name)) != digest for name, digest in cards.items()):
        raise ValueError("origin reference modelcard changed")
    with np.load(npz, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    validate_reference_payload(manifest, arrays)
    return manifest, arrays


def prepare(output: Path, workers: int, diagnostic: bool) -> None:
    if output.exists():
        load_reference(output)
        print(json.dumps(dict(status="COMPLETE", points=648, reused=True, manifest=str(output))))
        return
    if output.with_suffix(".npz").exists() or Path(str(output)+".complete").exists():
        raise FileExistsError("incomplete reference artifacts exist; use a new output path")
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if dirty and not diagnostic:
        raise ValueError("dirty-source reference preparation requires explicit --diagnostic")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources, osdi, ngspice = source_snapshot(), _sha256(OSDI_PATH), _sha256(Path(NGSPICE_BIN))
    rows = inventory()
    evidence = output.with_suffix("")
    evidence.mkdir(parents=True, exist_ok=False)
    cards, jobs = {}, []
    for index, row in enumerate(rows):
        bt = _bench(row)
        baked = get_baked_modelcard(bt, row["NFIN"], evidence/"cards").resolve()
        profile = bt.profile
        source_cards = (profile.get_nmos_modelcard(profile.get_vt_pair(bt.effective_nmos_vt), row["L"], row["NFIN"]),
                        profile.get_pmos_modelcard(profile.get_vt_pair(bt.effective_pmos_vt), row["L"], row["NFIN"]))
        for path in (*source_cards, baked):
            digest = _sha256(path)
            previous = cards.setdefault(str(path.resolve()), digest)
            if previous != digest:
                raise ValueError("modelcard changed while preparing the origin inventory")
        jobs.append(dict(row=row, card=str(baked), folder=str(evidence/f"point_{index:04d}")))
    results = []
    if workers == 1:
        for index, result in enumerate(map(reference_point, jobs)):
            results.append(result)
            if (index+1) % 27 == 0:
                print(f"ORIGIN REFERENCE {index+1}/648", flush=True)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            for index, result in enumerate(pool.imap(reference_point, jobs, chunksize=1)):
                results.append(result)
                if (index+1) % 27 == 0:
                    print(f"ORIGIN REFERENCE {index+1}/648", flush=True)
    if (source_snapshot() != sources or _sha256(OSDI_PATH) != osdi or _sha256(Path(NGSPICE_BIN)) != ngspice
            or any(_sha256(Path(name)) != digest for name, digest in cards.items())):
        raise ValueError("origin reference source, binary or modelcard changed during preparation")
    arrays = {name: np.stack([result[name] for result in results]).astype(np.float64)
              for name in ("current", "conductance", "capacitance")}
    manifest = dict(contract=REFERENCE_CONTRACT, status="COMPLETE", points=648, rows=rows,
        terminal_order=["d", "g", "s", "b"], current_convention="positive-leaving",
        ac_frequency_hz=AC_FREQUENCY_HZ, source_commit=commit, source_dirty=dirty,
        diagnostic=diagnostic, source_sha256=sources, osdi_sha256=osdi,
        ngspice_sha256=ngspice, modelcard_sha256=cards, workers=workers,
        evidence_role="fixed diagnostic reference; never gradient-training data")
    validate_reference_payload(manifest, arrays)
    np.savez_compressed(output.with_suffix(".npz"), **arrays)
    manifest["array_sha256"] = _sha256(output.with_suffix(".npz"))
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)+"\n")
    Path(str(output)+".complete").write_text(json.dumps(dict(manifest_sha256=_sha256(output))))
    load_reference(output)
    print(json.dumps(dict(status="COMPLETE", points=648, manifest=str(output))), flush=True)


def summarize(rows: list[dict[str, Any]], reference: dict[str, np.ndarray],
              predictions: dict[str, dict[str, np.ndarray]], floor: float) -> dict[str, Any]:
    failures = []
    resolved = np.abs(reference["conductance"][:, 0, 0]) > floor
    positive = reference["conductance"][:, 0, 0] > floor
    on = np.asarray([row["gate_fraction"] == 1. for row in rows])
    base, candidate = predictions["control"], predictions["candidate"]
    new_negative = on & positive & (base["conductance"][:, 0, 0] >= 0) & (candidate["conductance"][:, 0, 0] < 0)
    for index in np.flatnonzero(new_negative):
        row = rows[index]
        failures.append(dict(index=int(index), **row, reference_gds_s=float(reference["conductance"][index, 0, 0]),
            control_gds_s=float(base["conductance"][index, 0, 0]), candidate_gds_s=float(candidate["conductance"][index, 0, 0])))
    groups, unavailable = [], []
    for tech in ("TSMC5", "TSMC12"):
        for device in ("nmos", "pmos"):
            for geometry in ("trained", "interpolated"):
                for temp in TEMPERATURES:
                    mask = np.asarray([row["tech"] == tech and row["device"] == device and row["geometry"] == geometry
                                       and row["temp_c"] == temp for row in rows])
                    local_on = mask & on
                    zero = local_on & np.asarray([row["vd"] == 0 for row in rows])
                    resolved_on = local_on & resolved
                    if mask.sum() != 27 or zero.sum() != 1:
                        raise ValueError("origin scoring denominator is incomplete")
                    record = dict(tech=tech, device=device, geometry=geometry, temp_c=temp, points=27,
                                  resolved_on_gds_points=int(resolved_on.sum()),
                                  positive_resolved_on_gds_points=int((local_on & positive).sum()), predictions={})
                    if not resolved_on.any():
                        unavailable.append(f"{tech}/{device}/{geometry}/{temp:g}C: no resolved on-state reference gds")
                    for arm, prediction in predictions.items():
                        current_error = np.abs(prediction["current"]-reference["current"])
                        conductance_error = np.abs(prediction["conductance"]-reference["conductance"])
                        capacitance_error = np.abs(prediction["capacitance"]-reference["capacitance"])
                        denominator = np.maximum(np.abs(reference["current"][local_on]), 200*CURRENT_QUANTUM)
                        record["predictions"][arm] = dict(
                            terminal_current_mae_a=current_error[mask].mean(axis=0).tolist(),
                            terminal_current_max_error_a=current_error[mask].max(axis=0).tolist(),
                            on_current_max_scaled_error=float(np.max(current_error[local_on]/denominator)),
                            zero_vds_id_error_a=float(current_error[zero, 0][0]),
                            on_gds_max_abs_error_s=float(conductance_error[local_on, 0, 0].max()),
                            on_gds_max_relative_error=(float(np.max(conductance_error[resolved_on, 0, 0]
                                /np.abs(reference["conductance"][resolved_on, 0, 0]))) if resolved_on.any() else None),
                            conductance_entry_max_error_s=conductance_error[mask].max(axis=0).tolist(),
                            capacitance_entry_max_error_f=capacitance_error[mask].max(axis=0).tolist(),
                            negative_resolved_on_gds=int((local_on & positive & (prediction["conductance"][:, 0, 0] < 0)).sum()))
                    groups.append(record)
    reasons = ([f"{len(failures)} new negative resolved on-state origin gds points"] if failures else [])+unavailable
    return dict(status="REJECTED" if reasons else "SCREEN_PASS", points=648, groups=groups,
                new_negative_on_state_gds_points=len(failures), failures=failures,
                rejection_reasons=reasons,
                qualification_passed=False, convergence="NOT_APPLICABLE: fixed-bias diagnostics, no NN circuit solve",
                next_requirement="Derivative/value-tail screens and the full 92-job/366-row pilot inventory remain required.")


def compare(reference_path: Path, control_dir: Path, candidate_dir: Path, output: Path, floor: float) -> None:
    manifest, reference = load_reference(reference_path)
    reference_digest = _sha256(reference_path)
    runtime_files = [ROOT/name for name in (
        'pycircuitsim/models/mosfet_directnet_full.py',
        'external_compact_models/neural_network/models/direct_net.py',
        'external_compact_models/neural_network/data/normalize.py',
        'external_compact_models/neural_network/config.py',
    )]
    runtime_hashes = {str(path.relative_to(ROOT)): _sha256(path) for path in runtime_files}
    rows = manifest["rows"]
    predictions = {arm: {name: np.empty_like(values) for name, values in reference.items()}
                   for arm in ("control", "candidate")}
    bundle_hashes = {}
    for tech in ("TSMC5", "TSMC12"):
        for device in ("nmos", "pmos"):
            stem = f"{tech.lower()}_dnf_medium_{device}"
            for arm, directory in (("control", control_dir), ("candidate", candidate_dir)):
                path = directory/f"{stem}_best.pt"
                _, _, _, _ = _load_artifacts(path)
                marker_path = Path(str(path)+".complete")
                marker = json.loads(marker_path.read_text())
                if marker.get("training", {}).get("tech_scope") != tech.lower():
                    raise ValueError(f"{arm} bundle technology does not match {tech}")
                for artifact in (path, marker_path, path.parent/marker["normalization"]):
                    bundle_hashes[str(artifact.resolve())] = _sha256(artifact)
                model_class = NMOS_DNF if device == "nmos" else PMOS_DNF
                for index, row in enumerate(rows):
                    if row["tech"] != tech or row["device"] != device:
                        continue
                    model = model_class("M", ["d", "g", "s", "b"], str(path), row["L"], row["NFIN"],
                        temperature=round(row["temp_c"]+273.15, 12),
                        tech_code=local_variant_code(tech.lower(), tech.lower(), row["vt"]))
                    model.require_capacitance_jacobians()
                    voltage = dict(d=row["vd"], g=row["vg"], s=0., b=0.)
                    currents, conductance = model.get_terminal_stamp(voltage)
                    _, capacitance = model.get_charge_stamp(voltage)
                    for name, values in (("current", currents), ("conductance", conductance), ("capacitance", capacitance)):
                        if not np.isfinite(values).all():
                            raise FloatingPointError(f"nonfinite {arm} {name} at origin point {index}")
                        predictions[arm][name][index] = values
            print(f"ORIGIN COMPARED {tech}/{device}", flush=True)
    if any(_sha256(Path(path)) != digest for path, digest in bundle_hashes.items()):
        raise ValueError("origin comparison bundle changed during evaluation")
    if any(_sha256(ROOT/path) != digest for path, digest in runtime_hashes.items()):
        raise ValueError("origin comparison runtime changed during evaluation")
    load_reference(reference_path)
    if _sha256(reference_path) != reference_digest:
        raise ValueError("origin reference changed during comparison")
    report = summarize(rows, reference, predictions, floor)
    np.savez_compressed(output.with_suffix(".npz"), **{
        f"{arm}_{name}": values for arm, values_by_name in predictions.items() for name, values in values_by_name.items()})
    report.update(reference_manifest=str(reference_path.resolve()), reference_manifest_sha256=reference_digest,
                  bundle_sha256=bundle_hashes, source_sha256=_sha256(Path(__file__)),
                  predictions_sha256=_sha256(output.with_suffix(".npz")), resolved_gds_floor_s=floor,
                  runtime_sha256=runtime_hashes,
                  evaluation_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  torch_version=torch.__version__, numpy_version=np.__version__,
                  current_relative_floor_a=200*CURRENT_QUANTUM,
                  inference=dict(device="cpu", torch_threads=1, omp_threads=1, mkl_threads=1))
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps(dict(status=report["status"], points=648,
        new_negative_on_state_gds_points=report["new_negative_on_state_gds_points"], report=str(output))), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="prepare or checksum-validate the fixed NGSPICE reference")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--workers", type=int, default=1)
    prep.add_argument("--diagnostic", action="store_true", help="allow dirty source with exact source hashes; never training data")
    scoring = commands.add_parser("compare", help="compare complete medium DirectNet control/candidate bundles")
    scoring.add_argument("--reference", type=Path, required=True)
    scoring.add_argument("--control-dir", type=Path, required=True)
    scoring.add_argument("--candidate-dir", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--resolved-gds-floor", type=float, default=1e-9,
                         help="A/V; preserves the V7.7.7 resolved-positive sign guard")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT/"results") or args.output.suffix != ".json":
        parser.error("output must be a JSON path under results/")
    if args.command == "prepare" and args.workers < 1:
        parser.error("workers must be positive")
    if args.command == "compare":
        if not np.isfinite(args.resolved_gds_floor) or args.resolved_gds_floor <= 0:
            parser.error("resolved-gds-floor must be finite and positive")
        if args.output.exists() or args.output.with_suffix(".npz").exists():
            raise FileExistsError("use a new origin comparison output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    try:
        if args.command == "prepare":
            prepare(args.output, args.workers, args.diagnostic)
        else:
            compare(args.reference, args.control_dir, args.candidate_dir, args.output, args.resolved_gds_floor)
    except Exception as exc:
        failure = args.output.with_suffix(".failure.json")
        if not failure.exists():
            failure.write_text(json.dumps(dict(status="ERROR", points_expected=648, error_type=type(exc).__name__,
                message=str(exc), qualification_passed=False, convergence="NOT_APPLICABLE: no NN circuit solve"), indent=2)+"\n")
        print(json.dumps(dict(status="ERROR", message=str(exc), report=str(failure))), flush=True)
        return 2
    if args.command == "compare":
        return 1 if json.loads(args.output.read_text())["status"] == "REJECTED" else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
