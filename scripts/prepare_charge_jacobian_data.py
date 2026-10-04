#!/usr/bin/env python3
"""Prepare FD-checked OSDI charge derivatives on a current sidecar's O rows.

Each label is the imaginary part of OSDI's Schur-condensed admittance
``G + jC`` at omega = 1 rad/s, ordered D/G/S/B in the source-relative frame,
i.e. ``dq_row/dV_column`` for the same ``qd/qg/qs/qb`` opvars the parent
stores. Every label is compared with a central difference of those charges;
a single disagreement fails the whole sidecar. Rows within one step of
Vds = 0 are kept for identity but excluded from checking and supervision.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "external_compact_models/bsim_cmg", ROOT / "external_compact_models", ROOT):
    sys.path.insert(0, str(directory))

from neural_network.config import CODE_TO_TECH_VARIANT
from neural_network.data.charge_jacobian import (
    CHARGE_JACOBIAN_CONTRACT, charge_label_mismatch, load_charge_jacobian, origin_ambiguous,
    validate_charge_jacobians,
)
from neural_network.data.current_jacobian import TERMINALS, load_current_jacobian
from neural_network.data.dataset import _sha256, validate_canonical_dataset
from neural_network.data.sampling import _groups
from pycmg.nn_config import OSDI_PATH, TECH_CONFIGS
from pycmg.nn_generate import _create_model_and_instance

CHARGES = ("qd", "qg", "qs", "qb")
NODES = ("d", "g", "s", "e")


def charge_jacobian(instance: Any, voltages: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return stored-convention charges, condensed dq/dV and its central difference."""
    vd, vg, vs, vb = map(float, voltages)
    bias = dict(d=vd - vs, g=vg - vs, s=0.0, e=vb - vs)
    values = instance.eval_dc(bias)
    charges = np.asarray([values[name] for name in CHARGES], dtype=np.float64)
    simulation = instance._sim
    external, internal = simulation.terminal_indices, simulation.internal_indices
    names = [simulation.node_names[index] for index in external]
    if len(names) != 4 or set(names) != set(NODES):
        raise ValueError(f"unexpected OSDI terminal mapping: {names}")
    conductance = instance._build_full_jacobian(simulation, simulation.jacobian_resist)
    capacitance = instance._build_full_jacobian(simulation, simulation.jacobian_react)
    admittance = instance._schur_condense(conductance + 1j * capacitance, external, internal)
    if admittance is None or not np.isfinite(admittance).all():
        raise ValueError("singular or non-finite OSDI reactive condensation")
    order = [names.index(name) for name in NODES]
    matrix = np.asarray(np.imag(admittance)[np.ix_(order, order)], dtype=np.float64)
    difference = np.empty((4, 4), dtype=np.float64)
    for column, node in enumerate(NODES):
        high, low = dict(bias), dict(bias)
        high[node] += step
        low[node] -= step
        upper, lower = instance.eval_dc(high), instance.eval_dc(low)
        difference[:, column] = [(upper[name] - lower[name]) / (2 * step) for name in CHARGES]
    return charges, matrix, difference


def evaluate_group(job: dict[str, Any]) -> dict[str, Any]:
    """Own one evaluator; return labels in the job's row order."""
    config = TECH_CONFIGS[job["tech"]]
    nfin, length, temperature = map(float, job["geometry"][:3])
    built = _create_model_and_instance(config, job["device"], job["variant"], length, nfin, temperature)
    if built is None:
        raise ValueError("OSDI rejected a frozen parent geometry")
    _, instance, process = built
    expected = np.asarray([nfin, length, temperature, *process.as_array()])
    if not np.allclose(job["geometry"], expected, rtol=1e-12, atol=1e-18):
        raise ValueError("charge evaluator process fingerprint differs from parent")
    card = Path(config.resolve_modelcard(job["device"], job["variant"], length, nfin)).resolve()
    digest = _sha256(card)
    if digest not in job["parent_card_hashes"]:
        raise ValueError("charge evaluator modelcard differs from frozen parent")
    labels, differences = [], []
    for voltages, stored in zip(job["inputs"], job["stored_charges"]):
        charges, matrix, difference = charge_jacobian(instance, voltages, job["step"])
        # Parent stores qd, qg, qb; qs is reconstructed analytically.
        if np.any(np.abs(charges[[0, 1, 3]] - stored) > 1e-24 + 1e-7 * np.abs(stored)):
            raise ValueError("re-evaluated charges differ from the immutable parent row")
        labels.append(matrix)
        differences.append(difference)
    return dict(positions=job["positions"], labels=np.asarray(labels), differences=np.asarray(differences),
                card=str(card), card_sha256=digest)


def evaluate_groups(jobs: list[dict[str, Any]], workers: int) -> Iterator[dict[str, Any]]:
    if workers == 1:
        yield from map(evaluate_group, jobs)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            yield from pool.imap(evaluate_group, jobs, chunksize=1)


def _commit_state() -> tuple[str, bool]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                         cwd=ROOT, text=True).strip())
    return commit, dirty


def prepare(args: argparse.Namespace) -> None:
    parent, current_path, output = args.parent.resolve(), args.current_jacobian.resolve(), args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        raise ValueError("charge-Jacobian sidecars must be under results/")
    if output.exists() or output.with_suffix(output.suffix + ".complete").exists():
        raise FileExistsError("use a new isolated charge-Jacobian output path")
    validate_canonical_dataset(parent)
    commit, dirty = _commit_state()
    if dirty and not args.diagnostic:
        raise ValueError("canonical charge labels require a clean committed tree")
    current = load_current_jacobian(current_path, parent)
    if current.metadata.get("tech") != args.tech or current.metadata.get("device") != args.device:
        raise ValueError("current sidecar technology or polarity differs")
    with np.load(parent, allow_pickle=False) as source:
        arrays = {key: source[key] for key in ("row_ids", "inputs", "outputs", "geometry",
                                               "meta_osdi_sha256", "meta_modelcard_sha256_json")}
    if _sha256(Path(OSDI_PATH)) != str(arrays["meta_osdi_sha256"]):
        raise ValueError("charge evaluator OSDI differs from frozen parent")
    variant_path = parent.with_name(parent.stem + "_tech_variant_labels.npy")
    codes = np.load(variant_path, allow_pickle=False)
    order = np.argsort(arrays["row_ids"])
    selected = order[np.searchsorted(arrays["row_ids"][order], current.row_ids)]
    if not np.array_equal(arrays["row_ids"][selected], current.row_ids):
        raise ValueError("current sidecar rows are absent from the parent")
    groups = _groups(np.column_stack([codes[selected], arrays["geometry"][selected, :3]]))
    if args.diagnostic_groups:
        groups = groups[:args.diagnostic_groups]
    parent_cards = frozenset(json.loads(str(arrays["meta_modelcard_sha256_json"])).values())
    jobs = []
    for positions in groups:
        rows = selected[positions]
        jobs.append(dict(tech=args.tech, device=args.device,
                         variant=CODE_TO_TECH_VARIANT[int(codes[rows[0]])][1],
                         geometry=arrays["geometry"][rows[0]].copy(), inputs=arrays["inputs"][rows, :4],
                         stored_charges=arrays["outputs"][rows, 3:6], positions=positions,
                         parent_card_hashes=parent_cards, step=args.step))
    labels = np.full((len(selected), 4, 4), np.nan)
    differences = np.full_like(labels, np.nan)
    cards: dict[str, str] = {}
    for index, result in enumerate(evaluate_groups(jobs, args.workers)):
        labels[result["positions"]] = result["labels"]
        differences[result["positions"]] = result["differences"]
        if cards.setdefault(result["card"], result["card_sha256"]) != result["card_sha256"]:
            raise ValueError("modelcard changed between geometry-group evaluations")
        if (index + 1) % 50 == 0 or index + 1 == len(jobs):
            print(f"{args.tech}/{args.device}: {index + 1}/{len(jobs)} groups", flush=True)
    vds = arrays["inputs"][selected, 0] - arrays["inputs"][selected, 2]
    supervised = ~origin_ambiguous(vds, args.step)
    done = np.isfinite(labels).all(axis=(1, 2)) & supervised
    validate_charge_jacobians(labels[done], args.capacitance_floor)
    mismatch = charge_label_mismatch(labels[done], differences[done], args.fd_rtol, args.capacitance_floor)
    summary = dict(rows=int(done.sum()), origin_excluded_rows=int((~supervised).sum()),
                   fd_mismatch_rows=int(mismatch.sum()),
                   max_relative_fd_gap=float(np.max(np.abs(labels[done] - differences[done])
                                                    / (np.abs(differences[done]) + args.capacitance_floor))))
    print(json.dumps(summary))
    if args.diagnostic:
        return
    if mismatch.any():
        raise ValueError(f"{int(mismatch.sum())} charge labels disagree with finite differences")
    if (_commit_state() != (commit, dirty) or _sha256(parent) != current.metadata["parent_sha256"]
            or any(_sha256(Path(name)) != digest for name, digest in cards.items())):
        raise ValueError("parent or evaluator provenance changed during label generation")
    metadata = dict(contract=CHARGE_JACOBIAN_CONTRACT, terminal_order=list(TERMINALS),
                    voltage_frame="source-relative", units="C/V", label="imag(schur(G+jC)) at omega=1",
                    parent_sha256=_sha256(parent), current_jacobian=str(current_path),
                    current_jacobian_sha256=_sha256(current_path), source_commit=commit,
                    source_dirty=dirty, diagnostic=False, tech=args.tech, device=args.device,
                    osdi_sha256=_sha256(Path(OSDI_PATH)), modelcard_sha256=cards,
                    fd_step_v=args.step, fd_rtol=args.fd_rtol, capacitance_floor=args.capacitance_floor,
                    workers=args.workers, **summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f"{output.stem}.{os.getpid()}.partial.npz")
    np.savez_compressed(temporary, row_ids=current.row_ids, partition=current.partition,
                        jacobian=labels, finite_difference=differences, supervised=supervised,
                        metadata_json=np.array(json.dumps(metadata, sort_keys=True)))
    os.replace(temporary, output)
    marker = output.with_suffix(output.suffix + ".complete")
    marker.write_text(json.dumps(dict(sidecar_sha256=_sha256(output)), sort_keys=True))
    try:
        load_charge_jacobian(output, parent)
    except Exception:
        marker.unlink()
        raise
    print(f"Wrote {len(labels)} charge labels to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--current-jacobian", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tech", choices=("tsmc5", "tsmc12"), required=True)
    parser.add_argument("--device", choices=("nmos", "pmos"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--step", type=float, default=1e-4)
    parser.add_argument("--fd-rtol", type=float, default=5e-3)
    parser.add_argument("--capacitance-floor", type=float, default=1e-21)
    parser.add_argument("--diagnostic", action="store_true", help="dirty source allowed; print summary only")
    parser.add_argument("--diagnostic-groups", type=int, default=0)
    args = parser.parse_args()
    if (args.workers < 1 or args.step <= 0 or not 0 < args.fd_rtol < 1 or args.capacitance_floor <= 0
            or args.diagnostic_groups < 0 or (args.diagnostic_groups and not args.diagnostic)):
        parser.error("invalid workers, step, tolerances or diagnostic group limit")
    prepare(args)


if __name__ == "__main__":
    main()
