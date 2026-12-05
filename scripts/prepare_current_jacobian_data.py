#!/usr/bin/env python3
"""Prepare independently checked current derivatives on frozen parent rows.

``--selection stratified`` labels every bias regime of frozen O data (J);
``--selection band`` labels amplifier-band rows of any frozen parent (G).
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
from neural_network.data.current_jacobian import (
    BAND_DENSITY_A_PER_FIN, BAND_MIN_FORWARD_VDS_V, CURRENT_JACOBIAN_CONTRACT,
    PARENT_CURRENT_ATOL, PARENT_CURRENT_RTOL, TERMINALS,
    band_candidates, bias_regimes, load_current_jacobian,
    dc_quantization_floor, resolved_dc_entries, validate_jacobians,
)
from neural_network.data.dataset import _sha256, validate_canonical_dataset
from neural_network.data.sampling import _groups, persisted_split_indices
from neural_network.eval.loo_labels import get_or_build_tech_variant_labels
from pycmg.nn_config import OSDI_PATH, TECH_CONFIGS
from pycmg.nn_generate import _create_model_and_instance


def strict_current_jacobian(instance: Any, voltages: np.ndarray,
                            rejected_path: Path | None = None,
                            resolution_floor: float = 1e-16) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate in the source frame, rejecting all silent condensation fallbacks.

    OSDI's resistive stamp is already positive-leaving. The public PyCMG
    method negates it to match its incoming-current convention; training
    needs the original sign. Reorder by descriptor terminal names explicitly.
    """
    vd, vg, vs, vb = map(float, voltages)
    values = instance.eval_dc(dict(d=vd-vs, g=vg-vs, s=0.0, e=vb-vs))
    currents = -np.asarray([values[name] for name in ("id", "ig", "is", "ie")])
    if not np.isfinite(currents).all() or np.any(np.abs(currents) > 1):
        raise ValueError("non-finite or over-1A terminal current")
    for name, alias in (("qd", "qdrain"), ("qg", "qgate"), ("qs", "qsource")):
        value = instance._read_opvar(name, alias)
        if value is None or not np.isfinite(value):
            raise ValueError(f"missing or non-finite OSDI opvar {name}")
    bulk = instance._read_opvar("qb", "qbulk")
    if bulk is None:
        bulk = instance._read_opvar("qe", "qe")
    if bulk is None or not np.isfinite(bulk):
        raise ValueError("missing or non-finite OSDI bulk-charge opvar")
    simulation = instance._sim
    external, internal = simulation.terminal_indices, simulation.internal_indices
    names = [simulation.node_names[index] for index in external]
    if len(names) != 4 or set(names) != {"d", "g", "s", "e"}:
        raise ValueError(f"unexpected OSDI terminal mapping: {names}")
    conductance = instance._build_full_jacobian(simulation, simulation.jacobian_resist)
    capacitance = instance._build_full_jacobian(simulation, simulation.jacobian_react)
    matrix = instance._schur_condense(conductance, external, internal)
    reactive = instance._schur_condense(conductance + 1j * capacitance, external, internal)
    if matrix is None or reactive is None:
        raise ValueError("singular OSDI internal-node condensation; fallback labels forbidden")
    if not np.isfinite(reactive).all():
        raise ValueError("non-finite OSDI reactive condensation")
    order = [names.index(name) for name in ("d", "g", "s", "e")]
    matrix = np.asarray(matrix[np.ix_(order, order)], dtype=np.float64)
    try:
        validate_jacobians(matrix[None], resolution_floor)
    except ValueError:
        if rejected_path is not None:
            rejected_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(rejected_path, voltages=voltages, currents=currents,
                                jacobian=matrix, raw_conductance=conductance,
                                row_closure=matrix.sum(axis=1), column_closure=matrix.sum(axis=0))
        raise
    return currents, matrix


def select_rows(arrays: dict[str, np.ndarray], codes: np.ndarray, device: str,
                per_stratum: int, seed: int,
                candidates: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Select only existing rows; validate membership before stratified sampling.

    ``candidates`` (a row mask) restricts sampling to a bias band; strata and
    their one-validation-row rule are unchanged.
    """
    if per_stratum < 1:
        raise ValueError("per-stratum label count must be positive")
    groups = np.column_stack([codes, arrays["geometry"][:, :3]])
    persisted_split_indices(groups, arrays["split_partition"], arrays["split_rank"])
    rows = arrays["row_ids"]
    if rows.dtype.kind not in "iu" or rows.shape != (len(codes),) or len(np.unique(rows)) != len(rows):
        raise ValueError("parent must have unique immutable row identities")
    strata = np.column_stack([groups, bias_regimes(arrays["inputs"], arrays["outputs"], device)])
    eligible = np.arange(len(codes)) if candidates is None else np.flatnonzero(candidates)
    if not len(eligible):
        raise ValueError("no parent rows are eligible for derivative labels")
    rng = np.random.default_rng(seed)
    selected, validated = [], []
    for positions in _groups(strata[eligible]):
        indices = eligible[positions]
        picked = rng.permutation(indices)[:per_stratum]
        selected.extend(picked.tolist())
        validated.append(int(picked[0]))
    return np.asarray(selected, dtype=np.int64), np.asarray(validated, dtype=np.int64)


def reference_deck(card: Path, model: str, temperature: float,
                   voltages: np.ndarray, excited: str) -> str:
    """Use the canonical four-source fixture with full float64 bias precision."""
    from tests.common.base import DEVICE_DECKS, render_template

    vd, vg, vs, vb = map(float, voltages)
    biases = (vd-vs, vg-vs, 0.0, vb-vs)
    values = dict(MODEL_SETUP=f'.include "{card}"\n.options reltol=1e-9 abstol=1e-18 vntol=1e-12',
                  TEMP=f"{temperature-273.15:.17g}", DEVICE_NAME="Ndut",
                  DRAIN_NODE="d", GATE_NODE="g", SOURCE_NODE="s", BULK_NODE="b",
                  DEVICE=model, EXTRA_DEVICES="", LOAD="", ANALYSIS="")
    for key, name, voltage in zip(("DRAIN_BIAS", "GATE_BIAS", "SOURCE_BIAS", "BULK_BIAS"), TERMINALS, biases):
        values[key] = f"V{name} {name} 0 DC={voltage:.17g} AC={int(name == excited)} 0"
    return render_template(DEVICE_DECKS / "mosfet.spice.tmpl", values)


def validate_reference(card: Path, model: str, temperature: float, voltages: np.ndarray,
                       jacobian: np.ndarray, output: Path, floor: float, rtol: float,
                       steps: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crosscheck every matrix column against NGSPICE AC and two DC differences.

    AC at 1 Hz avoids series-capacitance contamination of the real matrix.
    DC checks retain the voltage-quantization floor in physical A/V units;
    leakage entries below that resolution are still checked by AC.
    """
    from tests.common.circuit_benchmarks import run_ngspice_wrdata
    from tests.common.simple_circuit_harness import _body_only, _run_ngspice_ac_trace

    reference = np.empty((4, 4), dtype=np.float64)
    dc = np.empty((2, 4, 4), dtype=np.float64)
    dc_floor = np.empty_like(dc)
    signals = tuple(f"i(V{name})" for name in TERMINALS)
    relative = np.asarray(voltages) - float(voltages[2])
    for column, name in enumerate(TERMINALS):
        deck = reference_deck(card, model, temperature, voltages, name)
        # Shared runners accept control commands; numdgt preserves float64
        # evidence instead of the default eight-digit wrdata serialization.
        trace = _run_ngspice_ac_trace(deck, signals, "set numdgt=17\nac lin 1 1 1", output, f"ac_{name}")
        trace.validate(expected_start=1.0, expected_stop=1.0, minimum_points=1)
        if trace.axis.size != 1:
            raise ValueError("NGSPICE AC returned an unexpected point count")
        reference[:, column] = -np.asarray([trace.signals[signal][0].real for signal in signals])
        for step_index, step in enumerate(steps):
            start, stop = relative[column]-step, relative[column]+step
            block = f"set numdgt=17\ndc V{name} {start:.17g} {stop:.17g} {step:.17g}"
            values = run_ngspice_wrdata(_body_only(deck), " ".join(signals), output,
                                        f"dc_{name}_{step_index}", block)
            if values.shape != (3, 8) or not np.allclose(values[:, 0], [start, relative[column], stop], rtol=0, atol=step*1e-7):
                raise ValueError("NGSPICE DC difference returned an unexpected grid")
            dc[step_index, :, column] = -(values[-1, 1::2]-values[0, 1::2])/(2*step)
            dc_floor[step_index, :, column] = dc_quantization_floor(relative, step, floor)
    resolved = resolved_dc_entries(reference, dc, dc_floor, floor)
    np.savez_compressed(output / "comparison.npz", label=jacobian, reference_ac=reference,
                        reference_dc=dc, reference_dc_floor=dc_floor,
                        reference_dc_resolved=resolved,
                        conductance_floor=floor, reference_rtol=rtol)
    if np.any(np.abs(jacobian-reference) > floor + rtol*np.abs(reference)):
        raise ValueError(f"OSDI labels fail independent NGSPICE AC at {output}")
    if np.any(resolved & (np.abs(dc-reference[None]) > dc_floor + rtol*np.abs(reference[None]))):
        raise ValueError(f"NGSPICE AC and two-step DC differences disagree at {output}")
    return reference, dc, dc_floor


def evaluate_group(job: dict[str, Any]) -> dict[str, Any]:
    """Own one evaluator and preserve its row order, independent of scheduling."""
    from tests.common.base import bake_inst_params

    config = TECH_CONFIGS[job["tech"]]
    device, variant, geometry = job["device"], job["variant"], job["geometry"]
    evidence = Path(job["evidence"])
    nfin, length, temperature = map(float, geometry[:3])
    built = _create_model_and_instance(config, device, variant, length, nfin, temperature)
    if built is None:
        raise ValueError("OSDI rejected a frozen parent geometry")
    _, instance, process = built
    expected = np.asarray([nfin, length, temperature, *process.as_array()])
    if not np.allclose(geometry, expected, rtol=1e-12, atol=1e-18):
        raise ValueError("current evaluator process fingerprint differs from parent")
    card = Path(config.resolve_modelcard(device, variant, length, nfin)).resolve()
    digest = _sha256(card)
    if job["modelcard_binding"] == "sha256" and digest not in job["parent_card_hashes"]:
        raise ValueError("current evaluator modelcard differs from frozen parent")
    baked = evidence / f"group_{job['group_index']}.lib"
    model = config.get_model_name(device, variant)
    bake_inst_params(card, baked, model, dict(L=length, NFIN=nfin, TFIN=config.tfin,
                                            DEVTYPE=int(device == "nmos")))
    labels, reevaluated, validation = [], [], []
    for index, (voltages, expected_current, row_id) in enumerate(zip(
            job["inputs"], job["currents"], job["row_ids"])):
        currents, matrix = strict_current_jacobian(instance, voltages,
            evidence / f"row_{int(row_id)}" / "rejected_label.npz", job["conductance_floor"])
        if np.any(np.abs(currents[[0, 1, 3]]-expected_current)
                  > PARENT_CURRENT_ATOL + PARENT_CURRENT_RTOL*np.abs(expected_current)):
            np.savez_compressed(evidence / f"row_{int(row_id)}_parent_mismatch.npz",
                                voltages=voltages, parent_current=expected_current,
                                current=currents, jacobian=matrix)
            raise ValueError(f"re-evaluated current differs from immutable parent row {job['parent_indices'][index]}")
        labels.append(matrix)
        reevaluated.append(currents[[0, 1, 3]])
        validation_position = int(job["validation_positions"][index])
        if validation_position >= 0:
            reference, dc, floor = validate_reference(
                baked, model, temperature, voltages, matrix, evidence / f"row_{int(row_id)}",
                job["conductance_floor"], job["reference_rtol"], job["dc_steps"])
            validation.append((validation_position, reference, dc, floor))
    return dict(label_positions=job["label_positions"], labels=np.asarray(labels, dtype=np.float64),
                reevaluated=np.asarray(reevaluated, dtype=np.float64),
                validation=validation, card=str(card), card_sha256=digest)


def evaluate_groups(jobs: list[dict[str, Any]], workers: int) -> Iterator[dict[str, Any]]:
    """Yield stable group order; spawning never copies the full parent dataset."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        yield from map(evaluate_group, jobs)
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            yield from pool.imap(evaluate_group, jobs, chunksize=1)


def prepare(args: argparse.Namespace) -> None:
    """Publish all-or-nothing labels and reference evidence; never change O rows."""
    parent, output = args.parent.resolve(), args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        raise ValueError("Jacobian sidecars and simulator artifacts must be under results/")
    if output.exists() or output.with_suffix(output.suffix + ".complete").exists():
        raise FileExistsError("use a new isolated current-Jacobian output path")
    validate_canonical_dataset(parent)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if dirty and not args.diagnostic:
        raise ValueError("canonical derivative generation requires a clean committed tree")
    parent_digest = _sha256(parent)
    osdi_digest = _sha256(Path(OSDI_PATH))
    source_files = [Path(__file__), ROOT / "external_compact_models/bsim_cmg/pycmg/model.py",
                    ROOT / "external_compact_models/bsim_cmg/pycmg/core.py",
                    ROOT / "external_compact_models/neural_network/data/current_jacobian.py"]
    source_hashes = {str(path.relative_to(ROOT)): _sha256(path) for path in source_files}
    with np.load(parent, allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    if args.selection == "stratified" and "meta_origin_rows" not in arrays:
        raise ValueError("J requires frozen O data, including its origin overlay")
    if osdi_digest != str(arrays["meta_osdi_sha256"]):
        raise ValueError("current evaluator OSDI differs from frozen parent")
    codes = get_or_build_tech_variant_labels(parent, args.device)
    variant_path = parent.with_name(parent.stem + "_tech_variant_labels.npy")
    variant_digest = _sha256(variant_path)
    if any(CODE_TO_TECH_VARIANT[int(code)][0] != args.tech for code in np.unique(codes)):
        raise ValueError("parent technology differs from the requested technology")
    candidates = None
    if args.selection == "band":
        candidates = band_candidates(arrays["inputs"], arrays["outputs"], arrays["geometry"], args.device)
    selected, validation = select_rows(arrays, codes, args.device, args.per_stratum, args.seed,
                                       candidates)
    if args.diagnostic_groups:
        group_ids = _groups(np.column_stack([codes[selected], arrays["geometry"][selected, :3]]))
        selected = selected[np.concatenate(group_ids[:args.diagnostic_groups])]
        validation = validation[np.isin(validation, selected)]
    validation_positions = {int(row): index for index, row in enumerate(validation)}
    labels = np.empty((len(selected), 4, 4), dtype=np.float64)
    reevaluated = np.empty((len(selected), 3), dtype=np.float64)
    reference = np.empty((len(validation), 4, 4), dtype=np.float64)
    dc = np.empty((len(validation), 2, 4, 4), dtype=np.float64)
    dc_floor = np.empty_like(dc)
    cards: dict[str, str] = {}
    parent_hashes = json.loads(str(arrays["meta_modelcard_sha256_json"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    evidence = output.with_suffix("")
    evidence.mkdir(exist_ok=False)
    from tests.common.base import NGSPICE_BIN
    if not Path(NGSPICE_BIN).is_file():
        raise FileNotFoundError(f"NGSPICE executable is missing: {NGSPICE_BIN}")
    ngspice_digest = _sha256(Path(NGSPICE_BIN))
    groups = _groups(np.column_stack([codes[selected], arrays["geometry"][selected, :3]]))
    jobs = []
    for group_index, group in enumerate(groups):
        parent_indices = selected[group]
        first = int(parent_indices[0])
        _, variant = CODE_TO_TECH_VARIANT[int(codes[first])]
        jobs.append(dict(group_index=group_index, tech=args.tech, device=args.device, variant=variant,
            geometry=arrays["geometry"][first].copy(), inputs=arrays["inputs"][parent_indices],
            currents=arrays["outputs"][parent_indices, :3], row_ids=arrays["row_ids"][parent_indices],
            parent_indices=parent_indices, label_positions=group,
            validation_positions=np.asarray([validation_positions.get(int(row), -1) for row in parent_indices]),
            parent_card_hashes=frozenset(parent_hashes.values()), evidence=str(evidence),
            conductance_floor=args.conductance_floor, reference_rtol=args.reference_rtol,
            dc_steps=tuple(args.dc_steps), modelcard_binding=args.modelcard_binding))
    for group_index, result in enumerate(evaluate_groups(jobs, args.workers)):
        labels[result["label_positions"]] = result["labels"]
        reevaluated[result["label_positions"]] = result["reevaluated"]
        for position, ref, diff, floor in result["validation"]:
            reference[position], dc[position], dc_floor[position] = ref, diff, floor
        previous = cards.setdefault(result["card"], result["card_sha256"])
        if previous != result["card_sha256"]:
            raise ValueError("modelcard changed between geometry-group evaluations")
        print(f"{args.tech}/{args.device}: {group_index+1}/{len(groups)} groups validated", flush=True)
    partition = arrays["split_partition"][selected]
    training = labels[partition == 0]
    if not len(training):
        raise ValueError("selection contains no training labels for scale calibration")
    scales = np.maximum(np.quantile(np.abs(training), 0.9, axis=0), args.conductance_floor)
    final_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    final_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if (final_commit != commit or (not args.diagnostic and final_dirty)
            or _sha256(parent) != parent_digest or _sha256(Path(OSDI_PATH)) != osdi_digest
            or _sha256(variant_path) != variant_digest
            or _sha256(Path(NGSPICE_BIN)) != ngspice_digest
            or any(_sha256(ROOT / name) != digest for name, digest in source_hashes.items())
            or any(_sha256(Path(name)) != digest for name, digest in cards.items())):
        raise ValueError("parent or evaluator provenance changed during derivative generation")
    dc_resolved = resolved_dc_entries(reference, dc, dc_floor, args.conductance_floor)
    metadata = dict(contract=CURRENT_JACOBIAN_CONTRACT, terminal_order=list(TERMINALS),
                    current_convention="positive-leaving", voltage_frame="source-relative", units="A/V",
                    parent_sha256=parent_digest, source_commit=commit, source_dirty=dirty,
                    parent_variant_sha256=variant_digest, device=args.device, tech=args.tech,
                    diagnostic=args.diagnostic, source_sha256=source_hashes,
                    osdi_sha256=osdi_digest, modelcard_sha256=cards,
                    ngspice_sha256=ngspice_digest, per_stratum=args.per_stratum, workers=args.workers,
                    selection=args.selection, modelcard_binding=args.modelcard_binding,
                    band_density_a_per_fin=(list(BAND_DENSITY_A_PER_FIN) if candidates is not None else None),
                    band_min_forward_vds_v=(BAND_MIN_FORWARD_VDS_V if candidates is not None else None),
                    seed=args.seed, conductance_floor=args.conductance_floor, reference_rtol=args.reference_rtol,
                    dc_steps=args.dc_steps, dc_percent_quanta=200,
                    dc_resolved_entries=int(dc_resolved.sum()), dc_unresolved_entries=int((~dc_resolved).sum()),
                    scale_rule="train-absolute-q90-floor", validated_strata=len(validation),
                    dc_solve_tol=os.environ.get("NN_DC_SOLVE_TOL", "1e-12"),
                    dc_solve_reltol=os.environ.get("NN_DC_SOLVE_RELTOL", "1e-9"))
    temporary = output.with_name(f"{output.stem}.{os.getpid()}.partial.npz")
    np.savez_compressed(temporary, row_ids=arrays["row_ids"][selected], partition=partition,
                        jacobian=labels, scales=scales, validation_row_ids=arrays["row_ids"][validation],
                        reference_ac=reference, reference_dc=dc, reference_dc_floor=dc_floor,
                        reference_dc_resolved=dc_resolved, reevaluated_currents=reevaluated,
                        metadata_json=np.array(json.dumps(metadata, sort_keys=True)))
    os.replace(temporary, output)
    if not args.diagnostic:
        marker = output.with_suffix(output.suffix + ".complete")
        marker.write_text(json.dumps(dict(sidecar_sha256=_sha256(output)), sort_keys=True))
        try:
            load_current_jacobian(output, parent)
        except Exception:
            marker.unlink()
            raise
    print(f"Wrote {len(labels)} labels; {len(validation)} NGSPICE validations; diagnostic={args.diagnostic}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tech", choices=("tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16"), required=True)
    parser.add_argument("--device", choices=("nmos", "pmos"), required=True)
    parser.add_argument("--per-stratum", type=int, default=8)
    parser.add_argument("--modelcard-binding", choices=("sha256", "parent-currents"), default="sha256",
                        help="sha256: evaluator cards must hash like the parent's; parent-currents: "
                             "every label's re-evaluated currents must reproduce its parent row "
                             "(for parents whose card files were regenerated since)")
    parser.add_argument("--selection", choices=("stratified", "band"), default="stratified",
                        help="stratified: every bias regime of frozen O data; band: amplifier "
                             "band rows (forward bias, 0.05-10 uA/fin) of any frozen parent")
    parser.add_argument("--workers", type=int, default=1, help="independent geometry-group processes; default preserves serial execution")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conductance-floor", type=float, required=True,
                        help="frozen independently calibrated absolute AC resolution in A/V")
    parser.add_argument("--reference-rtol", type=float, default=0.01)
    parser.add_argument("--dc-steps", type=float, nargs=2, default=(1e-5, 5e-6))
    parser.add_argument("--diagnostic", action="store_true", help="allow dirty source; never write a completion marker")
    parser.add_argument("--diagnostic-groups", type=int, default=0, help="limit groups only in diagnostic mode")
    args = parser.parse_args()
    if (args.per_stratum < 1 or args.workers < 1 or not np.isfinite(args.conductance_floor) or args.conductance_floor <= 0
            or not np.isfinite(args.reference_rtol) or not 0 < args.reference_rtol < 1
            or not np.isfinite(args.dc_steps).all() or min(args.dc_steps) <= 0
            or args.dc_steps[0] == args.dc_steps[1]
            or args.diagnostic_groups < 0 or (args.diagnostic_groups and not args.diagnostic)):
        parser.error("invalid counts, frozen tolerances, distinct DC steps, or diagnostic group limit")
    already_published = args.output.exists() or args.output.with_suffix(args.output.suffix + ".complete").exists()
    try:
        prepare(args)
    except Exception as exc:
        # A failed scientific comparison keeps its raw reference traces and
        # numeric matrix above; infrastructure errors remain distinct here.
        output = args.output.resolve()
        if output.is_relative_to(ROOT / "results") and not already_published:
            output.parent.mkdir(parents=True, exist_ok=True)
            failure = output.with_suffix(output.suffix + ".failure.json")
            if not failure.exists():
                failure.write_text(json.dumps(dict(status="ERROR", diagnostic=args.diagnostic,
                    error_type=type(exc).__name__, message=str(exc), parent=str(args.parent),
                    conductance_floor=args.conductance_floor, reference_rtol=args.reference_rtol,
                    dc_steps=args.dc_steps), indent=2, sort_keys=True))
        raise


if __name__ == "__main__":
    main()
