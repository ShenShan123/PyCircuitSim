#!/usr/bin/env python3
"""Reject a frozen W candidate on validation values and held-out slope guards."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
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

from neural_network.config import CODE_TO_TECH_VARIANT, LOCAL_VARIANT_CODES
from neural_network.data.current_jacobian import bias_regimes, load_current_jacobian
from neural_network.data.dataset import _sha256, validate_canonical_dataset
from neural_network.data.normalize import NormStats
from neural_network.data.sampling import stratified_sample_indices
from pycircuitsim.models.mosfet_directnet_full import _load_artifacts
from scripts.calibrate_worst_group_coefficient import coefficient_from_norms
from scripts.screen_current_jacobian_candidate import (
    MATCHED_TRAINING_FIELDS, REGIMES, derivative_metrics, predict, validate_heldout_scope,
)
from scripts.v777_select_checkpoint import QUANTUM, TAIL_FLOORS, physical_score, sign_errors


TAIL_FACTOR = 1.02
DERIVATIVE_FLOOR = 1e-12
SUBSET_SEED = 20261003


def validate_matched_markers(control: dict[str, Any], candidate: dict[str, Any],
                             dataset_sha: str, tech: str, device: str) -> None:
    """Require unchanged C data, clean source, hardware, recipe and update budget."""
    for name, marker in (("control", control), ("candidate", candidate)):
        if marker.get("family") != "directnet-full" or marker.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"{name} must be a DirectNet bundle on the exact frozen C dataset")
        if not str(marker.get("checkpoint", "")).endswith(f"_{device}_best.pt"):
            raise ValueError(f"{name} checkpoint polarity differs from the declared device")
        training = marker.get("training")
        if not isinstance(training, dict) or training.get("tech_scope") != tech:
            raise ValueError(f"{name} training technology differs from the declared scope")
        missing = [field for field in MATCHED_TRAINING_FIELDS if field not in training]
        if missing:
            raise ValueError(f"{name} lacks matched-training metadata: {missing}")
        if (training.get("training_dirty") is not False
                or not re.fullmatch(r"[0-9a-f]{40}", str(training["training_commit"]))
                or training["amp"] is not False or training["init_from"] is not None
                or training["split_mode"] != "combo" or training.get("current_jacobian")
                or training.get("selection")):
            raise ValueError(f"{name} is not a clean from-scratch single-mechanism W comparison")
        if not isinstance(training["optimizer_steps"], int) or training["optimizer_steps"] < 1:
            raise ValueError(f"{name} has no positive optimizer-update count")
    if control["training"].get("worst_group"):
        raise ValueError("W control must have no worst-group objective")
    if not candidate["training"].get("worst_group"):
        raise ValueError("W candidate must record worst-group supervision")
    for field in ("dataset_source_commit", "dataset_completion_marker_sha256", "normalization_sha256"):
        if not control.get(field) or control[field] != candidate.get(field):
            raise ValueError(f"matched bundle metadata differs: {field}")
    for field in MATCHED_TRAINING_FIELDS:
        if control["training"][field] != candidate["training"][field]:
            raise ValueError(f"matched training metadata differs: {field}")


def canonical_group_spec(specification: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize relocated PDK aliases while retaining exact content hashes."""
    result = copy.deepcopy(specification)
    metadata = result.get("metadata", {})
    if "source_pdk_sha256" not in metadata:
        return result
    hashes = metadata["source_pdk_sha256"]
    if not isinstance(hashes, dict):
        raise ValueError("PDK hash provenance must be a path-to-SHA256 mapping")
    resolved: dict[str, str] = {}
    for name, digest in hashes.items():
        if not isinstance(name, str) or not re.fullmatch(r"[0-9a-f]{64}", str(digest)):
            raise ValueError("invalid PDK path or SHA256 in group provenance")
        path = str(Path(name).resolve())
        if path in resolved and resolved[path] != digest:
            raise ValueError("conflicting PDK content hashes behind canonical path aliases")
        resolved[path] = digest
    metadata["source_pdk_sha256"] = resolved
    return result


def validate_calibration_trace(calibration: dict[str, Any], groups: dict[str, Any],
                               candidate: dict[str, Any], dataset_sha: str,
                               tech: str, device: str) -> None:
    """An audited calibration rule, rather than a manually chosen coefficient, binds W."""
    if (calibration.get("schema") != "worst-group-gradient-calibration-v1"
            or calibration.get("role") != "train-only-diagnostic"
            or calibration.get("tech") != tech or calibration.get("device") != device
            or calibration.get("dataset_sha256") != dataset_sha
            or calibration.get("dataset_completion_marker_sha256") != candidate.get("dataset_completion_marker_sha256")
            or calibration.get("rule") != "min(0.01,0.1*median(base_gradient_norm/worst_gradient_norm))"
            or calibration.get("forward_mode") != "train"
            or calibration.get("optimizer_steps") != 0
            or calibration.get("sampling_seed") != SUBSET_SEED
            or calibration.get("initialization_seed") != 42
            or calibration.get("batches") != 32 or calibration.get("batch_size") != 2048
            or calibration.get("amp") is not False
            or calibration.get("coefficient_frozen_across_future_seeds") is not True):
        raise ValueError("W calibration contract differs from the registered train-only rule")
    records = calibration.get("records", [])
    if len(records) != 32 or any(record.get("rows") != 2048 for record in records):
        raise ValueError("W calibration must contain all 32 paired gradient batches")
    coefficient = coefficient_from_norms(
        np.array([record["base_gradient_norm"] for record in records]),
        np.array([record["worst_gradient_norm"] for record in records]),
    )
    objective = candidate["training"]["worst_group"]
    if coefficient != calibration.get("coefficient") or coefficient != objective.get("coefficient"):
        raise ValueError("candidate W coefficient differs from the frozen gradient calibration")
    if (objective.get("weight_cap") != 4. or calibration.get("weight_cap") != 4.
            or canonical_group_spec(objective.get("specification", {})) != canonical_group_spec(groups)
            or groups.get("floors") != calibration.get("objective_floors")
            or groups.get("min_count") != 64 or groups.get("scale_quantile") != .9
            or groups.get("metadata", {}).get("train_row_ids_sha256")
               != calibration.get("entire_training_split_row_ids_sha256")):
        raise ValueError("candidate W group scales, floors, counts or training rows differ from calibration")
    model, training = calibration.get("model", {}), candidate["training"]
    config = training["config"]
    if (model.get("family") != "directnet-full" or model.get("size") != "medium"
            or model.get("hidden") != config.get("trunk_hidden")
            or model.get("hidden_layers") != config.get("trunk_layers", -1) + 1
            or model.get("p_unknown") != training["p_unknown"]
            or config.get("batch_size") != 2048):
        raise ValueError("candidate architecture differs from the calibrated scratch model")


def validate_original_rows(control: dict[str, np.ndarray], origin: dict[str, np.ndarray],
                           control_codes: np.ndarray, origin_codes: np.ndarray) -> np.ndarray:
    """Prove that O retains every C row, label and partition; parent hashes alone do not."""
    for field in ("meta_parent_dataset_sha256", "meta_parent_split_sha256"):
        if field not in control or field not in origin or str(control[field]) != str(origin[field]):
            raise ValueError(f"C/O common original-parent lineage differs: {field}")
    ids, origin_ids = control["row_ids"], origin["row_ids"]
    for name, values in (("C", ids), ("O", origin_ids)):
        if values.ndim != 1 or values.dtype.kind not in "iu" or len(np.unique(values)) != len(values):
            raise ValueError(f"{name} row identities are not unique integers")
    order = np.argsort(origin_ids)
    positions = np.searchsorted(origin_ids[order], ids)
    if np.any(positions >= len(origin_ids)) or not np.array_equal(origin_ids[order[positions]], ids):
        raise ValueError("O does not preserve all original C row identities")
    mapped = order[positions]
    for field in ("inputs", "geometry", "outputs", "split_partition", "split_rank"):
        if control[field].dtype != origin[field].dtype or not np.array_equal(control[field], origin[field][mapped]):
            raise ValueError(f"O changed original C {field}")
    if control["outputs"].dtype != np.float64:
        raise ValueError("C/O value references must preserve raw float64 labels")
    if not np.array_equal(control_codes, origin_codes[mapped]):
        raise ValueError("O changed original C global technology labels")
    return mapped


def validate_calibration_rows(data: dict[str, np.ndarray], calibration: dict[str, Any],
                              selection: dict[str, np.ndarray]) -> None:
    """Reconstruct the exact train-only sampling rule from frozen C partitions."""
    training = np.flatnonzero(data["split_partition"] == 0)
    training = training[np.argsort(data["split_rank"][training])]
    row_ids = np.asarray(data["row_ids"][training], dtype=np.int64)
    if hashlib.sha256(row_ids.tobytes()).hexdigest() != calibration["entire_training_split_row_ids_sha256"]:
        raise ValueError("calibration complete training-row order differs from frozen C")
    if len(training) < 32*2048:
        raise ValueError("C lacks the registered calibration training-row budget")
    expected = np.random.default_rng(SUBSET_SEED).permutation(len(training))[:32*2048].reshape(32, 2048)
    if (not np.array_equal(selection["training_indices"], expected)
            or not np.array_equal(selection["row_ids"], row_ids[expected])):
        raise ValueError("calibration selected rows differ from the fixed train-only sampling rule")


def compare_values(control: np.ndarray, candidate: np.ndarray, truth: np.ndarray,
                   inputs: np.ndarray, temperature: np.ndarray, polarity: float) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep every temperature/terminal tail, resolved sign and off-current guard."""
    if (truth.ndim != 2 or truth.shape[1] != 6 or truth.dtype != np.float64
            or any(value.shape != truth.shape or not np.isfinite(value).all()
                   for value in (control, candidate, truth))):
        raise ValueError("value screening requires aligned finite six-surface values and float64 truth")
    records, rejected = [], []
    for temp in np.unique(temperature):
        mask = temperature == temp
        base_tails, base_log = physical_score(control[mask], truth[mask], inputs[mask], temperature[mask], polarity)
        trial_tails, trial_log = physical_score(candidate[mask], truth[mask], inputs[mask], temperature[mask], polarity)
        base_sign = sign_errors(control[mask], truth[mask], temperature[mask])[0]
        trial_sign = sign_errors(candidate[mask], truth[mask], temperature[mask])[0]
        off = (mask & (abs(inputs[:, 1]-inputs[:, 2]) < .02)
               & (polarity*(inputs[:, 0]-inputs[:, 2]) > .3) & (abs(truth[:, 0]) >= 20*QUANTUM))
        zero_count = int(np.count_nonzero(candidate[off, 0] == 0))
        if np.any(trial_tails > TAIL_FACTOR*base_tails+TAIL_FLOORS):
            rejected.append(f"validation/{temp:g}K: current or charge p95/p99 tail regression")
        if np.any(trial_sign > base_sign):
            rejected.append(f"validation/{temp:g}K: resolved terminal-current sign regression")
        if zero_count or not np.isfinite(trial_log).all():
            rejected.append(f"validation/{temp:g}K: unresolved off-current log error ({zero_count} zero predictions)")
        else:
            if trial_log[0] >= .5:
                rejected.append(f"validation/{temp:g}K: off-current median is not below 0.5 decades")
            if trial_log[1] > base_log[1]:
                rejected.append(f"validation/{temp:g}K: off-current p95 log error exceeds control")
        finite = lambda values: [float(value) if np.isfinite(value) else None for value in values]
        records.append(dict(temperature_k=float(temp), rows=int(mask.sum()), resolved_off_rows=int(off.sum()),
            candidate_off_zero_predictions=zero_count,
            control=dict(absolute_error_tails=base_tails[0].tolist(), sign_errors=base_sign.tolist(), off_log_decades=finite(base_log)),
            candidate=dict(absolute_error_tails=trial_tails[0].tolist(), sign_errors=trial_sign.tolist(), off_log_decades=finite(trial_log))))
    return records, rejected


def compare_derivative_guards(control: np.ndarray, candidate: np.ndarray, reference: np.ndarray,
                              scales: np.ndarray, partition: np.ndarray, temperature: np.ndarray,
                              regimes: np.ndarray) -> tuple[list[dict[str, Any]], list[str]]:
    """Protect full-matrix p95 and resolved slope signs without requiring improvement."""
    expected = (len(partition), 4, 4)
    if any(value.shape != expected or not np.isfinite(value).all() for value in (control, candidate, reference)):
        raise ValueError("derivative guards require aligned finite full-terminal matrices")
    records, rejected = [], []
    for code, name in ((1, "validation"), (2, "test")):
        if not np.any(partition == code):
            raise ValueError(f"derivative guard has no {name} rows")
        for temp in np.unique(temperature[partition == code]):
            for regime in np.unique(regimes[(partition == code) & (temperature == temp)]):
                mask = (partition == code) & (temperature == temp) & (regimes == regime)
                base = derivative_metrics(control[mask], reference[mask], scales)
                trial = derivative_metrics(candidate[mask], reference[mask], scales)
                new_negative = mask & (reference[:, 0, 0] > DERIVATIVE_FLOOR) & (control[:, 0, 0] >= 0) & (candidate[:, 0, 0] < 0)
                count = int(new_negative.sum())
                if np.any(np.array(trial["entry_p95_s"]) > TAIL_FACTOR*np.array(base["entry_p95_s"])+DERIVATIVE_FLOOR):
                    rejected.append(f"{name}/{temp:g}K/{REGIMES[int(regime)]}: derivative p95 tail regression")
                if count:
                    rejected.append(f"{name}/{temp:g}K/{REGIMES[int(regime)]}: {count} new negative resolved gds rows")
                records.append(dict(partition=name, temperature_k=float(temp), regime=REGIMES[int(regime)],
                                    control=base, candidate=trial, new_negative_gds=count))
    return records, rejected


def screen_status(rejected: list[str], derivatives_complete: bool) -> str:
    return "REJECTED" if rejected else "SCREEN_PASS" if derivatives_complete else "INCOMPLETE"


def _read_data(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        names = ["inputs", "geometry", "outputs", "row_ids", "split_partition", "split_rank",
                 "meta_parent_dataset_sha256", "meta_parent_split_sha256"]
        return {name: data[name] for name in names}


def _codes(global_codes: np.ndarray, tech: str) -> np.ndarray:
    result = []
    for code in global_codes:
        pair = CODE_TO_TECH_VARIANT[int(code)]
        if pair[0] != tech:
            raise ValueError("screen rows contain a different technology")
        result.append(LOCAL_VARIANT_CODES[tech][pair])
    return np.asarray(result, dtype=np.int64)


def screen(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    validate_canonical_dataset(args.data)
    dataset_sha = _sha256(args.data)
    markers = [json.loads(Path(str(path)+".complete").read_text()) for path in (args.control, args.candidate)]
    validate_matched_markers(*markers, dataset_sha, args.tech, args.device)
    completion = args.data.with_suffix(".npz.complete")
    parent_marker = json.loads(completion.read_text())
    if (markers[0]["dataset_source_commit"] != parent_marker["source_commit"]
            or markers[0]["dataset_completion_marker_sha256"] != _sha256(completion)):
        raise ValueError("bundle C provenance does not match its completion marker")
    calibration = json.loads(args.calibration.read_text())
    calibration_files = {key: args.calibration.parent/calibration[key]
                         for key in ("groups", "normalization", "training_rows")}
    for key, path in calibration_files.items():
        digest_key = "training_rows_npz_sha256" if key == "training_rows" else key+"_sha256"
        if _sha256(path) != calibration[digest_key]:
            raise ValueError(f"calibration {key} checksum mismatch")
    groups = json.loads(calibration_files["groups"].read_text())
    validate_calibration_trace(calibration, groups, markers[1], dataset_sha, args.tech, args.device)
    with np.load(calibration_files["training_rows"], allow_pickle=False) as selected:
        calibration_rows = {name: selected[name] for name in ("row_ids", "training_indices")}
        ids = calibration_rows["row_ids"]
        if (ids.shape != (32, 2048) or ids.dtype != np.int64 or len(np.unique(ids)) != ids.size
                or hashlib.sha256(ids.tobytes()).hexdigest() != calibration["selected_row_ids_sha256"]):
            raise ValueError("calibration row identity trace is invalid")
    commit = markers[1]["training"]["training_commit"]
    for path, digest in calibration["source_files_sha256"].items():
        content = subprocess.check_output(["git", "show", f"{commit}:{path}"], cwd=ROOT)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"training code differs from gradient calibration: {path}")
    code_path = args.data.with_name(args.data.stem+"_tech_variant_labels.npy")
    variant_codes = np.load(code_path, allow_pickle=False)
    data = _read_data(args.data)
    validate_calibration_rows(data, calibration, calibration_rows)
    validation = np.flatnonzero(data["split_partition"] == 1)
    selected = stratified_sample_indices(
        np.column_stack((variant_codes[validation], data["geometry"][validation, :3])),
        min(args.value_rows, len(validation)), SUBSET_SEED,
    )
    indices = validation[selected]
    x, geo, truth = (data[name][indices] for name in ("inputs", "geometry", "outputs"))
    codes = _codes(variant_codes[indices], args.tech)
    paths = [args.data, completion, code_path, args.calibration, *calibration_files.values(), Path(__file__),
             ROOT/"scripts/screen_current_jacobian_candidate.py", ROOT/"scripts/v777_select_checkpoint.py",
             ROOT/"external_compact_models/neural_network/data/current_jacobian.py",
             ROOT/"external_compact_models/neural_network/losses/current_jacobian.py"]
    derivatives = None
    arrays: dict[str, np.ndarray] = {"value_row_ids": data["row_ids"][indices], "reference_values": truth}
    if args.current_jacobian is not None:
        labels = load_current_jacobian(args.current_jacobian, args.jacobian_data)
        if labels.metadata.get("tech") != args.tech or labels.metadata.get("device") != args.device:
            raise ValueError("derivative sidecar technology or polarity differs")
        origin = _read_data(args.jacobian_data)
        origin_code_path = args.jacobian_data.with_name(args.jacobian_data.stem+"_tech_variant_labels.npy")
        origin_codes = np.load(origin_code_path, allow_pickle=False)
        validate_original_rows(data, origin, variant_codes, origin_codes)
        heldout = labels.partition != 0
        order = np.argsort(origin["row_ids"])
        derivative_ids = labels.row_ids[heldout]
        positions = np.searchsorted(origin["row_ids"][order], derivative_ids)
        if np.any(positions >= len(order)) or not np.array_equal(origin["row_ids"][order[positions]], derivative_ids):
            raise ValueError("derivative rows are absent from O parent")
        di = order[positions]
        dx, dg, dy = (origin[name][di] for name in ("inputs", "geometry", "outputs"))
        regimes = bias_regimes(dx, dy, args.device)
        validate_heldout_scope(origin["split_partition"], origin["geometry"][:, 2],
                              bias_regimes(origin["inputs"], origin["outputs"], args.device),
                              labels.partition[heldout], dg[:, 2], regimes)
        derivatives = (labels, heldout, dx, dg, _codes(origin_codes[di], args.tech), regimes)
        arrays.update(derivative_row_ids=derivative_ids, derivative_partition=labels.partition[heldout],
                      reference_jacobian=labels.jacobian[heldout], derivative_scales=labels.scales)
        paths.extend([args.jacobian_data, args.jacobian_data.with_suffix(".npz.complete"), origin_code_path,
                      args.current_jacobian, Path(str(args.current_jacobian)+".complete")])
    for path, marker in zip((args.control, args.candidate), markers):
        paths.extend([path, Path(str(path)+".complete"), path.parent/marker["normalization"]])
    initial_hashes = {str(path.resolve()): _sha256(path) for path in paths}
    calibration_stats = NormStats.load(str(calibration_files["normalization"]))
    predictions, matrices = [], []
    for name, path in zip(("control", "candidate"), (args.control, args.candidate)):
        cached, stats, _, _ = _load_artifacts(path)
        for field, value in vars(calibration_stats).items():
            if not np.array_equal(value, getattr(stats, field)):
                raise ValueError(f"bundle normalization differs from calibration: {field}")
        model = copy.deepcopy(cached).cpu().eval()
        prediction, _ = predict(model, stats, x, geo, codes, np.ones((4, 4)), False, args.batch_size)
        predictions.append(prediction)
        arrays[name+"_values"] = prediction
        if derivatives is not None:
            labels, heldout, dx, dg, dc, regimes = derivatives
            _, matrix = predict(model, stats, dx, dg, dc, labels.scales, True, args.batch_size)
            matrices.append(matrix)
            arrays[name+"_jacobian"] = matrix
    values, rejected = compare_values(*predictions, truth, x, geo[:, 2], 1. if args.device == "nmos" else -1.)
    derivative_records = []
    if derivatives is not None:
        labels, heldout, dx, dg, dc, regimes = derivatives
        derivative_records, guard_rejection = compare_derivative_guards(
            *matrices, labels.jacobian[heldout], labels.scales, labels.partition[heldout], dg[:, 2], regimes)
        rejected.extend(guard_rejection)
    if any(_sha256(Path(path)) != digest for path, digest in initial_hashes.items()):
        raise ValueError("screen artifacts changed during evaluation")
    arrays_path = args.output.with_suffix(".npz")
    np.savez_compressed(arrays_path, **arrays)
    return dict(status=screen_status(rejected, derivatives is not None), rejection_reasons=rejected,
        qualification_passed=False, convergence="NOT_APPLICABLE: fixed-bias device evaluation; no circuit solve",
        tech=args.tech, device=args.device, value_metrics=values, derivative_metrics=derivative_records,
        derivative_status="COMPLETE" if derivatives is not None else "MISSING: value-only stage cannot pass",
        next_requirement="Survivors still require the complete pilot circuit inventory and convergence vetoes.",
        rules=dict(value_rows=args.value_rows, subset_seed=SUBSET_SEED, tail_factor=TAIL_FACTOR,
            tail_floors=TAIL_FLOORS.tolist(), derivative_floor_s=DERIVATIVE_FLOOR,
            off_median_decades_strict_upper=.5, off_p95="no worse than control", derivative_improvement_required=False,
            terminal_order=["i_d", "i_g", "i_b", "i_s", "qd", "qg", "qb", "qs"],
            heldout_usage="post-training rejection only; no coefficient or epoch selection"),
        matched_training=dict(source_commit=commit, seed=markers[0]["training"]["seed"],
            optimizer_steps=markers[0]["training"]["optimizer_steps"], coefficient=calibration["coefficient"]),
        inference=dict(device="cpu", torch_threads=torch.get_num_threads(), omp_threads=1, mkl_threads=1),
        provenance=dict(artifacts_sha256=initial_hashes, rows_and_predictions_sha256=_sha256(arrays_path)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "data", "calibration", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--current-jacobian", type=Path)
    parser.add_argument("--jacobian-data", type=Path)
    parser.add_argument("--tech", choices=["tsmc5", "tsmc12"], required=True)
    parser.add_argument("--device", choices=["nmos", "pmos"], required=True)
    parser.add_argument("--value-rows", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (not args.output.is_relative_to(ROOT/"results") or args.output.suffix != ".json"
            or not 1 <= args.value_rows <= 50000 or args.batch_size < 1
            or (args.current_jacobian is None) != (args.jacobian_data is None)):
        parser.error("invalid output or screen settings; derivative sidecar and O parent must be supplied together")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError("use a fresh isolated W rejection-screen output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = screen(args)
    except Exception as exc:
        report = dict(status="ERROR", qualification_passed=False, tech=args.tech, device=args.device,
                      convergence="NOT_APPLICABLE: no circuit solve", rejection_reasons=[str(exc)], error_type=type(exc).__name__)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps(dict(status=report["status"], report=str(args.output), rejection_reasons=report["rejection_reasons"])))
    return {"SCREEN_PASS": 0, "REJECTED": 1, "ERROR": 2, "INCOMPLETE": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
