#!/usr/bin/env python3
"""Reject J candidates on frozen held-out derivatives and validation value tails."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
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
from neural_network.data.normalize import NormStats, _build_combined_input, normalizer_from_stats
from neural_network.data.sampling import stratified_sample_indices
from neural_network.data.contracts import KCL_CLOSURE_OUTPUT_COLUMN_ORDER
from neural_network.losses.current_jacobian import CurrentJacobianLoss
from neural_network.models.kcl_closure import kcl_project
from pycircuitsim.models.mosfet_directnet_full import _load_artifacts
from scripts.v777_select_checkpoint import TAIL_FLOORS, physical_score, sign_errors


REGIMES = ("zero", "positive_origin", "negative_origin", "reverse", "weak", "on")
MATCHED_TRAINING_FIELDS = (
    "config", "tech_scope", "class_weights", "init_from", "p_unknown", "split_mode",
    "id_asinh_scale", "normalization_rule", "seed", "training_commit", "torch", "cuda",
    "device", "gpu_name", "visible_devices", "tf32_matmul", "tf32_cudnn", "deterministic_algorithms",
    "cudnn_deterministic", "cudnn_benchmark", "amp", "swa_mode", "ema_decay",
    "cosine_epochs", "split_order_sha256", "epochs_run", "optimizer_steps", "ema_updates",
    "steps_per_epoch",
)


def validate_matched_markers(control: dict[str, Any], candidate: dict[str, Any],
                             dataset_sha: str, derivative_sha: str, tech: str,
                             device: str) -> None:
    """An apparent gain is uninterpretable when data, compute or numerics drift."""
    for name, marker in (("control", control), ("candidate", candidate)):
        if marker.get("family") != "directnet-full" or marker.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"{name} is not a DirectNet bundle on the exact frozen O dataset")
        if not str(marker.get("checkpoint", "")).endswith(f"_{device}_best.pt"):
            raise ValueError(f"{name} checkpoint polarity differs from the declared device")
        training = marker.get("training")
        if not isinstance(training, dict) or training.get("tech_scope") != tech:
            raise ValueError(f"{name} training technology differs from the declared technology")
        missing = [field for field in MATCHED_TRAINING_FIELDS if field not in training]
        if missing:
            raise ValueError(f"{name} lacks matched-training metadata: {missing}")
        if (training.get("training_dirty") is not False
                or not re.fullmatch(r"[0-9a-f]{40}", str(training["training_commit"]))
                or training["amp"] is not False or training["init_from"] is not None
                or training["split_mode"] != "combo" or training.get("worst_group")
                or training.get("selection")):
            raise ValueError(f"{name} is not a clean from-scratch single-mechanism J comparison")
        if not isinstance(training["optimizer_steps"], int) or training["optimizer_steps"] < 1:
            raise ValueError(f"{name} has no positive optimizer-update count")
    for field in ("dataset_source_commit", "dataset_completion_marker_sha256", "normalization_sha256"):
        if not control.get(field) or control[field] != candidate.get(field):
            raise ValueError(f"matched bundle metadata differs: {field}")
    for field in MATCHED_TRAINING_FIELDS:
        if control["training"][field] != candidate["training"][field]:
            raise ValueError(f"matched training metadata differs: {field}")
    control_j = control["training"].get("current_jacobian", {})
    candidate_j = candidate["training"].get("current_jacobian", {})
    if not control_j or control_j.get("coefficient") != 0:
        raise ValueError("matched control must record value-only supervision on the same sidecar")
    coefficient = candidate_j.get("coefficient", 0)
    if not isinstance(coefficient, (float, int)) or not np.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("candidate must record a positive current-Jacobian coefficient")
    if candidate_j.get("sha256") != derivative_sha or control_j.get("sha256") != derivative_sha:
        raise ValueError("training derivative sidecar differs from the screening labels")
    for field in ("completion_marker_sha256", "batch_size", "loss_cap", "training_rows", "derivative_forward"):
        if field not in control_j or control_j[field] != candidate_j.get(field):
            raise ValueError(f"matched derivative metadata differs: {field}")


def validate_heldout_scope(parent_partition: np.ndarray, parent_temperature: np.ndarray,
                           parent_regime: np.ndarray, partition: np.ndarray,
                           temperature: np.ndarray, regime: np.ndarray) -> None:
    """A missing temperature or regime is unavailable evidence, never a smaller score."""
    for code in (1, 2):
        for temp in np.unique(parent_temperature[parent_partition == code]):
            expected = np.unique(parent_regime[(parent_partition == code) & (parent_temperature == temp)])
            actual = np.unique(regime[(partition == code) & (temperature == temp)])
            if not np.array_equal(expected, actual):
                raise ValueError(f"held-out scope missing or changed at partition={code}, temperature={temp:g}K: "
                                 f"expected regimes {expected.tolist()}, found {actual.tolist()}")


def predict(model: torch.nn.Module, stats: NormStats, inputs: np.ndarray,
            geometry: np.ndarray, codes: np.ndarray, scales: np.ndarray,
            derivatives: bool, batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray | None]:
    """Differentiate the deployed source-frame function using float32 model inputs."""
    source_relative = inputs - inputs[:, 2:3]
    raw = _build_combined_input(source_relative, geometry)
    outside = np.any((raw < stats.input_min) | (raw > stats.input_max), axis=1)
    if outside.any():
        raise ValueError(f"{int(outside.sum())}/{len(raw)} screen rows are outside certified support")
    normalizer = normalizer_from_stats(stats)
    normalized = normalizer.normalize_inputs(source_relative, geometry).astype(np.float32)
    criterion = CurrentJacobianLoss(stats, scales)
    values, matrices = [], []
    for start in range(0, len(normalized), batch_size):
        x = torch.from_numpy(normalized[start:start+batch_size]).requires_grad_(derivatives)
        tc = torch.as_tensor(codes[start:start+batch_size], dtype=torch.long)
        with torch.set_grad_enabled(derivatives):
            prediction = model(x, tech_codes=tc)
            if derivatives:
                matrices.append(criterion.matrix(prediction, x, create_graph=False).detach().numpy())
        values.append(prediction.detach().numpy())
    physical = normalizer.denormalize_outputs(np.concatenate(values))
    if list(stats.output_columns or ())[:1] == ["i_s"]:
        # Source-basis bundle: report canonical terminal order (i_d, i_g, i_b, ...).
        physical[:, 0] = -(physical[:, 0] + physical[:, 1] + physical[:, 2])
    elif list(stats.output_columns or ()) == list(KCL_CLOSURE_OUTPUT_COLUMN_ORDER):
        # Four-current bundle: apply the runtime's KCL projection, then report
        # canonical (i_d, i_g, i_b, qd, qg, qb); i_s follows from exact closure.
        order = [0, 1, 3, 2]  # heads (D, G, B, S) -> terminals (D, G, S, B)
        projected, _ = kcl_project(
            torch.from_numpy(physical[:, order]), None,
            torch.as_tensor(np.asarray(stats.output_std)[order], dtype=torch.float64),
            torch.as_tensor(np.asarray(stats.asinh_scale)[order], dtype=torch.float64))
        projected = projected.numpy()
        physical = np.column_stack([projected[:, [0, 1, 3]], physical[:, 4:]])
    jacobian = np.concatenate(matrices) if derivatives else None
    if not np.isfinite(physical).all() or (jacobian is not None and not np.isfinite(jacobian).all()):
        raise FloatingPointError("non-finite model value or derivative in rejection screen")
    return physical, jacobian


def derivative_metrics(prediction: np.ndarray, reference: np.ndarray, scales: np.ndarray) -> dict[str, Any]:
    error = np.abs(prediction-reference)
    normalized = error/scales
    return dict(rows=len(error), normalized_mae=float(normalized.mean()),
                normalized_p95=float(np.quantile(normalized, .95)),
                normalized_p99=float(np.quantile(normalized, .99)),
                entry_mae_s=error.mean(axis=0).tolist(),
                entry_p95_s=np.quantile(error, .95, axis=0).tolist(),
                entry_p99_s=np.quantile(error, .99, axis=0).tolist())


def compare_derivatives(control: np.ndarray, candidate: np.ndarray, reference: np.ndarray,
                        scales: np.ndarray, partition: np.ndarray, temperature: np.ndarray,
                        regimes: np.ndarray, floor: float,
                        minimum_improvement: float, tail_factor: float = 1.02) -> tuple[list[dict[str, Any]], list[str]]:
    """Require separate held-out gains and protect individual resolved-positive slopes."""
    expected = (len(partition), 4, 4)
    if any(values.shape != expected or not np.isfinite(values).all()
           for values in (control, candidate, reference)):
        raise ValueError("derivative screen needs aligned finite full-terminal matrices")
    records, rejected = [], []
    for code, name in ((1, "validation"), (2, "test")):
        mask = partition == code
        if not mask.any():
            raise ValueError(f"derivative sidecar contains no {name} rows")
        base = derivative_metrics(control[mask], reference[mask], scales)
        trial = derivative_metrics(candidate[mask], reference[mask], scales)
        records.append(dict(partition=name, temperature_k="all", regime="all", control=base, candidate=trial))
        if (trial["normalized_mae"] >= base["normalized_mae"]
                or trial["normalized_mae"] > (1-minimum_improvement)*base["normalized_mae"]):
            rejected.append(f"{name}: normalized derivative MAE did not improve by {minimum_improvement:.1%}")
        for temp in np.unique(temperature[mask]):
            for regime in np.unique(regimes[mask & (temperature == temp)]):
                group = mask & (temperature == temp) & (regimes == regime)
                resolved = reference[:, 0, 0] > floor
                relevant = np.isin(regimes, (0, 1, 2, 5))
                new_negative = group & resolved & relevant & (control[:, 0, 0] >= 0) & (candidate[:, 0, 0] < 0)
                count = int(new_negative.sum())
                base_group = derivative_metrics(control[group], reference[group], scales)
                trial_group = derivative_metrics(candidate[group], reference[group], scales)
                records.append(dict(partition=name, temperature_k=float(temp), regime=REGIMES[int(regime)],
                    control=base_group, candidate=trial_group,
                    resolved_positive_gds=int((group & resolved & relevant).sum()), new_negative_gds=count))
                if np.any(np.asarray(trial_group["entry_p95_s"]) > tail_factor*np.asarray(base_group["entry_p95_s"])+floor):
                    rejected.append(f"{name}/{temp:g}K/{REGIMES[int(regime)]}: derivative p95 tail regression")
                if count:
                    rejected.append(f"{name}/{temp:g}K/{REGIMES[int(regime)]}: {count} new negative resolved gds rows")
    return records, rejected


def compare_values(control: np.ndarray, candidate: np.ndarray, truth: np.ndarray,
                   inputs: np.ndarray, temperature: np.ndarray, polarity: float,
                   tail_factor: float) -> tuple[dict[str, Any], list[str]]:
    base_tails, base_leakage = physical_score(control, truth, inputs, temperature, polarity)
    trial_tails, trial_leakage = physical_score(candidate, truth, inputs, temperature, polarity)
    base_signs = sign_errors(control, truth, temperature)
    trial_signs = sign_errors(candidate, truth, temperature)
    rejected = []
    for index, temp in enumerate(np.unique(temperature)):
        if np.any(trial_tails[index] > tail_factor*base_tails[index] + TAIL_FLOORS):
            rejected.append(f"validation/{temp:g}K: current or charge p95/p99 tail regression")
        if np.any(trial_signs[index] > base_signs[index]):
            rejected.append(f"validation/{temp:g}K: resolved terminal-current sign regression")
    def finite_rank(rank: tuple[float, float]) -> list[float | None]:
        return [float(value) if np.isfinite(value) else None for value in rank]
    return dict(rows=len(truth), temperatures_k=np.unique(temperature).tolist(),
                terminal_order=["i_d", "i_g", "i_b", "i_s", "qd", "qg", "qb", "qs"],
                quantiles=[.95, .99], tail_factor=tail_factor, tail_floors=TAIL_FLOORS.tolist(),
                control=dict(absolute_error_tails=base_tails.tolist(), sign_errors=base_signs.tolist(),
                             off_log_decades=finite_rank(base_leakage)),
                candidate=dict(absolute_error_tails=trial_tails.tolist(), sign_errors=trial_signs.tolist(),
                               off_log_decades=finite_rank(trial_leakage))), rejected


def screen(args: argparse.Namespace) -> dict[str, Any]:
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    validate_canonical_dataset(args.data)
    labels = load_current_jacobian(args.current_jacobian, args.data)
    if labels.metadata.get("tech") != args.tech or labels.metadata.get("device") != args.device:
        raise ValueError("derivative label technology/polarity differs from the declared screen")
    dataset_sha, derivative_sha = _sha256(args.data), _sha256(args.current_jacobian)
    markers = [json.loads(Path(str(path)+".complete").read_text()) for path in (args.control, args.candidate)]
    validate_matched_markers(*markers, dataset_sha, derivative_sha, args.tech, args.device)
    parent_marker = json.loads(args.data.with_suffix(".npz.complete").read_text())
    if (markers[0]["dataset_source_commit"] != parent_marker["source_commit"]
            or markers[0]["dataset_completion_marker_sha256"] != _sha256(args.data.with_suffix(".npz.complete"))):
        raise ValueError("bundle parent provenance does not match the frozen data completion marker")
    artifact_paths = [args.data, args.data.with_suffix(".npz.complete"),
                      args.data.with_name(args.data.stem+"_tech_variant_labels.npy"),
                      args.current_jacobian, Path(str(args.current_jacobian)+".complete"), Path(__file__)]
    for path, marker in zip((args.control, args.candidate), markers):
        artifact_paths.extend([path, Path(str(path)+".complete"), path.parent/marker["normalization"]])
    initial_hashes = {str(path.resolve()): _sha256(path) for path in artifact_paths}
    variant_codes = np.load(args.data.with_name(args.data.stem+"_tech_variant_labels.npy"), allow_pickle=False)
    with np.load(args.data, allow_pickle=False) as data:
        if "meta_origin_rows" not in data.files:
            raise ValueError("J rejection screening requires frozen O data")
        row_ids = data["row_ids"]
        validation = np.flatnonzero(data["split_partition"] == 1)
        all_geometry, all_inputs, all_outputs = data["geometry"], data["inputs"], data["outputs"]
        if all_outputs.dtype != np.float64:
            raise ValueError("physical value screening requires raw float64 parent labels")
        value_selection = stratified_sample_indices(
            np.column_stack([variant_codes[validation], all_geometry[validation, :3]]),
            min(args.value_rows, len(validation)), args.subset_seed)
        value_indices = validation[value_selection]
        heldout = labels.partition != 0
        derivative_row_ids = labels.row_ids[heldout]
        order = np.argsort(row_ids)
        derivative_indices = order[np.searchsorted(row_ids[order], derivative_row_ids)]
        x, geometry, truth = all_inputs[value_indices], all_geometry[value_indices], all_outputs[value_indices]
        dx, dg, dy = all_inputs[derivative_indices], all_geometry[derivative_indices], all_outputs[derivative_indices]
        value_row_ids = row_ids[value_indices]
        validate_heldout_scope(data["split_partition"], all_geometry[:, 2],
                              bias_regimes(all_inputs, all_outputs, args.device), labels.partition[heldout],
                              dg[:, 2], bias_regimes(dx, dy, args.device))
    def local_codes(indices: np.ndarray) -> np.ndarray:
        result = []
        for code in variant_codes[indices]:
            pair = CODE_TO_TECH_VARIANT[int(code)]
            if pair[0] != args.tech:
                raise ValueError("screen rows contain a different technology")
            result.append(LOCAL_VARIANT_CODES[args.tech][pair])
        return np.asarray(result, dtype=np.int64)
    value_codes, derivative_codes = local_codes(value_indices), local_codes(derivative_indices)
    predictions, jacobians = [], []
    for path in (args.control, args.candidate):
        cached, stats, _, _ = _load_artifacts(path)
        model = copy.deepcopy(cached).cpu().eval()
        values, _ = predict(model, stats, x, geometry, value_codes, labels.scales, False, args.batch_size)
        _, jacobian = predict(model, stats, dx, dg, derivative_codes, labels.scales, True, args.batch_size)
        predictions.append(values)
        jacobians.append(jacobian)
    records, rejection = compare_derivatives(*jacobians, labels.jacobian[heldout], labels.scales,
        labels.partition[heldout], dg[:, 2], bias_regimes(dx, dy, args.device),
        float(labels.metadata["conductance_floor"]), args.minimum_improvement, args.tail_factor)
    values, tail_rejection = compare_values(*predictions, truth, x, geometry[:, 2],
                                            1.0 if args.device == "nmos" else -1.0, args.tail_factor)
    rejection.extend(tail_rejection)
    if any(_sha256(Path(path)) != digest for path, digest in initial_hashes.items()):
        raise ValueError("screen artifacts or source changed during evaluation")
    arrays_path = args.output.with_suffix(".npz")
    np.savez_compressed(arrays_path, value_row_ids=value_row_ids, derivative_row_ids=derivative_row_ids,
                        derivative_partition=labels.partition[heldout], reference_values=truth,
                        control_values=predictions[0], candidate_values=predictions[1],
                        reference_jacobian=labels.jacobian[heldout], control_jacobian=jacobians[0],
                        candidate_jacobian=jacobians[1], derivative_scales=labels.scales)
    return dict(status="REJECTED" if rejection else "SCREEN_PASS", rejection_reasons=rejection,
                qualification_passed=False, convergence="NOT_APPLICABLE: fixed-bias device evaluation; no circuit solve",
                next_requirement="A survivor still requires the complete 92-job/366-row pilot circuit inventory.",
                tech=args.tech, device=args.device, terminal_jacobian_order=["d", "g", "s", "b"],
                derivative_metrics=records, value_metrics=values,
                inference=dict(device="cpu", torch_threads=torch.get_num_threads(), omp_threads=1, mkl_threads=1),
                rule=dict(name="current-jacobian-rejection-v1", minimum_improvement=args.minimum_improvement,
                          value_rows=args.value_rows, subset_seed=args.subset_seed, tail_factor=args.tail_factor,
                          heldout_usage="post-training rejection only; no coefficient or epoch selection"),
                matched_training=dict(source_commit=markers[0]["training"]["training_commit"],
                    seed=markers[0]["training"]["seed"], optimizer_steps=markers[0]["training"]["optimizer_steps"],
                    control_selected_epoch=markers[0]["training"].get("selected_epoch"),
                    candidate_selected_epoch=markers[1]["training"].get("selected_epoch"),
                    coefficient=markers[1]["training"]["current_jacobian"]["coefficient"]),
                provenance=dict(dataset_sha256=dataset_sha, derivative_sha256=derivative_sha,
                    control_marker_sha256=_sha256(Path(str(args.control)+".complete")),
                    candidate_marker_sha256=_sha256(Path(str(args.candidate)+".complete")),
                    screen_source_sha256=_sha256(Path(__file__)), rows_and_predictions_sha256=_sha256(arrays_path)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "data", "current-jacobian", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--tech", choices=("tsmc5", "tsmc12"), required=True)
    parser.add_argument("--device", choices=("nmos", "pmos"), required=True)
    parser.add_argument("--minimum-improvement", type=float, default=.05)
    parser.add_argument("--tail-factor", type=float, default=1.02)
    parser.add_argument("--value-rows", type=int, default=50000)
    parser.add_argument("--subset-seed", type=int, default=20261003)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (not args.output.is_relative_to(ROOT/"results") or args.output.suffix != ".json"
            or not np.isfinite(args.minimum_improvement) or not 0 <= args.minimum_improvement < 1
            or not np.isfinite(args.tail_factor) or args.tail_factor < 1
            or not 1 <= args.value_rows <= 50000 or args.batch_size < 1):
        parser.error("invalid frozen screen settings or output (must be a results/ JSON path)")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError("use a new isolated rejection-screen output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = screen(args)
    except Exception as exc:
        report = dict(status="ERROR", qualification_passed=False,
                      convergence="NOT_APPLICABLE: no circuit solve", rejection_reasons=[str(exc)],
                      error_type=type(exc).__name__, tech=args.tech, device=args.device)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps(dict(status=report["status"], report=str(args.output),
                         rejection_reasons=report["rejection_reasons"])), flush=True)
    return {"SCREEN_PASS": 0, "REJECTED": 1, "ERROR": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
