#!/usr/bin/env python3
"""Reject a DirectNet candidate against a matched control on held-out physical guards.

Both bundles must be clean from-scratch DirectNet runs on the exact frozen C
dataset with one recipe. ``--allow-differ`` names the training fields allowed to
differ (the mechanism under test, or ``seed`` when measuring retraining noise
for veto calibration). Values are scored on a fixed stratified validation
subset of C; full 4x4 terminal-current Jacobians are scored on the held-out
rows of a checked derivative sidecar (``scripts/prepare_current_jacobian_data.py``)
over the O parent. Held-out rows are rejection-only. Exit codes: 0 screen pass,
1 scientific rejection, 2 invalid or missing evidence.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Sequence

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from neural_network.config import CODE_TO_TECH_VARIANT, LOCAL_VARIANT_CODES  # noqa: E402
from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER  # noqa: E402
from neural_network.data.current_jacobian import bias_regimes, load_current_jacobian  # noqa: E402
from neural_network.data.dataset import _sha256, validate_canonical_dataset  # noqa: E402
from neural_network.data.normalize import NormStats, _build_combined_input, normalizer_from_stats  # noqa: E402
from neural_network.data.sampling import stratified_sample_indices  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import _load_artifacts  # noqa: E402

QUANTUM = 2.0 ** -42
TAIL_FLOORS = np.asarray([200 * QUANTUM] * 4 + [1e-20] * 4)
TAIL_FACTOR = 1.02
DERIVATIVE_FLOOR = 1e-12
SUBSET_SEED = 20261003
REGIMES = ("zero", "positive_origin", "negative_origin", "reverse", "weak", "on")
MATCHED_TRAINING_FIELDS = (
    "config", "tech_scope", "class_weights", "init_from", "p_unknown", "split_mode",
    "id_asinh_scale", "normalization_rule", "seed", "training_commit", "torch", "cuda",
    "device", "gpu_name", "visible_devices", "tf32_matmul", "tf32_cudnn", "deterministic_algorithms",
    "cudnn_deterministic", "cudnn_benchmark", "amp", "swa_mode", "ema_decay",
    "cosine_epochs", "split_order_sha256", "epochs_run", "optimizer_steps", "ema_updates",
)


def terminals(values: np.ndarray) -> np.ndarray:
    """Independent surfaces plus source closure, in current/charge groups."""
    return np.column_stack([values[:, :3], -values[:, :3].sum(axis=1),
                            values[:, 3:], -values[:, 3:].sum(axis=1)])


def physical_score(
    prediction: np.ndarray, truth: np.ndarray, x: np.ndarray, temperature: np.ndarray,
    polarity: float,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Per-temperature p95/p99 terminal tails and worst off-current log errors."""
    error = np.abs(terminals(prediction) - terminals(truth))
    tails, medians, p95s = [], [], []
    for temp in np.unique(temperature):
        group = temperature == temp
        tails.append(np.quantile(error[group], [.95, .99], axis=0))
        off = group & (abs(x[:, 1] - x[:, 2]) < .02) & (polarity * (x[:, 0] - x[:, 2]) > .3)
        off &= abs(truth[:, 0]) >= 20 * QUANTUM
        if not off.any():
            raise ValueError(f'validation subset lacks resolved off-current rows at {temp}')
        if np.any(prediction[off, 0] == 0):
            medians.append(float('inf'))
            p95s.append(float('inf'))
            continue
        logs = abs(np.log10(abs(prediction[off, 0]) / abs(truth[off, 0])))
        medians.append(float(np.median(logs)))
        p95s.append(float(np.quantile(logs, .95)))
    return np.stack(tails), (max(medians), max(p95s))


def sign_errors(prediction: np.ndarray, truth: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Count resolved-current sign mistakes separately for each temperature."""
    reference = terminals(truth)[:, :4]
    predicted = terminals(prediction)[:, :4]
    wrong = (np.sign(predicted) != np.sign(reference)) & (abs(reference) >= 20 * QUANTUM)
    return np.stack([wrong[temperature == temp].sum(axis=0)
                     for temp in np.unique(temperature)])


def physical_current_jacobian(stats: NormStats, prediction: torch.Tensor,
                              inputs: torch.Tensor) -> torch.Tensor:
    """Full D/G/S/B current Jacobian (A/V) of the deployed source-relative function.

    Matches the runtime: network gradients are taken in the input dtype, then
    the inverse asinh chain is applied in float64 (``hypot`` avoids squaring
    a large finite current). The source row and column follow closure.
    """
    std = torch.as_tensor(np.asarray(stats.output_std[:3]), dtype=torch.float64)
    mean = torch.as_tensor(np.asarray(stats.output_mean[:3]), dtype=torch.float64)
    scale = torch.as_tensor(np.asarray(stats.asinh_scale[:3]), dtype=torch.float64)
    input_std = torch.as_tensor(np.asarray(stats.input_std[:4]), dtype=torch.float64)
    physical = torch.sinh(prediction[:, :3].double() * std + mean) * scale
    factors = torch.hypot(scale, physical)
    rows = []
    for column in range(3):
        gradient = torch.autograd.grad(prediction[:, column].sum(), inputs,
                                       retain_graph=True)[0][:, :4].double()
        gradient = gradient * std[column] * factors[:, column, None] / input_std
        drain, gate, bulk = gradient[:, 0], gradient[:, 1], gradient[:, 3]
        rows.append(torch.stack((drain, gate, -(drain + gate + bulk), bulk), dim=1))
    drain, gate, bulk = rows
    return torch.stack((drain, gate, -(drain + gate + bulk), bulk), dim=1)


def predict(model: torch.nn.Module, stats: NormStats, inputs: np.ndarray,
            geometry: np.ndarray, codes: np.ndarray, derivatives: bool,
            batch_size: int = 1024) -> tuple[np.ndarray, np.ndarray | None]:
    """Physical values and, optionally, full current Jacobians on float32 inputs."""
    if (stats.mode != "asinh" or stats.asinh_scale is None
            or list(stats.output_columns or ()) != list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)):
        raise ValueError("screening requires canonical six-surface asinh normalization")
    source_relative = inputs - inputs[:, 2:3]
    raw = _build_combined_input(source_relative, geometry)
    outside = np.any((raw < stats.input_min) | (raw > stats.input_max), axis=1)
    if outside.any():
        raise ValueError(f"{int(outside.sum())}/{len(raw)} screen rows are outside certified support")
    normalizer = normalizer_from_stats(stats)
    normalized = normalizer.normalize_inputs(source_relative, geometry).astype(np.float32)
    values, matrices = [], []
    for start in range(0, len(normalized), batch_size):
        x = torch.from_numpy(normalized[start:start+batch_size]).requires_grad_(derivatives)
        tc = torch.as_tensor(codes[start:start+batch_size], dtype=torch.long)
        with torch.set_grad_enabled(derivatives):
            prediction = model(x, tech_codes=tc)
            if derivatives:
                matrices.append(physical_current_jacobian(stats, prediction, x).detach().numpy())
        values.append(prediction.detach().numpy())
    physical = normalizer.denormalize_outputs(np.concatenate(values))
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
        elif trial_log[1] > base_log[1]:
            # Regression vetoes only: an absolute leakage target belongs to an
            # arm's registration, not to the matched screen.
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


def screen_status(rejected: list[str]) -> str:
    return "REJECTED" if rejected else "SCREEN_PASS"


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


def validate_matched_markers(control: dict[str, Any], candidate: dict[str, Any], dataset_sha: str,
                             tech: str, device: str, allow_differ: Sequence[str] = ()) -> None:
    """One clean recipe on the frozen C data; only ``allow_differ`` fields may change."""
    unknown = sorted(set(allow_differ).difference(MATCHED_TRAINING_FIELDS))
    if unknown:
        raise ValueError(f"unknown --allow-differ fields: {unknown}")
    for name, marker in (("control", control), ("candidate", candidate)):
        if marker.get("family") != "directnet-full" or marker.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"{name} must be a DirectNet bundle on the exact frozen C dataset")
        if marker.get("output_columns") != list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER):
            raise ValueError(f"{name} must use the canonical six-surface output contract")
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
                or training["split_mode"] != "combo"):
            raise ValueError(f"{name} is not a clean from-scratch combo-split bundle")
        if not isinstance(training["optimizer_steps"], int) or training["optimizer_steps"] < 1:
            raise ValueError(f"{name} has no positive optimizer-update count")
    for field in ("dataset_source_commit", "dataset_completion_marker_sha256"):
        if not control.get(field) or control[field] != candidate.get(field):
            raise ValueError(f"matched bundle metadata differs: {field}")
    for field in MATCHED_TRAINING_FIELDS:
        if field not in allow_differ and control["training"][field] != candidate["training"][field]:
            raise ValueError(f"matched training metadata differs: {field}")


def screen(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    validate_canonical_dataset(args.data)
    dataset_sha = _sha256(args.data)
    markers = [json.loads(Path(str(path)+".complete").read_text()) for path in (args.control, args.candidate)]
    validate_matched_markers(*markers, dataset_sha, args.tech, args.device, args.allow_differ)
    completion = args.data.with_suffix(".npz.complete")
    parent_marker = json.loads(completion.read_text())
    if (markers[0]["dataset_source_commit"] != parent_marker["source_commit"]
            or markers[0]["dataset_completion_marker_sha256"] != _sha256(completion)):
        raise ValueError("bundle C provenance does not match its completion marker")
    code_path = args.data.with_name(args.data.stem+"_tech_variant_labels.npy")
    variant_codes = np.load(code_path, allow_pickle=False)
    data = _read_data(args.data)
    validation = np.flatnonzero(data["split_partition"] == 1)
    selected = stratified_sample_indices(
        np.column_stack((variant_codes[validation], data["geometry"][validation, :3])),
        min(args.value_rows, len(validation)), SUBSET_SEED,
    )
    indices = validation[selected]
    x, geo, truth = (data[name][indices] for name in ("inputs", "geometry", "outputs"))
    codes = _codes(variant_codes[indices], args.tech)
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
    dc = _codes(origin_codes[di], args.tech)
    paths = [args.data, completion, code_path, Path(__file__), args.current_jacobian,
             Path(str(args.current_jacobian)+".complete"), args.jacobian_data,
             args.jacobian_data.with_suffix(".npz.complete"), origin_code_path]
    for path, marker in zip((args.control, args.candidate), markers):
        paths.extend([path, Path(str(path)+".complete"), path.parent/marker["normalization"]])
    initial_hashes = {str(path.resolve()): _sha256(path) for path in paths}
    arrays: dict[str, np.ndarray] = {
        "value_row_ids": data["row_ids"][indices], "reference_values": truth,
        "derivative_row_ids": derivative_ids, "derivative_partition": labels.partition[heldout],
        "reference_jacobian": labels.jacobian[heldout], "derivative_scales": labels.scales}
    predictions, matrices = [], []
    for name, path in zip(("control", "candidate"), (args.control, args.candidate)):
        cached, stats, _, _ = _load_artifacts(path)
        model = copy.deepcopy(cached).cpu().eval()
        prediction, _ = predict(model, stats, x, geo, codes, False, args.batch_size)
        _, matrix = predict(model, stats, dx, dg, dc, True, args.batch_size)
        predictions.append(prediction)
        matrices.append(matrix)
        arrays[name+"_values"] = prediction
        arrays[name+"_jacobian"] = matrix
    polarity = 1. if args.device == "nmos" else -1.
    values, rejected = compare_values(*predictions, truth, x, geo[:, 2], polarity)
    derivative_records, guard_rejection = compare_derivative_guards(
        *matrices, labels.jacobian[heldout], labels.scales, labels.partition[heldout], dg[:, 2], regimes)
    rejected.extend(guard_rejection)
    if any(_sha256(Path(path)) != digest for path, digest in initial_hashes.items()):
        raise ValueError("screen artifacts changed during evaluation")
    arrays_path = args.output.with_suffix(".npz")
    np.savez_compressed(arrays_path, **arrays)
    training = markers[1]["training"]
    return dict(status=screen_status(rejected), rejection_reasons=rejected,
        qualification_passed=False, convergence="NOT_APPLICABLE: fixed-bias device evaluation; no circuit solve",
        tech=args.tech, device=args.device, allowed_differences=list(args.allow_differ),
        value_metrics=values, derivative_metrics=derivative_records,
        next_requirement="Survivors still require the 648-point origin screen, matched-bias Miller "
                         "check and the complete pilot circuit inventory.",
        rules=dict(value_rows=args.value_rows, subset_seed=SUBSET_SEED, tail_factor=TAIL_FACTOR,
            tail_floors=TAIL_FLOORS.tolist(), derivative_floor_s=DERIVATIVE_FLOOR,
            off_p95="no worse than control",
            terminal_order=["i_d", "i_g", "i_b", "i_s", "qd", "qg", "qb", "qs"],
            heldout_usage="post-training rejection only; no epoch selection"),
        matched_training=dict(source_commit=training["training_commit"], seed=training["seed"],
            optimizer_steps=training["optimizer_steps"], gpu=training["visible_devices"]),
        inference=dict(device="cpu", torch_threads=torch.get_num_threads(), omp_threads=1, mkl_threads=1),
        provenance=dict(artifacts_sha256=initial_hashes, rows_and_predictions_sha256=_sha256(arrays_path)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "data", "current_jacobian", "jacobian_data", "output"):
        parser.add_argument("--"+name.replace("_", "-"), dest=name, type=Path, required=True)
    parser.add_argument("--tech", choices=["tsmc5", "tsmc12"], required=True)
    parser.add_argument("--device", choices=["nmos", "pmos"], required=True)
    parser.add_argument("--allow-differ", nargs="*", default=[],
                        help="training metadata fields allowed to differ (e.g. seed, id_asinh_scale)")
    parser.add_argument("--value-rows", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (not args.output.is_relative_to(ROOT/"results") or args.output.suffix != ".json"
            or not 1 <= args.value_rows <= 50000 or args.batch_size < 1):
        parser.error("invalid output or screen settings")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError("use a fresh isolated rejection-screen output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = screen(args)
    except Exception as exc:
        report = dict(status="ERROR", qualification_passed=False, tech=args.tech, device=args.device,
                      convergence="NOT_APPLICABLE: no circuit solve", rejection_reasons=[str(exc)],
                      error_type=type(exc).__name__)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps(dict(status=report["status"], report=str(args.output),
                          rejection_reasons=report["rejection_reasons"])))
    return {"SCREEN_PASS": 0, "REJECTED": 1, "ERROR": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
