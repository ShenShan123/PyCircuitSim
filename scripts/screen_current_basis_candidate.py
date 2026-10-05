"""Reject a changed-current-basis DirectNet candidate against its matched C control.

The candidate learns ``i_s`` and derives ``i_d`` by KCL (``--basis source``),
or learns all four currents and KCL-projects them (``--basis kcl``); the
control is the default drain basis. Both must be clean from-scratch bundles on the exact
frozen C dataset with an identical recipe, commit, GPU and update count; only
the current basis and its fitted normalization may differ. Predictions are
compared in canonical terminal order with the W screen's value, sign,
off-current and full-Jacobian guards. Held-out rows are rejection-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from neural_network.data.contracts import (  # noqa: E402
    CURRENT_BASIS_COLUMN_ORDERS, FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
)
from neural_network.data.current_jacobian import bias_regimes, load_current_jacobian  # noqa: E402
from neural_network.data.dataset import _sha256, validate_canonical_dataset  # noqa: E402
from neural_network.data.sampling import stratified_sample_indices  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import _load_artifacts  # noqa: E402
from scripts.screen_current_jacobian_candidate import (  # noqa: E402
    MATCHED_TRAINING_FIELDS, predict, validate_heldout_scope,
)
from scripts.screen_worst_group_candidate import (  # noqa: E402
    DERIVATIVE_FLOOR, SUBSET_SEED, TAIL_FACTOR, _codes, _read_data,
    compare_derivative_guards, compare_values, screen_status, validate_original_rows,
)
from scripts.v777_select_checkpoint import TAIL_FLOORS  # noqa: E402

# The fitted normalization legitimately differs between bases.
BASIS_FIELDS = tuple(field for field in MATCHED_TRAINING_FIELDS if field != "normalization_rule")


def validate_matched_markers(control: dict[str, Any], candidate: dict[str, Any],
                             dataset_sha: str, tech: str, device: str,
                             basis: str = "source") -> None:
    """Require one clean recipe on the frozen C data; only the current basis differs."""
    if basis not in CURRENT_BASIS_COLUMN_ORDERS or basis == "drain":
        raise ValueError(f"candidate basis must be a changed basis, got {basis!r}")
    expected = {"control": list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
                "candidate": list(CURRENT_BASIS_COLUMN_ORDERS[basis])}
    for name, marker in (("control", control), ("candidate", candidate)):
        if marker.get("family") != "directnet-full" or marker.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"{name} must be a DirectNet bundle on the exact frozen C dataset")
        if marker.get("output_columns") != expected[name]:
            raise ValueError(f"{name} output columns must be {expected[name]}")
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
                or training.get("worst_group") or training.get("normalization_from")
                or training.get("selection") or training["id_asinh_scale"] is not None):
            raise ValueError(f"{name} is not a clean from-scratch single-mechanism comparison")
        if not isinstance(training["optimizer_steps"], int) or training["optimizer_steps"] < 1:
            raise ValueError(f"{name} has no positive optimizer-update count")
    if control["training"].get("current_basis") is not None:
        raise ValueError("control must use the default drain basis")
    if candidate["training"].get("current_basis") != basis:
        raise ValueError(f"candidate must record current_basis={basis}")
    for field in ("dataset_source_commit", "dataset_completion_marker_sha256"):
        if not control.get(field) or control[field] != candidate.get(field):
            raise ValueError(f"matched bundle metadata differs: {field}")
    for field in BASIS_FIELDS:
        if control["training"][field] != candidate["training"][field]:
            raise ValueError(f"matched training metadata differs: {field}")


def screen(args: argparse.Namespace,
           validate_markers: Callable[..., None] | None = None) -> dict[str, Any]:
    """Run the guards; ``validate_markers`` replaces the basis provenance check."""
    torch.set_num_threads(1)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    validate_canonical_dataset(args.data)
    dataset_sha = _sha256(args.data)
    markers = [json.loads(Path(str(path)+".complete").read_text()) for path in (args.control, args.candidate)]
    if validate_markers is None:
        validate_matched_markers(*markers, dataset_sha, args.tech, args.device, args.basis)
    else:
        validate_markers(*markers, dataset_sha, args.tech, args.device)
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
    paths = [args.data, completion, code_path, Path(__file__),
             ROOT/"scripts/screen_current_jacobian_candidate.py",
             ROOT/"scripts/screen_worst_group_candidate.py", ROOT/"scripts/v777_select_checkpoint.py",
             ROOT/"external_compact_models/neural_network/data/current_jacobian.py",
             ROOT/"external_compact_models/neural_network/losses/current_jacobian.py",
             ROOT/"external_compact_models/neural_network/models/kcl_closure.py",
             args.current_jacobian, Path(str(args.current_jacobian)+".complete"), args.jacobian_data,
             args.jacobian_data.with_suffix(".npz.complete")]
    arrays: dict[str, np.ndarray] = {"value_row_ids": data["row_ids"][indices], "reference_values": truth}
    labels = load_current_jacobian(args.current_jacobian, args.jacobian_data)
    if labels.metadata.get("tech") != args.tech or labels.metadata.get("device") != args.device:
        raise ValueError("derivative sidecar technology or polarity differs")
    origin = _read_data(args.jacobian_data)
    origin_code_path = args.jacobian_data.with_name(args.jacobian_data.stem+"_tech_variant_labels.npy")
    origin_codes = np.load(origin_code_path, allow_pickle=False)
    paths.append(origin_code_path)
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
    arrays.update(derivative_row_ids=derivative_ids, derivative_partition=labels.partition[heldout],
                  reference_jacobian=labels.jacobian[heldout], derivative_scales=labels.scales)
    for path, marker in zip((args.control, args.candidate), markers):
        paths.extend([path, Path(str(path)+".complete"), path.parent/marker["normalization"]])
    initial_hashes = {str(path.resolve()): _sha256(path) for path in paths}
    predictions, matrices = [], []
    for name, path in zip(("control", "candidate"), (args.control, args.candidate)):
        cached, stats, _, _ = _load_artifacts(path)
        model = copy.deepcopy(cached).cpu().eval()
        prediction, _ = predict(model, stats, x, geo, codes, np.ones((4, 4)), False, args.batch_size)
        _, matrix = predict(model, stats, dx, dg, dc, labels.scales, True, args.batch_size)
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
    return dict(status=screen_status(rejected, True), rejection_reasons=rejected,
        qualification_passed=False, convergence="NOT_APPLICABLE: fixed-bias device evaluation; no circuit solve",
        tech=args.tech, device=args.device, value_metrics=values, derivative_metrics=derivative_records,
        derivative_status="COMPLETE",
        next_requirement="Survivors still require the 648-point origin screen, matched-bias Miller "
                         "check and the complete pilot circuit inventory.",
        rules=dict(value_rows=args.value_rows, subset_seed=SUBSET_SEED, tail_factor=TAIL_FACTOR,
            tail_floors=TAIL_FLOORS.tolist(), derivative_floor_s=DERIVATIVE_FLOOR,
            off_median_decades_strict_upper=.5, off_p95="no worse than control",
            derivative_improvement_required=False,
            terminal_order=["i_d", "i_g", "i_b", "i_s", "qd", "qg", "qb", "qs"],
            heldout_usage="post-training rejection only; no epoch selection"),
        basis=args.basis,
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
    parser.add_argument("--basis", choices=["source", "kcl", "kcl_split"], default="source")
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
    return {"SCREEN_PASS": 0, "REJECTED": 1, "ERROR": 2, "INCOMPLETE": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
