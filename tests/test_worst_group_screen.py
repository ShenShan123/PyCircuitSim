"""W rejection evidence cannot relax tails, change lineage, or claim qualification."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from scripts.screen_worst_group_candidate import (
    MATCHED_TRAINING_FIELDS, compare_derivative_guards, compare_values,
    screen_status, validate_calibration_trace, validate_matched_markers,
    validate_original_rows,
)


def _markers() -> tuple[dict[str, Any], dict[str, Any]]:
    training = {field: None for field in MATCHED_TRAINING_FIELDS}
    training.update(tech_scope="tsmc5", training_commit="a"*40, training_dirty=False,
        amp=False, split_mode="combo", optimizer_steps=20, seed=42, p_unknown=.1,
        config=dict(trunk_hidden=256, trunk_layers=5, batch_size=2048))
    marker = dict(family="directnet-full", dataset_sha256="c"*64,
        checkpoint="tsmc5_dnf_medium_nmos_best.pt", training=training,
        dataset_source_commit="b"*40, dataset_completion_marker_sha256="d"*64,
        normalization_sha256="e"*64)
    candidate = copy.deepcopy(marker)
    candidate["training"]["worst_group"] = dict(coefficient=.001, weight_cap=4., specification={})
    return marker, candidate


def test_w_matches_control_only_on_the_registered_objective() -> None:
    control, candidate = _markers()
    validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos")
    for field, value in (("seed", 7), ("visible_devices", "GPU-other"),
                         ("optimizer_steps", 21), ("training_dirty", True),
                         ("current_jacobian", {"coefficient": .01}), ("selection", {"rule": "test"})):
        changed = copy.deepcopy(candidate)
        changed["training"][field] = value
        with pytest.raises(ValueError):
            validate_matched_markers(control, changed, "c"*64, "tsmc5", "nmos")


def _calibration(candidate: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    groups = dict(floors=[1.] * 6, min_count=64, scale_quantile=.9,
                  metadata=dict(train_row_ids_sha256="f"*64))
    candidate["training"]["worst_group"]["specification"] = groups
    report = dict(schema="worst-group-gradient-calibration-v1", role="train-only-diagnostic",
        tech="tsmc5", device="nmos", dataset_sha256="c"*64, optimizer_steps=0,
        dataset_completion_marker_sha256="d"*64, forward_mode="train",
        rule="min(0.01,0.1*median(base_gradient_norm/worst_gradient_norm))",
        sampling_seed=20261003, initialization_seed=42, batches=32, batch_size=2048,
        amp=False, coefficient_frozen_across_future_seeds=True,
        records=[dict(rows=2048, base_gradient_norm=1., worst_gradient_norm=100.)]*32,
        coefficient=.001, weight_cap=4., objective_floors=[1.] * 6,
        entire_training_split_row_ids_sha256="f"*64,
        model=dict(family="directnet-full", size="medium", hidden=256, hidden_layers=6, p_unknown=.1))
    return report, groups


def test_calibration_trace_rejects_manual_coefficient_or_group_drift() -> None:
    _, candidate = _markers()
    calibration, groups = _calibration(candidate)
    validate_calibration_trace(calibration, groups, candidate, "c"*64, "tsmc5", "nmos")
    changed = copy.deepcopy(candidate)
    changed["training"]["worst_group"]["coefficient"] = .002
    with pytest.raises(ValueError, match="coefficient"):
        validate_calibration_trace(calibration, groups, changed, "c"*64, "tsmc5", "nmos")
    changed = copy.deepcopy(candidate)
    changed["training"]["worst_group"]["specification"]["floors"][0] = 2.
    with pytest.raises(ValueError, match="group scales"):
        validate_calibration_trace(calibration, groups, changed, "c"*64, "tsmc5", "nmos")


def _original_arrays() -> dict[str, np.ndarray]:
    return dict(row_ids=np.array([50, 10]), inputs=np.arange(8.).reshape(2, 4),
        geometry=np.arange(30.).reshape(2, 15), outputs=np.arange(12.).reshape(2, 6),
        split_partition=np.array([0, 1]), split_rank=np.array([4, 7]),
        meta_parent_dataset_sha256=np.array("original-parent-not-C-hash"),
        meta_parent_split_sha256=np.array("original-split"))


def test_origin_preserves_c_rows_even_when_physical_row_order_changes() -> None:
    control = _original_arrays()
    origin = {key: (value[::-1].copy() if value.ndim else value.copy()) for key, value in control.items()}
    codes = np.array([1, 2])
    mapping = validate_original_rows(control, origin, codes, codes[::-1])
    assert mapping.tolist() == [1, 0]
    # Shared parent hashes are insufficient if one original label was changed.
    origin["outputs"][0, 0] += .1
    with pytest.raises(ValueError, match="original C outputs"):
        validate_original_rows(control, origin, codes, codes[::-1])


@pytest.mark.parametrize("field", ["inputs", "geometry", "split_partition", "split_rank"])
def test_origin_lineage_rejects_physical_or_partition_changes(field: str) -> None:
    control = _original_arrays()
    origin = copy.deepcopy(control)
    origin[field].flat[0] += 1
    with pytest.raises(ValueError, match=f"original C {field}"):
        validate_original_rows(control, origin, np.array([1, 2]), np.array([1, 2]))


def _value_arguments() -> dict[str, Any]:
    truth = np.tile([1e-5, 1e-8, 1e-8, 1e-16, 1e-16, 1e-16], (40, 1))
    control = truth * 1.1
    candidate = truth * 1.05
    return dict(control=control, candidate=candidate, truth=truth,
        inputs=np.tile([.5, 0., 0., 0.], (40, 1)), temperature=np.repeat([300.15, 398.15], 20), polarity=1.)


def test_value_screen_protects_each_temperature_not_aggregate_leakage() -> None:
    args = _value_arguments()
    records, rejected = compare_values(**args)
    assert len(records) == 2 and not rejected
    args["candidate"][20:, 0] = args["truth"][20:, 0] * 1.2
    _, rejected = compare_values(**args)
    assert any("398.15K: off-current p95" in reason for reason in rejected)


def test_value_screen_counts_zero_predictions_as_unresolved_rejection() -> None:
    args = _value_arguments()
    args["candidate"][0, 0] = 0.
    records, rejected = compare_values(**args)
    assert records[0]["candidate_off_zero_predictions"] == 1
    assert records[0]["candidate"]["off_log_decades"] == [None, None]
    assert any("unresolved off-current" in reason for reason in rejected)


def test_value_screen_preserves_charge_and_derived_source_tails() -> None:
    args = _value_arguments()
    args["candidate"][:, 4] += 1e-15
    _, rejected = compare_values(**args)
    assert any("current or charge" in reason for reason in rejected)


def test_w_derivative_guard_accepts_no_change_without_improvement() -> None:
    reference = np.ones((4, 4, 4))
    control = reference * 1.1
    args = dict(control=control, candidate=control.copy(), reference=reference,
        scales=np.ones((4, 4)), partition=np.array([1, 1, 2, 2]),
        temperature=np.array([300.15, 398.15]*2), regimes=np.array([1, 2, 1, 2]))
    records, rejected = compare_derivative_guards(**args)
    assert len(records) == 4 and not rejected
    args["candidate"][0, 0, 0] = -.1
    _, rejected = compare_derivative_guards(**args)
    assert any("new negative resolved gds" in reason for reason in rejected)
    args["candidate"] = control.copy()
    args["candidate"][1, 2, 3] = 1.2
    _, rejected = compare_derivative_guards(**args)
    assert any("398.15K/negative_origin: derivative p95" in reason for reason in rejected)


def test_value_only_stage_cannot_pass_and_rejection_remains_rejection() -> None:
    assert screen_status([], False) == "INCOMPLETE"
    assert screen_status([], True) == "SCREEN_PASS"
    assert screen_status(["tail failed"], False) == "REJECTED"


def test_missing_assets_are_infrastructure_error_not_scientific_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import screen_worst_group_candidate as script
    monkeypatch.setattr(script, "ROOT", tmp_path)
    output = tmp_path / "results" / "missing.json"
    monkeypatch.setattr(sys, "argv", ["screen", "--control", "missing_control.pt", "--candidate", "missing_candidate.pt",
        "--data", str(tmp_path / "missing.npz"), "--calibration", "missing_calibration.json",
        "--tech", "tsmc5", "--device", "nmos", "--output", str(output)])
    assert script.main() == 2
    report = json.loads(output.read_text())
    assert report["status"] == "ERROR" and not report["qualification_passed"]
    assert report["convergence"].startswith("NOT_APPLICABLE")


def test_calibration_rows_reconstruct_train_only_sampling_not_a_claimed_hash() -> None:
    import hashlib
    from scripts.screen_worst_group_candidate import validate_calibration_rows
    n = 65540
    data = dict(row_ids=np.arange(100, 100+n), split_partition=np.zeros(n, dtype=np.int8),
                split_rank=np.arange(n))
    data["split_partition"][-1] = 1
    train_ids = data["row_ids"][:-1]
    report = dict(entire_training_split_row_ids_sha256=hashlib.sha256(train_ids.tobytes()).hexdigest())
    indices = np.random.default_rng(20261003).permutation(len(train_ids))[:65536].reshape(32, 2048)
    selection = dict(training_indices=indices, row_ids=train_ids[indices])
    validate_calibration_rows(data, report, selection)
    selection["row_ids"][0, 0] = data["row_ids"][-1]
    with pytest.raises(ValueError, match="train-only sampling"):
        validate_calibration_rows(data, report, selection)


def test_calibration_accepts_relocated_pdk_paths_only_with_identical_hashes(tmp_path: Path) -> None:
    from scripts.screen_worst_group_candidate import canonical_group_spec
    source = tmp_path / "PDKs"
    source.mkdir()
    (source / "private.l").write_text("fixture")
    relocated = tmp_path / "snapshot_PDKs"
    relocated.symlink_to(source, target_is_directory=True)
    _, candidate = _markers()
    calibration, groups = _calibration(candidate)
    original = str(source / "private.l")
    alias = str(relocated / "private.l")
    groups["metadata"]["source_pdk_sha256"] = {original: "a"*64}
    candidate["training"]["worst_group"]["specification"] = copy.deepcopy(groups)
    candidate["training"]["worst_group"]["specification"]["metadata"]["source_pdk_sha256"] = {alias: "a"*64}
    validate_calibration_trace(calibration, groups, candidate, "c"*64, "tsmc5", "nmos")
    assert groups["metadata"]["source_pdk_sha256"] == {original: "a"*64}
    changed = copy.deepcopy(groups)
    changed["metadata"]["source_pdk_sha256"][alias] = "b"*64
    with pytest.raises(ValueError, match="conflicting PDK content hashes"):
        canonical_group_spec(changed)
    candidate["training"]["worst_group"]["specification"]["metadata"]["source_pdk_sha256"][alias] = "b"*64
    with pytest.raises(ValueError, match="group scales"):
        validate_calibration_trace(calibration, groups, candidate, "c"*64, "tsmc5", "nmos")
