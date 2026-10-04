"""A J candidate must improve both held-out pools without hiding local regressions."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.data.normalize import NormStats
from scripts.screen_current_jacobian_candidate import (
    MATCHED_TRAINING_FIELDS, compare_derivatives, compare_values, predict,
    validate_heldout_scope, validate_matched_markers,
)


def _markers() -> tuple[dict[str, Any], dict[str, Any]]:
    training = {field: None for field in MATCHED_TRAINING_FIELDS}
    training.update(tech_scope="tsmc5", training_commit="a"*40, training_dirty=False,
                    amp=False, split_mode="combo", optimizer_steps=20, seed=42,
                    current_jacobian=dict(coefficient=0., sha256="d"*64,
                        completion_marker_sha256="e"*64, batch_size=128, loss_cap=10.,
                        training_rows=100, derivative_forward="eval-mode-physical-asinh-source-relative"))
    marker = dict(family="directnet-full", dataset_sha256="c"*64,
                  checkpoint="tsmc5_dnf_medium_nmos_best.pt", training=training,
                  dataset_source_commit="b"*40, dataset_completion_marker_sha256="f"*64,
                  normalization_sha256="e"*64)
    candidate = copy.deepcopy(marker)
    candidate["training"]["current_jacobian"]["coefficient"] = .01
    return marker, candidate


def test_matched_provenance_accepts_only_the_declared_objective_difference() -> None:
    control, candidate = _markers()
    validate_matched_markers(control, candidate, "c"*64, "d"*64, "tsmc5", "nmos")


@pytest.mark.parametrize("field,value", [
    ("seed", 7), ("optimizer_steps", 21), ("training_commit", "f"*40),
    ("split_order_sha256", "f"*64), ("amp", True), ("training_dirty", True),
    ("selection", {"rule": "test-selected"}), ("current_jacobian", {"coefficient": .01, "sha256": "a"*64}),
    ("visible_devices", "GPU-different-device"),
])
def test_provenance_rejects_unmatched_compute_or_data(field: str, value: Any) -> None:
    control, candidate = _markers()
    candidate["training"][field] = value
    with pytest.raises(ValueError):
        validate_matched_markers(control, candidate, "c"*64, "d"*64, "tsmc5", "nmos")


def test_zero_coefficient_control_still_requires_sidecar_provenance() -> None:
    control, candidate = _markers()
    del control["training"]["current_jacobian"]
    with pytest.raises(ValueError, match="same sidecar"):
        validate_matched_markers(control, candidate, "c"*64, "d"*64, "tsmc5", "nmos")


def _derivative_arguments() -> dict[str, Any]:
    return dict(control=np.full((4, 4, 4), 2.), candidate=np.full((4, 4, 4), 1.5),
                reference=np.ones((4, 4, 4)), scales=np.ones((4, 4)),
                partition=np.array([1, 1, 2, 2]), temperature=np.array([300.15, 398.15]*2),
                regimes=np.array([1, 5, 1, 5]), floor=1e-12, minimum_improvement=.05)


def test_derivative_gain_is_required_in_validation_and_test_separately() -> None:
    args = _derivative_arguments()
    records, rejected = compare_derivatives(**args)
    assert not rejected
    assert len(records) == 6
    args["candidate"][2:] = 2.
    _, rejected = compare_derivatives(**args)
    assert any(reason.startswith("test: normalized") for reason in rejected)


def test_average_gain_cannot_hide_new_resolved_negative_origin_slope() -> None:
    args = _derivative_arguments()
    args["candidate"][0, 0, 0] = -.1
    _, rejected = compare_derivatives(**args)
    assert any("new negative resolved gds" in reason for reason in rejected)


def test_average_gain_cannot_hide_one_temperature_terminal_derivative_tail() -> None:
    args = _derivative_arguments()
    args["candidate"][1, 1, 3] = 3.
    _, rejected = compare_derivatives(**args)
    assert any("398.15K/on: derivative p95 tail" in reason for reason in rejected)


def test_missing_expected_temperature_remains_a_failure() -> None:
    partition = np.array([1, 1, 2, 2])
    temperature = np.array([300.15, 398.15]*2)
    regimes = np.array([0, 5]*2)
    with pytest.raises(ValueError, match="scope missing"):
        validate_heldout_scope(partition, temperature, regimes,
                               partition[:3], temperature[:3], regimes[:3])


def test_charge_tail_regression_rejects_better_currents() -> None:
    truth = np.tile([1e-5, 1e-8, 1e-8, 1e-16, 1e-16, 1e-16], (20, 1))
    control = truth+np.array([1e-6, 1e-9, 1e-9, 1e-18, 1e-18, 1e-18])
    candidate = truth.copy()
    candidate[:, 3] += 1e-15
    inputs = np.tile([.5, 0, 0, 0], (20, 1))
    report, rejected = compare_values(control, candidate, truth, inputs, np.full(20, 300.15), 1., 1.02)
    assert report["rows"] == 20
    assert any("current or charge" in reason for reason in rejected)


class LinearSurfaces(torch.nn.Module):
    def forward(self, x: torch.Tensor, tech_codes: torch.Tensor) -> torch.Tensor:
        zero = x[:, 0]*0
        return torch.stack([x[:, 0]+.5*x[:, 1], .2*x[:, 1], .1*x[:, 3], zero, zero, zero], dim=1)


def test_predict_differentiates_source_relative_physical_asinh_surfaces() -> None:
    stats = NormStats(mode="asinh", input_mean=np.zeros(7), input_std=np.ones(7),
                     input_min=np.full(7, -1000.), input_max=np.full(7, 1000.),
                     output_mean=np.zeros(6), output_std=np.ones(6), asinh_scale=np.full(6, 1e-6))
    inputs = np.array([[.1, .2, 0, -.1], [1.1, 1.2, 1, .9]])
    geometry = np.tile([2., 16e-9, 300.15]+[0.]*12, (2, 1))
    values, jacobian = predict(LinearSurfaces(), stats, inputs, geometry,
                               np.zeros(2, dtype=np.int64), np.ones((4, 4)), True)
    np.testing.assert_allclose(values[0], values[1])
    assert jacobian is not None
    np.testing.assert_allclose(jacobian[0], jacobian[1])
    np.testing.assert_allclose(jacobian[:, 0, 0], 1e-6*np.cosh(.2), rtol=1e-7)
    np.testing.assert_allclose(jacobian.sum(axis=1), 0, atol=1e-20)
    np.testing.assert_allclose(jacobian.sum(axis=2), 0, atol=1e-20)


def test_infrastructure_failure_is_an_error_report_not_screen_pass(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import screen_current_jacobian_candidate as script

    monkeypatch.setattr(script, "ROOT", tmp_path)
    output = tmp_path/"results"/"missing.json"
    monkeypatch.setattr(sys, "argv", ["screen", "--control", "missing_control.pt", "--candidate", "missing_candidate.pt",
        "--data", str(tmp_path/"missing_data.npz"), "--current-jacobian", "missing_labels.npz",
        "--tech", "tsmc5", "--device", "nmos", "--output", str(output)])
    assert script.main() == 2
    report = json.loads(output.read_text())
    assert report["status"] == "ERROR"
    assert report["qualification_passed"] is False
    assert report["convergence"].startswith("NOT_APPLICABLE")
    assert report["rejection_reasons"]
