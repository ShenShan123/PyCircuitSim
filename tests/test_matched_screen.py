"""The matched rejection screen must score what the solver stamps and never hide
a local regression behind an aggregate, a changed recipe or a missing group."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER  # noqa: E402
from neural_network.data.normalize import NormStats  # noqa: E402
from neural_network.models.direct_net import DirectNet  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF  # noqa: E402
from scripts.screen_matched_candidate import (  # noqa: E402
    MATCHED_TRAINING_FIELDS, compare_derivative_guards, compare_values, predict,
    screen_status, validate_heldout_scope, validate_matched_markers, validate_original_rows,
)


def _markers() -> tuple[dict[str, Any], dict[str, Any]]:
    training = {field: None for field in MATCHED_TRAINING_FIELDS}
    training.update(tech_scope="tsmc5", training_commit="a"*40, training_dirty=False,
                    amp=False, split_mode="combo", optimizer_steps=20, seed=42)
    marker = dict(family="directnet-full", dataset_sha256="c"*64,
                  output_columns=list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
                  checkpoint="tsmc5_dnf_medium_nmos_best.pt", training=training,
                  dataset_source_commit="b"*40, dataset_completion_marker_sha256="f"*64)
    return marker, copy.deepcopy(marker)


def test_matched_provenance_allows_only_declared_differences() -> None:
    control, candidate = _markers()
    validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos")
    candidate["training"]["seed"] = 7
    with pytest.raises(ValueError, match="differs: seed"):
        validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos")
    validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos", ["seed"])
    with pytest.raises(ValueError, match="unknown --allow-differ"):
        validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos", ["selection"])


@pytest.mark.parametrize("field,value", [
    ("optimizer_steps", 21), ("training_commit", "f"*40), ("split_order_sha256", "f"*64),
    ("amp", True), ("training_dirty", True), ("visible_devices", "GPU-other"),
])
def test_provenance_rejects_unmatched_compute_or_data(field: str, value: Any) -> None:
    control, candidate = _markers()
    candidate["training"][field] = value
    with pytest.raises(ValueError):
        validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos")


def test_provenance_rejects_a_changed_output_contract() -> None:
    control, candidate = _markers()
    candidate["output_columns"] = ["i_s", "i_g", "i_b", "qd", "qg", "qb"]
    with pytest.raises(ValueError, match="canonical six-surface"):
        validate_matched_markers(control, candidate, "c"*64, "tsmc5", "nmos")


def _original_arrays() -> dict[str, np.ndarray]:
    return dict(row_ids=np.array([50, 10]), inputs=np.arange(8.).reshape(2, 4),
                geometry=np.arange(30.).reshape(2, 15), outputs=np.arange(12.).reshape(2, 6),
                split_partition=np.array([0, 1]), split_rank=np.array([4, 7]),
                meta_parent_dataset_sha256=np.array("original-parent-not-C-hash"),
                meta_parent_split_sha256=np.array("original-split"))


def test_origin_parent_must_preserve_every_c_row_and_label() -> None:
    control = _original_arrays()
    origin = {key: (value[::-1].copy() if value.ndim else value.copy()) for key, value in control.items()}
    codes = np.array([1, 2])
    assert validate_original_rows(control, origin, codes, codes[::-1]).tolist() == [1, 0]
    origin["outputs"][0, 0] += .1
    with pytest.raises(ValueError, match="original C outputs"):
        validate_original_rows(control, origin, codes, codes[::-1])


def _value_arguments() -> dict[str, Any]:
    truth = np.tile([1e-5, 1e-8, 1e-8, 1e-16, 1e-16, 1e-16], (40, 1))
    return dict(control=truth * 1.1, candidate=truth * 1.05, truth=truth,
                inputs=np.tile([.5, 0., 0., 0.], (40, 1)),
                temperature=np.repeat([300.15, 398.15], 20), polarity=1.)


def test_value_screen_protects_each_temperature_and_charge_tails() -> None:
    args = _value_arguments()
    records, rejected = compare_values(**args)
    assert len(records) == 2 and not rejected
    args["candidate"][20:, 0] = args["truth"][20:, 0] * 1.2
    _, rejected = compare_values(**args)
    assert any("398.15K: off-current p95" in reason for reason in rejected)
    args = _value_arguments()
    args["candidate"][:, 4] += 1e-15
    _, rejected = compare_values(**args)
    assert any("current or charge" in reason for reason in rejected)


def test_an_unchanged_candidate_passes_even_where_the_control_misses_targets() -> None:
    """Only regressions reject: C's own ~1-decade off-current error is no veto."""
    args = _value_arguments()
    args["control"][:, 0] = args["truth"][:, 0] * 30.0
    args["candidate"] = args["control"].copy()
    _, rejected = compare_values(**args)
    assert not rejected


def test_zero_off_current_predictions_are_unresolved_rejections() -> None:
    args = _value_arguments()
    args["candidate"][0, 0] = 0.
    records, rejected = compare_values(**args)
    assert records[0]["candidate_off_zero_predictions"] == 1
    assert any("unresolved off-current" in reason for reason in rejected)


def test_derivative_guard_rejects_local_slope_regressions() -> None:
    reference = np.ones((4, 4, 4))
    control = reference * 1.1
    args = dict(control=control, candidate=control.copy(), reference=reference,
                scales=np.ones((4, 4)), partition=np.array([1, 1, 2, 2]),
                temperature=np.array([300.15, 398.15]*2), regimes=np.array([1, 2, 1, 2]))
    records, rejected = compare_derivative_guards(**args)
    assert len(records) == 4 and not rejected and screen_status(rejected) == "SCREEN_PASS"
    args["candidate"][0, 0, 0] = -.1
    _, rejected = compare_derivative_guards(**args)
    assert any("new negative resolved gds" in reason for reason in rejected)
    args["candidate"] = control.copy()
    args["candidate"][1, 2, 3] = 1.2
    _, rejected = compare_derivative_guards(**args)
    assert any("398.15K/negative_origin: derivative p95" in reason for reason in rejected)
    assert screen_status(rejected) == "REJECTED"


def test_missing_expected_temperature_remains_a_failure() -> None:
    partition = np.array([1, 1, 2, 2])
    temperature = np.array([300.15, 398.15]*2)
    regimes = np.array([0, 5]*2)
    with pytest.raises(ValueError, match="scope missing"):
        validate_heldout_scope(partition, temperature, regimes,
                               partition[:3], temperature[:3], regimes[:3])


def test_screen_prediction_equals_the_runtime_stamp(tmp_path: Path) -> None:
    """A rejection screen is only meaningful if it scores what the solver stamps."""
    torch.manual_seed(5)
    model = DirectNet(input_dim=7, hidden_dim=8, n_layers=2, output_dim=6, num_tech_codes=2,
                      tech_embed_dim=2, tech_embed_dropout=0.0, unknown_code_id=1).eval()
    stats = NormStats(
        mode="asinh", input_mean=np.zeros(7), input_std=np.array([.4, .4, 1., .3, 1., 1e-8, 50.]),
        input_min=np.array([-1., -1., -1., -1., 0., 0., 200.]),
        input_max=np.array([1., 1., 1., 1., 8., 1e-6, 500.]),
        output_mean=np.array([.1, -.2, .05, 0., 0., 0.]), output_std=np.array([2., 1.5, 1., 1., 1., 1.]),
        asinh_scale=np.array([1e-6, 1e-9, 1e-10, 1e-16, 1e-16, 1e-16]),
        output_columns=list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER))
    checkpoint, norm = tmp_path / "probe_best.pt", tmp_path / "probe_norm.npz"
    torch.save(model.state_dict(), checkpoint)
    stats.save(str(norm))
    checkpoint.with_suffix(".pt.complete").write_text(json.dumps({
        "family": "directnet-full", "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "normalization": norm.name, "normalization_sha256": hashlib.sha256(norm.read_bytes()).hexdigest(),
        "output_columns": list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)}))
    device = NMOS_DNF("M1", ["d", "g", "s", "b"], str(checkpoint), L=16e-9, NFIN=2.0,
                      temperature=300.15, tech_code=0, multiplier=2.0)
    voltages = {"d": .53, "g": .31, "s": .12, "b": -.05}
    currents, jacobian = device.get_terminal_stamp(voltages)
    inputs = np.array([[voltages["d"], voltages["g"], voltages["s"], voltages["b"]]])
    geometry = np.concatenate([[2.0, 16e-9, 300.15], np.zeros(12)])[None]
    values, matrices = predict(model, stats, inputs, geometry, np.zeros(1, dtype=np.int64), True, 1)
    np.testing.assert_allclose(2.0 * values[0, :3], currents[[0, 1, 3]], rtol=1e-6, atol=1e-18)
    np.testing.assert_allclose(2.0 * matrices[0], jacobian, rtol=1e-6, atol=1e-18)
    np.testing.assert_allclose(matrices[0].sum(axis=0), 0, atol=1e-12 * np.abs(matrices[0]).max())
    np.testing.assert_allclose(matrices[0].sum(axis=1), 0, atol=1e-12 * np.abs(matrices[0]).max())


def test_missing_assets_are_an_error_report_not_a_rejection(tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import screen_matched_candidate as script
    monkeypatch.setattr(script, "ROOT", tmp_path)
    output = tmp_path / "results" / "missing.json"
    monkeypatch.setattr(sys, "argv", ["screen", "--control", "c.pt", "--candidate", "k.pt",
        "--data", str(tmp_path / "missing.npz"), "--current-jacobian", "j.npz",
        "--jacobian-data", "o.npz", "--tech", "tsmc5", "--device", "nmos", "--output", str(output)])
    assert script.main() == 2
    report = json.loads(output.read_text())
    assert report["status"] == "ERROR" and not report["qualification_passed"]
