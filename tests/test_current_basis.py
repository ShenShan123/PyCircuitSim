"""The source-current basis must change only which terminal closes by KCL.

Deriving the source by KCL amplifies drain/gate head error by up to 1e10 at
hot leakage biases (closure-cancellation census, plan revision 11). The
opt-in source basis learns ``i_s`` and derives ``i_d`` instead. These tests
pin that the stamps stay KCL- and translation-closed, that rejection screens
measure exactly what the runtime stamps, and that the default drain basis is
untouched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from neural_network.data.contracts import (  # noqa: E402
    FULL_TERMINAL_OUTPUT_COLUMN_ORDER, SOURCE_BASIS_OUTPUT_COLUMN_ORDER,
)
from neural_network.data.dataset import load_and_split_bsimar  # noqa: E402
from neural_network.data.normalize import NormStats  # noqa: E402
from neural_network.losses.current_jacobian import CurrentJacobianLoss  # noqa: E402
from neural_network.models.direct_net import DirectNet  # noqa: E402
from neural_network.training import trainer  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF, _FullTerminalNNBase  # noqa: E402

BASES = {"drain": FULL_TERMINAL_OUTPUT_COLUMN_ORDER, "source": SOURCE_BASIS_OUTPUT_COLUMN_ORDER}


def _dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(11)
    outputs = rng.uniform(-1e-5, 1e-5, (60, 6))
    # A hot-leakage-like row: mA drain/gate with a nA channel (source) current.
    outputs[0, :3] = (-2.0723e-3, 2.0723e-3 - 6.3535e-10 + 1.5e-11, -1.5e-11)
    arrays = dict(
        inputs=rng.uniform(-.5, .5, (60, 4)),
        geometry=np.column_stack([np.repeat([2, 3, 4], 20), np.full(60, 16e-9),
                                  np.full(60, 300.15), np.zeros((60, 12))]),
        outputs=outputs,
        meta_output_columns=np.asarray(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
        row_ids=np.arange(60), split_partition=np.repeat([0, 1, 2], 20),
        split_rank=np.tile(np.arange(20), 3),
    )
    monkeypatch.setattr("neural_network.eval.loo_labels.get_or_build_tech_variant_labels",
                        lambda *args, **kwargs: np.zeros(60, dtype=int))
    path = tmp_path / "data.npz"
    np.savez(path, **arrays)
    return path, arrays


def test_source_basis_learns_the_kcl_source_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, arrays = _dataset(tmp_path, monkeypatch)
    drain = load_and_split_bsimar(str(path), "nmos")
    source = load_and_split_bsimar(str(path), "nmos", current_basis="source")
    truth = arrays["outputs"][:20]
    np.testing.assert_array_equal(drain[0].raw_outputs, truth)
    assert drain[3].stats.output_columns == list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
    assert source[3].stats.output_columns == list(SOURCE_BASIS_OUTPUT_COLUMN_ORDER)
    learned = source[0].raw_outputs
    np.testing.assert_array_equal(learned[:, 1:], truth[:, 1:])
    np.testing.assert_array_equal(learned[:, 0], -(truth[:, 0] + truth[:, 1] + truth[:, 2]))
    # The hot row's 0.635 nA source current is learned directly, not by cancellation.
    assert learned[0, 0] == pytest.approx(6.3535e-10, rel=1e-9)
    # Only the current scale is refit; the other five columns keep their statistics.
    for name in ("output_mean", "output_std", "asinh_scale"):
        np.testing.assert_array_equal(getattr(source[3].stats, name)[1:],
                                      getattr(drain[3].stats, name)[1:])


@pytest.mark.parametrize("options", [{"current_basis": "gate"},
                                     {"current_basis": "source", "id_asinh_scale": 1e-7}])
def test_source_basis_rejects_unknown_or_mixed_transforms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: dict[str, object],
) -> None:
    path, _ = _dataset(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        load_and_split_bsimar(str(path), "nmos", **options)


@pytest.mark.parametrize("options", [{"init_from": "warm"}, {"id_asinh_scale": 1e-7},
                                     {"lam_worst_group": .1}, {"current_jacobian": "j.npz"}])
def test_trainer_keeps_the_source_basis_a_single_from_scratch_mechanism(
    options: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="single-mechanism"):
        trainer.train_directnet("unused.npz", current_basis="source", **options)


def test_default_drain_closure_is_unchanged() -> None:
    """The generalized helpers must reproduce the original drain-basis arithmetic."""
    rng = np.random.default_rng(3)
    independent = rng.normal(size=(3, 3))
    values = rng.normal(size=3)
    original = np.zeros((4, 4))
    original[np.ix_([0, 1, 3], [0, 1, 3])] = independent
    original[[0, 1, 3], 2] = -independent.sum(axis=1)
    original[2, :] = -original[[0, 1, 3], :].sum(axis=0)
    assert np.array_equal(_FullTerminalNNBase._closed_jacobian(independent), original)
    expected = np.array([values[0], values[1], -values.sum(), values[2]])
    assert np.array_equal(_FullTerminalNNBase._closed_values(values), expected)


def _bundle(tmp_path: Path, basis: str) -> tuple[NMOS_DNF, DirectNet, NormStats]:
    torch.manual_seed(5)
    model = DirectNet(input_dim=7, hidden_dim=8, n_layers=2, output_dim=6,
                      num_tech_codes=2, tech_embed_dim=2, tech_embed_dropout=0.0,
                      unknown_code_id=1)
    model.eval()
    stats = NormStats(
        mode="asinh", input_mean=np.zeros(7), input_std=np.array([.4, .4, 1., .3, 1., 1e-8, 50.]),
        input_min=np.array([-1., -1., -1., -1., 0., 0., 200.]),
        input_max=np.array([1., 1., 1., 1., 8., 1e-6, 500.]),
        output_mean=np.array([.1, -.2, .05, 0., 0., 0.]), output_std=np.array([2., 1.5, 1., 1., 1., 1.]),
        asinh_scale=np.array([1e-6, 1e-9, 1e-10, 1e-16, 1e-16, 1e-16]),
        output_columns=list(BASES[basis]),
    )
    checkpoint = tmp_path / f"{basis}_best.pt"
    norm = tmp_path / f"{basis}_norm.npz"
    torch.save(model.state_dict(), checkpoint)
    stats.save(str(norm))
    checkpoint.with_suffix(".pt.complete").write_text(json.dumps({
        "family": "directnet-full", "checkpoint": checkpoint.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "normalization": norm.name,
        "normalization_sha256": hashlib.sha256(norm.read_bytes()).hexdigest(),
        "output_columns": list(BASES[basis]),
    }))
    device = NMOS_DNF("M1", ["d", "g", "s", "b"], str(checkpoint), L=16e-9, NFIN=2.0,
                      temperature=300.15, tech_code=0)
    return device, model, stats


@pytest.mark.parametrize("basis", sorted(BASES))
def test_screen_matrix_equals_runtime_stamp(tmp_path: Path, basis: str) -> None:
    """A rejection screen is only meaningful if it scores what the solver stamps."""
    device, model, stats = _bundle(tmp_path, basis)
    voltages = {"d": .53, "g": .31, "s": .12, "b": -.05}
    currents, jacobian = device.get_terminal_stamp(voltages)
    raw = device._raw_inputs(voltages)
    x = torch.tensor((raw - stats.input_mean) / stats.input_std, dtype=torch.float32)[None]
    x.requires_grad_(True)
    prediction = model(x, tech_codes=torch.zeros(1, dtype=torch.long))
    matrix = CurrentJacobianLoss(stats, np.ones((4, 4))).matrix(prediction, x, create_graph=False)
    np.testing.assert_allclose(jacobian, matrix.detach().numpy()[0], rtol=1e-6, atol=1e-18)
    learned = stats.asinh_scale[0] * np.sinh(float(prediction[0, 0].detach()) * stats.output_std[0] + stats.output_mean[0])
    learned_row = 2 if basis == "source" else 0
    assert currents[learned_row] == pytest.approx(learned, rel=1e-12)
    assert abs(currents.sum()) <= 1e-12 * np.abs(currents).max()
    np.testing.assert_allclose(jacobian.sum(axis=0), 0, atol=1e-12 * np.abs(jacobian).max())
    np.testing.assert_allclose(jacobian.sum(axis=1), 0, atol=1e-12 * np.abs(jacobian).max())


def test_runtime_rejects_mismatched_marker_and_normalization_columns(tmp_path: Path) -> None:
    device, _, _ = _bundle(tmp_path, "source")
    marker_path = tmp_path / "source_best.pt.complete"
    marker = json.loads(marker_path.read_text())
    marker["output_columns"] = list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="must match the completion marker"):
        NMOS_DNF("M2", ["d", "g", "s", "b"], str(tmp_path / "source_best.pt"),
                 L=16e-9, NFIN=2.0, tech_code=0)


def test_screen_requires_a_drain_control_and_source_candidate() -> None:
    from scripts.screen_current_basis_candidate import MATCHED_TRAINING_FIELDS, validate_matched_markers

    training = {field: None for field in MATCHED_TRAINING_FIELDS}
    training.update(training_dirty=False, training_commit="a" * 40, amp=False, init_from=None,
                    split_mode="combo", optimizer_steps=10, tech_scope="tsmc5", id_asinh_scale=None)
    common = dict(family="directnet-full", dataset_sha256="d", dataset_source_commit="c",
                  dataset_completion_marker_sha256="m", checkpoint="x_nmos_best.pt")
    control = dict(common, output_columns=list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
                   training=dict(training, normalization_rule="asinh-geomean-v1"))
    candidate = dict(common, output_columns=list(SOURCE_BASIS_OUTPUT_COLUMN_ORDER),
                     training=dict(training, normalization_rule="asinh-geomean-v1",
                                   current_basis="source"))
    validate_matched_markers(control, candidate, "d", "tsmc5", "nmos")
    with pytest.raises(ValueError, match="current_basis=source"):
        validate_matched_markers(control, dict(candidate, training=training), "d", "tsmc5", "nmos")
    with pytest.raises(ValueError, match="matched training metadata differs: optimizer_steps"):
        validate_matched_markers(control, dict(candidate, training=dict(
            candidate["training"], optimizer_steps=11)), "d", "tsmc5", "nmos")
