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
    FULL_TERMINAL_OUTPUT_COLUMN_ORDER, KCL_CLOSURE_OUTPUT_COLUMN_ORDER,
    SOURCE_BASIS_OUTPUT_COLUMN_ORDER,
)
from neural_network.data.dataset import load_and_split_bsimar  # noqa: E402
from neural_network.data.normalize import NormStats  # noqa: E402
from neural_network.losses.current_jacobian import CurrentJacobianLoss  # noqa: E402
from neural_network.models.direct_net import DirectNet, DirectNetSplit  # noqa: E402
from neural_network.models.kcl_closure import kcl_project  # noqa: E402
from neural_network.training import trainer  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF, _FullTerminalNNBase  # noqa: E402

BASES = {"drain": FULL_TERMINAL_OUTPUT_COLUMN_ORDER, "source": SOURCE_BASIS_OUTPUT_COLUMN_ORDER,
         "kcl": KCL_CLOSURE_OUTPUT_COLUMN_ORDER, "kcl_split": KCL_CLOSURE_OUTPUT_COLUMN_ORDER}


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


def _bundle(tmp_path: Path, basis: str, multiplier: float = 1.0) -> tuple[NMOS_DNF, DirectNet, NormStats]:
    torch.manual_seed(5)
    width = len(BASES[basis])
    if basis == "kcl_split":
        model = DirectNetSplit(input_dim=7, hidden_dim=8, n_layers=2, num_tech_codes=2,
                               tech_embed_dim=2, tech_embed_dropout=0.0, unknown_code_id=1,
                               source_hidden_dim=4)
    else:
        model = DirectNet(input_dim=7, hidden_dim=8, n_layers=2, output_dim=width,
                          num_tech_codes=2, tech_embed_dim=2, tech_embed_dropout=0.0,
                          unknown_code_id=1)
    model.eval()
    stats = NormStats(
        mode="asinh", input_mean=np.zeros(7), input_std=np.array([.4, .4, 1., .3, 1., 1e-8, 50.]),
        input_min=np.array([-1., -1., -1., -1., 0., 0., 200.]),
        input_max=np.array([1., 1., 1., 1., 8., 1e-6, 500.]),
        output_mean=np.array([.1, -.2, .05, -.1, 0., 0., 0.])[-width:] if width == 7
        else np.array([.1, -.2, .05, 0., 0., 0.]),
        output_std=np.array([2., 1.5, 1., 1.8, 1., 1., 1.])[:width] if width == 7
        else np.array([2., 1.5, 1., 1., 1., 1.]),
        asinh_scale=np.array([1e-6, 1e-9, 1e-10, 3e-6, 1e-16, 1e-16, 1e-16]) if width == 7
        else np.array([1e-6, 1e-9, 1e-10, 1e-16, 1e-16, 1e-16]),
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
                      temperature=300.15, tech_code=0, multiplier=multiplier)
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
    raw_currents = stats.asinh_scale[:4] * np.sinh(
        prediction[0, :4].detach().double().numpy() * stats.output_std[:4] + stats.output_mean[:4])
    if basis in ("kcl", "kcl_split"):
        order = [0, 1, 3, 2]
        expected, _ = kcl_project(torch.from_numpy(raw_currents[order])[None], None,
                                  torch.from_numpy(stats.output_std[order]),
                                  torch.from_numpy(stats.asinh_scale[order]))
        np.testing.assert_allclose(currents, expected[0].numpy(), rtol=1e-12, atol=1e-24)
    else:
        learned_row = 2 if basis == "source" else 0
        assert currents[learned_row] == pytest.approx(raw_currents[0], rel=1e-12)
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


def test_kcl_projection_protects_small_terminals_and_has_exact_jacobian() -> None:
    """The hot-leakage case: mA drain/gate heads must not overwrite a nA source.

    Fixed-terminal closure moves the summed head error onto one terminal; the
    weighted projection must leave a small terminal near its own prediction,
    close KCL exactly, and differentiate consistently with its values.
    """
    std = torch.tensor([1.5, 1.2, 1.0, 1.1], dtype=torch.float64)
    scale = torch.tensor([5e-6, 1e-9, 5e-6, 1e-10], dtype=torch.float64)
    # Heads in terminal order (D, G, S, B); D and G disagree by 2 µA (1e-3 relative).
    values = torch.tensor([[-2.0723e-3, 2.0743e-3, 6.3535e-10, 1.5e-11]], dtype=torch.float64)
    projected, _ = kcl_project(values, None, std, scale)
    assert abs(float(projected.sum())) <= 1e-18
    # The source's share w_s/W is ~1.6e-6 here: its 2 µA residual share is
    # ~3 pA (0.5%), against the full 2 µA (>3000x) under fixed source closure.
    assert abs(float(projected[0, 2] - values[0, 2])) < 1e-2 * abs(float(values[0, 2]))
    assert abs(float(projected[0, 3] - values[0, 3])) < 1e-6 * abs(float(values[0, 3]))
    # Fixed source closure would put the full 2 µA disagreement on the 0.6 nA source.
    assert abs(float(-(values[0, 0] + values[0, 1] + values[0, 3]))) > 1e-6

    torch.manual_seed(1)
    mix = torch.randn(4, 3, dtype=torch.float64) * 1e-3
    def heads(v: torch.Tensor) -> torch.Tensor:
        source_relative = v[[0, 1, 3]] - v[2]
        return (values[0] + mix @ source_relative)[None]
    v0 = torch.tensor([.4, .3, .05, -.02], dtype=torch.float64, requires_grad=True)
    raw = heads(v0)
    rows = torch.autograd.functional.jacobian(lambda v: heads(v)[0], v0)[None]
    _, analytic = kcl_project(raw.detach(), rows, std, scale)
    numeric = torch.autograd.functional.jacobian(
        lambda v: kcl_project(heads(v), None, std, scale)[0][0], v0)
    torch.testing.assert_close(analytic[0], numeric, rtol=1e-9, atol=1e-15)
    torch.testing.assert_close(analytic[0].sum(dim=0), torch.zeros(4, dtype=torch.float64), rtol=0, atol=1e-15)
    torch.testing.assert_close(analytic[0].sum(dim=1), torch.zeros(4, dtype=torch.float64), rtol=0, atol=1e-15)


def test_kcl_dataset_learns_all_four_terminal_currents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path, arrays = _dataset(tmp_path, monkeypatch)
    train, _, _, normalizer = load_and_split_bsimar(str(path), "nmos", current_basis="kcl")
    truth = arrays["outputs"][:20]
    assert normalizer.stats.output_columns == list(KCL_CLOSURE_OUTPUT_COLUMN_ORDER)
    np.testing.assert_array_equal(train.raw_outputs[:, :3], truth[:, :3])
    np.testing.assert_array_equal(train.raw_outputs[:, 3], -(truth[:, 0] + truth[:, 1] + truth[:, 2]))
    np.testing.assert_array_equal(train.raw_outputs[:, 4:], truth[:, 3:])


@pytest.mark.parametrize("basis", sorted(BASES))
def test_screen_predict_matches_runtime_values_and_stamp(tmp_path: Path, basis: str) -> None:
    """The rejection screen's own prediction path must equal what the solver stamps."""
    from scripts.screen_current_jacobian_candidate import predict

    multiplier = 2.0
    device, model, stats = _bundle(tmp_path, basis, multiplier)
    voltages = {"d": .53, "g": .31, "s": .12, "b": -.05}
    currents, jacobian = device.get_terminal_stamp(voltages)
    inputs = np.array([[voltages["d"], voltages["g"], voltages["s"], voltages["b"]]])
    geometry = np.concatenate([[2.0, 16e-9, 300.15], np.zeros(12)])[None]
    values, matrices = predict(model, stats, inputs, geometry, np.zeros(1, dtype=np.int64),
                               np.ones((4, 4)), True, 1)
    assert values.shape == (1, 6)
    np.testing.assert_allclose(multiplier * values[0, :3], currents[[0, 1, 3]], rtol=1e-6, atol=1e-18)
    np.testing.assert_allclose(multiplier * matrices[0], jacobian, rtol=1e-6, atol=1e-18)


def test_runtime_rejects_kcl_marker_on_a_six_output_head(tmp_path: Path) -> None:
    _bundle(tmp_path, "drain")
    marker_path = tmp_path / "drain_best.pt.complete"
    marker = json.loads(marker_path.read_text())
    norm = NormStats.load(str(tmp_path / "drain_norm.npz"))
    norm.output_columns = list(KCL_CLOSURE_OUTPUT_COLUMN_ORDER)
    norm.save(str(tmp_path / "drain_norm.npz"))
    marker.update(output_columns=list(KCL_CLOSURE_OUTPUT_COLUMN_ORDER),
                  normalization_sha256=hashlib.sha256((tmp_path / "drain_norm.npz").read_bytes()).hexdigest())
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="must have 7 outputs"):
        NMOS_DNF("M3", ["d", "g", "s", "b"], str(tmp_path / "drain_best.pt"),
                 L=16e-9, NFIN=2.0, tech_code=0)


def test_kcl_projection_shares_a_source_slope_error_with_the_drain() -> None:
    """Documented risk: in on-state the drain inherits about half a source-head slope error.

    With drain and source carrying equal weight, a source-head gds error d
    moves the projected drain gds by d * w_d / W (here ~1/2), not by zero as
    in the drain basis nor by all of it as in the source basis.
    """
    std = torch.ones(4, dtype=torch.float64)
    scale = torch.tensor([1e-6, 1e-12, 1e-6, 1e-12], dtype=torch.float64)
    values = torch.tensor([[1e-4, 0.0, -1e-4, 0.0]], dtype=torch.float64)  # exact KCL, on-state
    rows = torch.zeros(1, 4, 4, dtype=torch.float64)
    rows[0, 0, 0], rows[0, 2, 0] = 1e-5, -1e-5      # true gds = 10 µS on D, mirrored on S
    error = torch.zeros_like(rows)
    error[0, 2, 0] = 2e-6                            # source head slope error only
    _, clean = kcl_project(values, rows, std, scale)
    _, shifted = kcl_project(values, rows + error, std, scale)
    drain_shift = float(shifted[0, 0, 0] - clean[0, 0, 0])
    assert drain_shift == pytest.approx(-0.5 * 2e-6, rel=1e-9)


def test_masked_target_removes_only_that_heads_loss() -> None:
    """The K-slope diagnostic compares source loss active vs masked on identical
    batches; that is clean only if masking leaves every other head's gradient
    bit-identical and makes validation blind to the masked head."""
    from neural_network.losses.bni_mae import MAELoss
    from neural_network.training.trainer import _epoch_eval

    torch.manual_seed(3)
    prediction = torch.randn(32, 7, requires_grad=True)
    target = torch.randn(32, 7)
    weights = torch.ones(32, 7)
    keep = torch.ones(1, 7)
    keep[0, 3] = 0.0  # i_s in KCL_CLOSURE_OUTPUT_COLUMN_ORDER
    assert KCL_CLOSURE_OUTPUT_COLUMN_ORDER[3] == "i_s"
    loss = MAELoss()
    full = torch.autograd.grad(loss(prediction, target, weights=weights), prediction)[0]
    masked = torch.autograd.grad(loss(prediction, target, weights=weights * keep), prediction)[0]
    assert torch.equal(masked[:, [0, 1, 2, 4, 5, 6]], full[:, [0, 1, 2, 4, 5, 6]])
    assert torch.count_nonzero(masked[:, 3]) == 0

    class Fixed(torch.nn.Module):
        def __init__(self, out: torch.Tensor) -> None:
            super().__init__()
            self.out = out
        def forward(self, x: torch.Tensor, tech_codes: torch.Tensor) -> torch.Tensor:
            return self.out[:len(x)]

    x, tc = torch.zeros(32, 7), torch.zeros(32, dtype=torch.long)
    loader = [(x, target, tc)]
    corrupted = prediction.detach().clone()
    corrupted[:, 3] += 100.0
    base = _epoch_eval(Fixed(prediction.detach()), loader, loss, torch.device("cpu"), False, target_mask=keep)
    worse = _epoch_eval(Fixed(corrupted), loader, loss, torch.device("cpu"), False, target_mask=keep)
    assert base == worse


def test_split_main_network_starts_and_trains_like_the_default_directnet() -> None:
    """K2 isolates the source head: its main network must be initialized exactly
    like the default six-output DirectNet, leave later random draws unchanged,
    and receive no gradient from the source loss (embedding included)."""
    kwargs = dict(input_dim=7, hidden_dim=16, n_layers=3, num_tech_codes=5,
                  tech_embed_dim=4, tech_embed_dropout=0.1, unknown_code_id=4)
    torch.manual_seed(42)
    plain = DirectNet(output_dim=6, **kwargs)
    after_plain = torch.rand(3)
    torch.manual_seed(42)
    split = DirectNetSplit(source_hidden_dim=8, **kwargs)
    after_split = torch.rand(3)
    for name, tensor in plain.state_dict().items():
        assert torch.equal(tensor, split.main.state_dict()[name]), name
    assert torch.equal(after_plain, after_split)

    x = torch.randn(16, 7)
    codes = torch.randint(0, 4, (16,))
    split.train()
    out = split(x, tech_codes=codes)
    assert out.shape == (16, 7)
    out[:, 3].sum().backward()  # source current only
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in split.main.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in split.source.parameters())
