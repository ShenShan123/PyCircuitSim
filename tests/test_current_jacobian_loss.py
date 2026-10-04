"""J must supervise the physical derivative used by a circuit solve."""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_compact_models"))

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER
from neural_network.data.normalize import NormStats
from neural_network.losses.current_jacobian import CurrentJacobianLoss, SparseJacobianObjective
from neural_network.training.trainer import MAELoss, _epoch_train
from neural_network.training import trainer
from neural_network.config import DirectNetConfig
from neural_network.data.current_jacobian import CurrentJacobianData
from neural_network.data.dataset import MOSFETDataset
from neural_network.data.normalize import normalizer_from_stats


def stats() -> NormStats:
    return NormStats(
        mode="asinh", input_mean=np.zeros(7), input_std=np.array([2., 3., 1., 4., 1., 1., 1.]),
        input_min=np.full(7, -10.), input_max=np.full(7, 10.),
        output_mean=np.arange(6) / 10, output_std=np.arange(1., 7.),
        asinh_scale=np.arange(1., 7.) * 1e-4,
        output_columns=list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
    )


def test_predicted_inverse_transform_and_source_frame_match_analytic_derivative() -> None:
    norm = stats()
    x = torch.tensor([[.2, .1, 0., -.3, 0., 0., 0.]], dtype=torch.float64, requires_grad=True)
    weights = torch.arange(42, dtype=torch.float64).reshape(6, 7) / 100
    prediction = x @ weights.T
    criterion = CurrentJacobianLoss(norm, np.ones((4, 4)))
    actual = criterion.matrix(prediction, x)
    factors = np.cosh(prediction.detach().numpy()[0, :3] * norm.output_std[:3]
                      + norm.output_mean[:3]) * norm.output_std[:3] * norm.asinh_scale[:3]
    independent = factors[:, None] * weights.numpy()[:3, [0, 1, 3]] / norm.input_std[[0, 1, 3]]
    expected = np.zeros((4, 4))
    expected[np.ix_([0, 1, 3], [0, 1, 3])] = independent
    expected[:, 2] = -expected.sum(axis=1)
    expected[2] = -expected.sum(axis=0)
    np.testing.assert_allclose(actual.detach()[0], expected, atol=1e-15)
    torch.testing.assert_close(actual.sum(dim=1), torch.zeros_like(actual[:, 0]), atol=1e-15, rtol=0)
    torch.testing.assert_close(actual.sum(dim=2), torch.zeros_like(actual[:, :, 0]), atol=1e-15, rtol=0)


def test_float32_network_uses_the_runtime_float64_inverse_chain() -> None:
    """A physical factor must not be rounded inside float32 network backprop."""
    from pycircuitsim.models.mosfet_directnet_full import _FullTerminalNNBase

    norm = stats()
    runtime = _FullTerminalNNBase.__new__(_FullTerminalNNBase)
    runtime._norm_stats = norm
    runtime._input_std = norm.input_std
    runtime._stats_idx = {name: index for index, name in enumerate(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)}
    x = torch.tensor([[.2, .1, 0., -.3, 0., 0., 0.]], requires_grad=True)
    weights = torch.arange(1, 43, dtype=torch.float32).reshape(6, 7) / 100
    prediction = x @ weights.T
    expected = []
    for row, name in enumerate(FULL_TERMINAL_OUTPUT_COLUMN_ORDER[:3]):
        physical = runtime._denorm_value(name, float(prediction[0, row].detach()))
        expected.append([runtime._denorm_derivative(name, column, float(weights[row, column]), physical)
                         for column in (0, 1, 3)])
    actual = CurrentJacobianLoss(norm, np.ones((4, 4))).matrix(prediction, x).detach().numpy()[0]
    np.testing.assert_allclose(actual, runtime._closed_jacobian(np.asarray(expected)), rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("inner", [-500., 400., 500.])
def test_large_finite_current_keeps_jacobian_and_capped_backward_finite(inner: float) -> None:
    """Captured J failures squared finite currents beyond float64's range."""
    norm = stats()
    norm.input_std[:] = 1.
    norm.output_std[:] = 1.
    norm.output_mean[:] = 0.
    norm.asinh_scale[:] = 1e-6
    model = torch.nn.Linear(7, 6)
    with torch.no_grad():
        model.weight.zero_()
        model.weight[:, 0] = .25
        model.bias.fill_(inner)
    x = torch.zeros((1, 7), requires_grad=True)
    prediction = model(x)
    criterion = CurrentJacobianLoss(norm, np.ones((4, 4)))
    matrix = criterion.matrix(prediction, x)
    expected = .25e-6 * np.cosh(inner)
    assert np.isfinite(expected) and expected > np.sqrt(np.finfo(np.float64).max)
    assert torch.isfinite(matrix).all()
    assert float(matrix[0, 0, 0].detach()) == pytest.approx(expected, rel=1e-12)
    loss = criterion(prediction, x, torch.zeros_like(matrix))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_unrepresentable_physical_current_still_rejects() -> None:
    """Stable factor arithmetic must not mask a genuinely nonfinite current."""
    norm = stats()
    norm.output_mean[:] = 0.
    norm.output_std[:] = 1.
    norm.asinh_scale[:] = 1.
    x = torch.zeros((1, 7), requires_grad=True)
    prediction = x[:, :6] + 1000.
    with pytest.raises(FloatingPointError, match="non-finite physical current-Jacobian"):
        CurrentJacobianLoss(norm, np.ones((4, 4)))(
            prediction, x, torch.zeros((1, 4, 4), dtype=torch.float64))


class SlopeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.slope = torch.nn.Parameter(torch.tensor(-1.))

    def forward(self, x: torch.Tensor, *, tech_codes: torch.Tensor) -> torch.Tensor:
        del tech_codes
        return (self.slope * x[:, :1]).expand(-1, 6)


def test_derivative_training_corrects_wrong_slope_even_when_value_at_origin_is_exact() -> None:
    norm = stats()
    norm.output_mean[:] = 0
    norm.output_std[:] = 1
    norm.asinh_scale[:] = 1
    norm.input_std[:] = 1
    x = torch.zeros((4, 7))
    codes = torch.zeros(4, dtype=torch.long)
    y = torch.zeros((4, 6))
    target = torch.zeros((4, 4, 4), dtype=torch.float64)
    target[:, [0, 1, 3], 0] = 1
    target[:, [0, 1, 3], 2] = -1
    target[:, 2, 0], target[:, 2, 2] = -3, 3
    model = SlopeModel()
    criterion = CurrentJacobianLoss(norm, np.ones((4, 4)))
    objective = SparseJacobianObjective(x, codes, target, criterion, 1., 4)
    loader = [(x, y, codes, torch.ones_like(y))]
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    _, auxiliary = _epoch_train(model, loader, MAELoss(), optimizer, torch.device("cpu"),
                                False, jacobian_objective=objective)
    assert auxiliary > 0
    assert model.slope.item() > -1
    assert model.training


def test_sparse_objective_preserves_random_stream_and_training_mode() -> None:
    model = SlopeModel()
    x = torch.ones((4, 7))
    objective = SparseJacobianObjective(
        x, torch.zeros(4, dtype=torch.long), torch.zeros((4, 4, 4)),
        CurrentJacobianLoss(stats(), np.ones((4, 4))), .01, 3,
    )
    before = torch.random.get_rng_state().clone()
    objective(model).backward()
    assert torch.equal(before, torch.random.get_rng_state())
    assert model.training


@pytest.mark.parametrize("cap", [0, -1, float("nan"), float("inf")])
def test_invalid_loss_caps_fail_before_training(cap: float) -> None:
    with pytest.raises(ValueError, match="cap"):
        CurrentJacobianLoss(stats(), np.ones((4, 4)), cap)


def test_fixed_update_budget_counts_actual_steps() -> None:
    x, y = torch.ones((2, 7)), torch.ones((2, 6))
    batch = (x, y, torch.zeros(2, dtype=torch.long), torch.ones_like(y))
    first, second = SlopeModel(), SlopeModel()
    for model, loader, limit in ((first, [batch], None), (second, [batch] * 3, 1)):
        _epoch_train(model, loader, MAELoss(), torch.optim.SGD(model.parameters(), lr=.1),
                     torch.device("cpu"), False, max_batches=limit)
    assert torch.equal(first.slope, second.slope)


@pytest.mark.parametrize("options", [{"jacobian_batch_size": 0}, {"jacobian_loss_cap": float("nan")}])
def test_zero_coefficient_control_still_validates_registered_settings(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Jacobian controls"):
        trainer.train_directnet("unused.npz", current_jacobian="unused-labels.npz", **options)


def test_finite_jacobian_loss_cannot_corrupt_weights_with_nonfinite_gradients() -> None:
    """A capped forward objective need not have representable float32 gradients."""
    class ConstantSurface(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(7, 6)
            torch.nn.init.zeros_(self.linear.weight)
            torch.nn.init.constant_(self.linear.bias, 97.)

        def forward(self, x: torch.Tensor, *, tech_codes: torch.Tensor) -> torch.Tensor:
            del tech_codes
            return self.linear(x)

    norm = stats()
    norm.input_std[:] = 1.
    norm.output_mean[:] = 0.
    norm.output_std[:] = 1.
    norm.asinh_scale[:] = 1e-6
    model = ConstantSurface()
    x, codes = torch.zeros((1, 7)), torch.zeros(1, dtype=torch.long)
    target = torch.tensor([[[1., 0., -1., 0.], [0., 1., -1., 0.],
                            [-1., -1., 3., -1.], [0., 0., -1., 1.]]], dtype=torch.float64) * 1e-12
    objective = SparseJacobianObjective(x, codes, target,
        CurrentJacobianLoss(norm, np.full((4, 4), 1e-12)), .01, 1)
    assert torch.isfinite(objective(model))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    loader = [(x, torch.full((1, 6), 97.), codes, torch.ones((1, 6)))]
    with pytest.raises(FloatingPointError, match="gradient before optimizer"):
        _epoch_train(model, loader, MAELoss(), torch.optim.AdamW(model.parameters()),
                     torch.device("cpu"), False, jacobian_objective=objective)
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_j_trainer_records_sparse_lineage_and_preserves_update_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    norm = stats()
    rng = np.random.default_rng(12)
    normalizer = normalizer_from_stats(norm)
    datasets = []
    for offset in (0, 10, 20):
        x = rng.normal(scale=.1, size=(4, 7))
        y = rng.normal(scale=.1, size=(4, 6))
        datasets.append(MOSFETDataset(x, y, np.zeros(4, dtype=int),
            raw_outputs=normalizer.denormalize_outputs(y), row_ids=np.arange(offset, offset + 4)))
    labels = CurrentJacobianData(np.array([1, 3]), np.zeros(2, dtype=int),
        np.zeros((2, 4, 4)), np.full((4, 4), 1e-4), {})
    sidecar = tmp_path / "labels.npz"
    sidecar.write_bytes(b"unit-test sidecar")
    sidecar.with_suffix(".npz.complete").write_text("{}")
    monkeypatch.setattr(trainer, "_full_terminal_dataset_provenance", lambda _: {"dataset_sha256": "a"*64})
    monkeypatch.setattr(trainer, "load_and_split_bsimar", lambda *args, **kwargs: (*datasets, normalizer))
    monkeypatch.setattr("neural_network.data.current_jacobian.load_current_jacobian", lambda *args: labels)
    monkeypatch.setattr(trainer, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setenv("BSIMAR_LOADER", "device")
    markers = []
    weights = []
    for name, coefficient, supplied in (("base", 0., False), ("control", 0., True), ("j", .01, True)):
        torch.manual_seed(12)
        model, _ = trainer.train_directnet(
            "fixture.npz", config=DirectNetConfig(trunk_hidden=8, trunk_layers=1,
                                                  batch_size=2, max_epochs=2, patience=3),
            save_prefix=name, num_tech_codes=2, p_unknown=0.,
            current_jacobian=str(sidecar) if supplied else None,
            lam_current_jacobian=coefficient, jacobian_batch_size=2,
        )
        markers.append(json.loads((tmp_path / f"{name}_best.pt.complete").read_text())["training"])
        weights.append({key: value.clone() for key, value in model.state_dict().items()})
    assert all(marker["optimizer_steps"] == 4 for marker in markers)
    assert len({marker["split_order_sha256"] for marker in markers}) == 1
    assert markers[2]["current_jacobian"]["training_rows"] == 2
    assert markers[2]["current_jacobian"]["coefficient"] == .01
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])
    assert any(not torch.equal(weights[1][key], weights[2][key]) for key in weights[1])
