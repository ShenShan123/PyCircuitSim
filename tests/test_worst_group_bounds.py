"""W_bounded: W evaluated only inside the training-label range (BSIM-AR stability fix).

The registered W objective maps an asinh output to physical units with
``s * sinh(inner)``, so its gradient grows as ``cosh(inner)`` once a
prediction leaves the data range; on BSIM-AR TSMC5 PMOS that overflowed the
backward pass. These tests pin why the bound is safe to add: it changes
nothing in range, removes the out-of-range growth, and reads training labels
only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.data.contracts import (
    BSIMAR_FULL_TERMINAL_COLUMN_ORDER,
    FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
)
from neural_network.data.normalize import NormStats
from neural_network.data.worst_group import fit_worst_group_spec, prepare_worst_group
from neural_network.losses.worst_group import WorstGroupLoss

RAW = np.array([[1e-6, 2e-9, -3e-12, 1e-16, -2e-16, 5e-17],
                [3e-3, -1e-6, 4e-12, -3e-16, 4e-16, -1e-17],
                [-2e-4, 5e-7, 1e-12, 2e-16, 1e-16, 2e-17]])


def _stats(reordered: bool) -> NormStats:
    columns = list(BSIMAR_FULL_TERMINAL_COLUMN_ORDER if reordered else FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
    scale = np.array([5e-6, 3e-10, 8e-14, 2.5e-17, 5e-17, 1e-15])
    order = [FULL_TERMINAL_OUTPUT_COLUMN_ORDER.index(name) for name in columns]
    return NormStats("asinh", np.zeros(7), np.ones(7), -np.ones(7), np.ones(7),
                     np.full(6, 0.1), np.full(6, 1.5), asinh_scale=scale[order], output_columns=columns)


def _losses(reordered: bool) -> tuple[WorstGroupLoss, WorstGroupLoss, torch.Tensor]:
    n = len(RAW)
    spec, ids = fit_worst_group_spec(RAW, np.full(n, 300.15), np.full(n, "on"),
                                     np.full(n, "tsmc5:pch_lvt_mac.1"), floors=np.full(6, 1e-20), min_count=1)
    plain = WorstGroupLoss(_stats(reordered), spec)
    spec.metadata["label_bounds"] = [RAW.min(axis=0).tolist(), RAW.max(axis=0).tolist()]
    return plain, WorstGroupLoss(_stats(reordered), spec), torch.as_tensor(ids)


def _in_range_prediction(loss: WorstGroupLoss) -> torch.Tensor:
    low, high = loss.inner_bounds.numpy()
    inner = low + (high - low) * np.linspace(0.2, 0.8, len(RAW))[:, None]
    return torch.tensor((inner - loss.output_mean.numpy()) / loss.output_std.numpy(), requires_grad=True)


@pytest.mark.parametrize("reordered", [False, True])
def test_bound_leaves_the_registered_objective_unchanged_in_range(reordered: bool) -> None:
    plain, bounded, ids = _losses(reordered)
    assert not plain.bounded and bounded.bounded
    raw = torch.as_tensor(RAW)
    first, second = _in_range_prediction(bounded), _in_range_prediction(bounded)
    plain(first, raw, ids).backward()
    bounded(second, raw, ids).backward()
    assert torch.equal(first.grad, second.grad)
    assert plain(first, raw, ids).item() == bounded(second, raw, ids).item()


@pytest.mark.parametrize("reordered", [False, True])
def test_out_of_range_output_gets_no_exploding_w_gradient(reordered: bool) -> None:
    plain, bounded, ids = _losses(reordered)
    raw = torch.as_tensor(RAW)
    column = 4  # i_g in BSIM-AR order, as in the captured failure
    prediction = _in_range_prediction(bounded).detach()
    # The captured failure: inner ~111 on one output, far above its labels.
    prediction[0, column] = (111.0 - bounded.output_mean[column]) / bounded.output_std[column]
    unbounded = prediction.clone().requires_grad_(True)
    plain(unbounded, raw, ids).backward()
    assert unbounded.grad[0, column].abs() > 1e30
    safe = prediction.clone().requires_grad_(True)
    bounded(safe, raw, ids).backward()
    assert torch.isfinite(safe.grad).all() and safe.grad[0, column] == 0
    # Beyond float64 sinh the registered loss stops; the bounded loss does not.
    prediction[0, column] = 800.0
    with pytest.raises(ValueError, match="overflow"):
        plain(prediction, raw, ids)
    assert torch.isfinite(bounded(prediction, raw, ids))


def test_bounds_come_from_training_rows_only_and_default_records_none(monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: Path) -> None:
    from neural_network.data import worst_group
    from neural_network.eval import loo_labels
    path = tmp_path / "fixture.npz"
    geometry = np.zeros((3, 15))
    geometry[:, :3] = [10., 16e-9, 300.15]
    outputs = np.array([[1.] * 6, [3.] * 6, [1e9] * 6])
    np.savez(path, row_ids=np.array([50, 10, 90]), split_partition=np.array([0, 0, 1]),
             outputs=outputs, geometry=geometry,
             inputs=np.array([[1e-3, .2, 0, 0], [-1e-3, .2, 0, 0], [.1, .2, 0, 0]]),
             meta_output_columns=np.array(FULL_TERMINAL_OUTPUT_COLUMN_ORDER))
    monkeypatch.setattr(loo_labels, "get_or_build_tech_variant_labels",
                        lambda *args, **kwargs: np.zeros(3, dtype=np.int64))
    monkeypatch.setattr(worst_group, "resolve_pdk_bins",
                        lambda geometry, codes, device: (np.full(len(geometry), "pdk.1"), {}))
    default, _ = prepare_worst_group(path, np.array([10, 50]), "nmos", floors=np.ones(6), min_count=1)
    assert "label_bounds" not in default.to_dict()["metadata"]
    spec, _ = prepare_worst_group(path, np.array([10, 50]), "nmos", floors=np.ones(6), min_count=1,
                                  label_bounds=True)
    assert spec.to_dict()["metadata"]["label_bounds"] == [[1.] * 6, [3.] * 6]


def test_malformed_bounds_fail_loudly() -> None:
    n = len(RAW)
    spec, _ = fit_worst_group_spec(RAW, np.full(n, 300.15), np.full(n, "on"),
                                   np.full(n, "tsmc5:pch_lvt_mac.1"), floors=np.full(6, 1e-20), min_count=1)
    spec.metadata["label_bounds"] = [RAW.max(axis=0).tolist(), RAW.min(axis=0).tolist()]
    with pytest.raises(ValueError, match="label bounds"):
        WorstGroupLoss(_stats(False), spec)


@pytest.mark.parametrize("reordered", [False, True])
def test_bounds_follow_each_model_column_by_name(reordered: bool) -> None:
    _, bounded, _ = _losses(reordered)
    stats = _stats(reordered)
    for j, name in enumerate(stats.output_columns):
        k = FULL_TERMINAL_OUTPUT_COLUMN_ORDER.index(name)
        expected = np.arcsinh(np.array([RAW[:, k].min(), RAW[:, k].max()]) / stats.asinh_scale[j])
        assert np.array_equal(bounded.inner_bounds[:, j].numpy(), expected), name


def test_zscore_bounds_are_the_physical_label_range() -> None:
    n = len(RAW)
    spec, ids = fit_worst_group_spec(RAW, np.full(n, 300.15), np.full(n, "on"),
                                     np.full(n, "tsmc5:pch_lvt_mac.1"), floors=np.full(6, 1e-20), min_count=1)
    spec.metadata["label_bounds"] = [RAW.min(axis=0).tolist(), RAW.max(axis=0).tolist()]
    stats = NormStats("zscore", np.zeros(7), np.ones(7), -np.ones(7), np.ones(7), np.zeros(6), np.ones(6),
                      output_columns=list(BSIMAR_FULL_TERMINAL_COLUMN_ORDER))
    loss = WorstGroupLoss(stats, spec)
    order = [FULL_TERMINAL_OUTPUT_COLUMN_ORDER.index(name) for name in BSIMAR_FULL_TERMINAL_COLUMN_ORDER]
    assert np.array_equal(loss.inner_bounds.numpy(), np.stack((RAW.min(axis=0), RAW.max(axis=0)))[:, order])
    above = torch.tensor(RAW.max(axis=0)[order] * 10, dtype=torch.float64).repeat(n, 1).requires_grad_(True)
    loss(above, torch.as_tensor(RAW), torch.as_tensor(ids)).backward()
    assert torch.count_nonzero(above.grad) == 0  # every column is above its labels
