"""Intent checks for opt-in physical group robustness; no accuracy claims."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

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
from neural_network.data.worst_group import (
    fit_worst_group_spec,
    prepare_worst_group,
    resolve_pdk_bins,
)
from neural_network.losses.worst_group import WorstGroupLoss


def _stats(mode: str = "zscore", reordered: bool = False) -> NormStats:
    columns = list(BSIMAR_FULL_TERMINAL_COLUMN_ORDER if reordered
                   else FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
    return NormStats(
        mode, np.zeros(7), np.ones(7), -np.ones(7), np.ones(7),
        np.arange(6) * 0.1, np.arange(1, 7),
        asinh_scale=np.arange(1, 7) * 1e-8 if mode == "asinh" else None,
        output_columns=columns,
    )


def _spec(raw: np.ndarray, *, temperatures: np.ndarray | None = None,
          min_count: int = 1) -> tuple:
    n = len(raw)
    return fit_worst_group_spec(
        raw, np.full(n, 300.15) if temperatures is None else temperatures,
        np.full(n, "on"), np.full(n, "tsmc5:nch_lvt_mac.1"),
        floors=np.ones(6), min_count=min_count,
    )


def test_train_scales_and_sparse_eligibility_are_frozen() -> None:
    raw = np.array([[1.] * 6, [3.] * 6, [1e9] * 6])
    spec, ids = _spec(raw, temperatures=np.array([300., 300., 400.]), min_count=2)
    assert np.allclose(spec.scales[:6], 2.8)
    assert np.all(ids[2] == -1)
    assert spec.to_dict()["metadata"]["excluded_sparse_rows"] == 1
    # A minibatch with just one member still uses the frozen two-row scale.
    norm = _stats()
    norm.output_mean = np.zeros(6)
    norm.output_std = np.ones(6)
    predicted = torch.full((1, 6), 3.8, dtype=torch.float64, requires_grad=True)
    value = WorstGroupLoss(norm, spec)(
        predicted, torch.ones((1, 6), dtype=torch.float64), torch.tensor(ids[:1]),
    )
    assert value.item() == pytest.approx(1.)
    value.backward()
    assert torch.all(predicted.grad > 0)


@pytest.mark.parametrize("mode", ["zscore", "asinh"])
@pytest.mark.parametrize("reordered", [False, True])
def test_physical_loss_uses_normalization_and_canonical_raw_order(mode: str, reordered: bool) -> None:
    stats = _stats(mode, reordered)
    y = np.array([[0.2, -0.1, 0.3, 0.4, -0.2, 0.5]])
    inner = y * stats.output_std + stats.output_mean
    physical = stats.asinh_scale * np.sinh(inner) if mode == "asinh" else inner
    indices = [stats.output_columns.index(name) for name in FULL_TERMINAL_OUTPUT_COLUMN_ORDER]
    raw = physical[:, indices]
    spec, ids = _spec(raw)
    prediction = torch.tensor(y, dtype=torch.float64, requires_grad=True)
    criterion = WorstGroupLoss(stats, spec)
    assert criterion(prediction, torch.tensor(raw), torch.tensor(ids)).item() == pytest.approx(0., abs=1e-14)
    shifted = torch.tensor(y + 0.1, dtype=torch.float64, requires_grad=True)
    loss = criterion(shifted, torch.tensor(raw), torch.tensor(ids))
    loss.backward()
    assert torch.all(shifted.grad > 0)
    assert torch.isfinite(shifted.grad).all()


def test_difficult_group_amplification_is_capped_and_differentiable() -> None:
    raw = np.zeros((2, 6))
    spec, ids = _spec(raw, temperatures=np.array([300., 400.]))
    stats = _stats()
    stats.output_mean = np.zeros(6)
    stats.output_std = np.ones(6)
    pred = torch.ones((2, 6), dtype=torch.float64)
    pred[1, 0] = 100.
    pred.requires_grad_()
    loss = WorstGroupLoss(stats, spec, weight_cap=2.)(pred, torch.tensor(raw), torch.tensor(ids))
    assert loss.item() == pytest.approx((11. + 200.) / 12.)
    loss.backward()
    assert pred.grad[1, 0].item() == pytest.approx(2. / 12.)
    assert pred.grad[0, 0].item() == pytest.approx(1. / 12.)


def test_sparse_batch_has_zero_penalty_without_losing_autograd() -> None:
    raw = np.zeros((3, 6))
    spec, ids = _spec(raw, temperatures=np.array([300., 300., 400.]), min_count=2)
    pred = torch.ones((1, 6), requires_grad=True)
    loss = WorstGroupLoss(_stats(), spec)(pred, torch.tensor(raw[2:]), torch.tensor(ids[2:]))
    loss.backward()
    assert loss.item() == 0.
    assert torch.count_nonzero(pred.grad).item() == 0


def test_references_must_remain_original_float64() -> None:
    raw = np.zeros((2, 6))
    spec, ids = _spec(raw)
    with pytest.raises(ValueError, match="float64"):
        WorstGroupLoss(_stats(), spec)(torch.zeros(2, 6), torch.zeros(2, 6), torch.tensor(ids))


@pytest.mark.parametrize("floors", [np.zeros(6), np.full(6, np.nan), np.ones(5)])
def test_objective_floors_are_explicit_finite_positive_scales(floors: np.ndarray) -> None:
    with pytest.raises(ValueError, match="objective floors"):
        fit_worst_group_spec(np.ones((2, 6)), np.ones(2), np.array(["on", "on"]),
                             np.array(["pdk.1", "pdk.1"]), floors=floors)


def test_fin_counts_cannot_masquerade_as_pdk_bins() -> None:
    with pytest.raises(ValueError, match="not NFIN"):
        fit_worst_group_spec(np.ones((2, 6)), np.ones(2), np.array(["on", "on"]),
                             np.array(["6", "10"]), floors=np.ones(6))


def test_bin_identity_matches_real_boundary_selection_not_geometry(monkeypatch: pytest.MonkeyPatch,
                                                                  tmp_path: Path) -> None:
    from neural_network import config
    from pycmg import parser, tech
    card = tmp_path / "fixture.l"
    card.write_text("fixture PDK source")
    registry = SimpleNamespace(
        pdk_path=str(card),
        get_device=lambda name: SimpleNamespace(pdk_device="nch_lvt_mac"),
    )
    monkeypatch.setitem(config.TECH_CONFIGS, "fixture", SimpleNamespace(pycmg_tech=registry))
    monkeypatch.setitem(config.CODE_TO_TECH_VARIANT, 900, ("fixture", "lvt"))
    monkeypatch.setattr(tech, "_resolve_path", lambda path: Path(path))
    monkeypatch.setattr(parser, "_scan_all_variants", lambda path, device: [
        parser.VariantInfo(17, 10e-9, 20e-9, 6, 20),
        parser.VariantInfo(18, 20e-9, 40e-9, 6, 20),
    ])
    geometry = np.zeros((4, 15))
    geometry[:, 0] = [6, 10, 16, 10]
    geometry[:, 1] = [16e-9, 16e-9, 20e-9, 21e-9]
    bins, hashes = resolve_pdk_bins(geometry, np.full(4, 900), "nmos")
    assert list(bins) == ["fixture:nch_lvt_mac.17"] * 3 + ["fixture:nch_lvt_mac.18"]
    assert len(hashes[str(card)]) == 64
    geometry[0, 0] = 30
    with pytest.raises(ValueError, match="no PDK bin"):
        resolve_pdk_bins(geometry, np.full(4, 900), "nmos")


def test_preparation_preserves_ids_and_rejects_heldout_scales(monkeypatch: pytest.MonkeyPatch,
                                                           tmp_path: Path) -> None:
    from neural_network.data import worst_group
    from neural_network.eval import loo_labels
    path = tmp_path / "fixture.npz"
    geometry = np.zeros((3, 15))
    geometry[:, :3] = [10., 16e-9, 300.15]
    np.savez(path, row_ids=np.array([50, 10, 90]), split_partition=np.array([0, 0, 1]),
             outputs=np.array([[1.] * 6, [3.] * 6, [1e9] * 6]), geometry=geometry,
             inputs=np.array([[1e-3, .2, 0, 0], [-1e-3, .2, 0, 0], [.1, .2, 0, 0]]),
             meta_output_columns=np.array(FULL_TERMINAL_OUTPUT_COLUMN_ORDER))
    monkeypatch.setattr(loo_labels, "get_or_build_tech_variant_labels",
                        lambda *args, **kwargs: np.zeros(3, dtype=np.int64))
    monkeypatch.setattr(worst_group, "resolve_pdk_bins",
                        lambda geometry, codes, device: (np.full(len(geometry), "pdk.1"), {}))
    spec, groups = prepare_worst_group(path, np.array([10, 50]), "nmos", floors=np.ones(6), min_count=1)
    assert spec.keys[groups[0, 0]][2] == "origin_negative"
    assert spec.keys[groups[1, 0]][2] == "origin_positive"
    assert spec.scales[groups[0, 0]] == 3.
    assert spec.scales[groups[1, 0]] == 1.
    with pytest.raises(ValueError, match="held-out"):
        prepare_worst_group(path, np.array([90]), "nmos", floors=np.ones(6), min_count=1)
    with pytest.raises(ValueError, match="absent"):
        prepare_worst_group(path, np.array([999]), "nmos", floors=np.ones(6), min_count=1)


def test_directnet_w_training_keeps_update_budget_and_complete_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """An objective-only W run must preserve the matched control's data and updates."""
    import json
    from neural_network.config import DirectNetConfig
    from neural_network.data import worst_group
    from neural_network.data.dataset import MOSFETDataset
    from neural_network.data.normalize import normalizer_for
    from neural_network.training import trainer

    rng = np.random.default_rng(779)
    raw = rng.normal(size=(24, 6)) * np.array([1e-4] * 3 + [1e-15] * 3)
    inputs = rng.normal(size=(24, 4))
    geometry = np.zeros((24, 15))
    geometry[:, :3] = [10., 16e-9, 300.15]
    normalizer = normalizer_for("asinh").fit(inputs[:12], geometry[:12], raw[:12])
    splits = []
    for indices in (np.arange(12), np.arange(12, 18), np.arange(18, 24)):
        splits.append(MOSFETDataset(
            normalizer.normalize_inputs(inputs[indices], geometry[indices]),
            normalizer.normalize_outputs(raw[indices]), np.zeros(len(indices), dtype=int),
            raw_outputs=raw[indices], row_ids=indices,
        ))
    monkeypatch.setattr(trainer, "load_and_split_bsimar", lambda *args, **kwargs: (*splits, normalizer))
    monkeypatch.setattr(trainer, "_full_terminal_dataset_provenance", lambda path: {
        "dataset": "fixture.npz", "dataset_sha256": "a" * 64,
    })
    monkeypatch.setattr(trainer, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(trainer, "_NUM_WORKERS", 1)
    calls: list[np.ndarray] = []

    def prepare(path: str, row_ids: np.ndarray, device: str, *, floors: np.ndarray,
                min_count: int) -> tuple:
        calls.append(row_ids.copy())
        return fit_worst_group_spec(
            raw[row_ids], geometry[row_ids, 2], np.full(len(row_ids), "on"),
            np.full(len(row_ids), "fixture:pdk.17"), floors=floors, min_count=min_count,
        )

    monkeypatch.setattr(worst_group, "prepare_worst_group", prepare)
    config = DirectNetConfig(batch_size=4, trunk_hidden=8, trunk_layers=1,
                             max_epochs=2, patience=2)
    markers = []
    for prefix, coefficient in (("control", 0.), ("worst", .01)):
        torch.manual_seed(779)
        trainer.train_directnet(
            str(tmp_path / "fixture.npz"), config=config, save_prefix=prefix,
            device_str="cpu", num_tech_codes=2, p_unknown=0., overwrite=True,
            lam_worst_group=coefficient,
            worst_group_floors=[1e-12] * 3 + [1e-22] * 3,
            worst_group_min_count=2, worst_group_weight_cap=2.,
        )
        markers.append(json.loads((tmp_path / f"{prefix}_best.pt.complete").read_text()))
    assert len(calls) == 1
    assert np.array_equal(calls[0], splits[0].row_ids)
    control, candidate = (marker["training"] for marker in markers)
    assert control["optimizer_steps"] == candidate["optimizer_steps"] == 6
    assert control["split_order_sha256"] == candidate["split_order_sha256"]
    assert control["selected_epoch"] >= 1 and candidate["selected_epoch"] >= 1
    assert "worst_group" not in control
    assert candidate["worst_group"]["coefficient"] == .01
    assert candidate["worst_group"]["weight_cap"] == 2.
    assert candidate["worst_group"]["specification"]["counts"] == [12] * 6
    assert candidate["worst_group"]["specification"]["floors"] == [1e-12] * 3 + [1e-22] * 3
    assert len(markers[1]["checkpoint_sha256"]) == 64
    assert len(markers[1]["normalization_sha256"]) == 64


def test_reference_audit_never_invents_floor_from_identical_repeats() -> None:
    from scripts.calibrate_worst_group import summarize
    values = [1e-4, 1e-12, 1e-14, 1e-17, 2e-17, -3e-17]
    result = summarize([{"status": "ok", "pycmg": values,
                         "ngspice_default": values, "ngspice_tight": values}])
    assert all(row["measured_resolution_floor"] is None for row in result.values())
    assert all(row["identical_tolerance_repeat_count"] == 1 for row in result.values())
    assert all(row["max_output_float64_spacing"] > 0 for row in result.values())


def test_native_reference_preserves_precision_and_device_current_sign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from scripts import calibrate_worst_group as calibration
    calls: list[tuple] = []

    def run(*args: object) -> np.ndarray:
        calls.append(args)
        result = np.zeros((1, 12))
        result[0, 1::2] = [-1e-4, -1e-12, -1e-14, 1e-17, 2e-17, -3e-17]
        return result

    monkeypatch.setattr(calibration, "run_ngspice_wrdata", run)
    result = calibration.native_reference(
        tmp_path / "fixture.lib", "nch_lvt_mac", np.array([.1, .2, 0., 0.]),
        300.15, tmp_path, tight=True,
    )
    assert np.array_equal(result, np.array([1e-4, 1e-12, 1e-14, 1e-17, 2e-17, -3e-17]))
    assert "Ncal d g s b nch_lvt_mac" in calls[0][0]
    assert calls[0][4] == "set numdgt=17\nop"
    assert "@ncal[qd] @ncal[qg] @ncal[qb]" in calls[0][1]


def test_w_coefficient_is_one_frozen_rule_with_loud_invalid_norms() -> None:
    from scripts.calibrate_worst_group_coefficient import coefficient_from_norms
    assert coefficient_from_norms(np.array([1., 2., 3.]), np.full(3, 100.)) == pytest.approx(.002)
    assert coefficient_from_norms(np.ones(3), np.ones(3)) == .01
    for bad in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match="finite positive"):
            coefficient_from_norms(np.array([bad]), np.ones(1))
        with pytest.raises(ValueError, match="finite positive"):
            coefficient_from_norms(np.ones(1), np.array([bad]))


def test_w_gradient_calibration_uses_paired_forward_without_optimizer_updates() -> None:
    from neural_network.data.dataset import MOSFETDataset
    from neural_network.models.direct_net import DirectNet
    from scripts.calibrate_worst_group_coefficient import calibrate_batches, model_digest
    rng = np.random.default_rng(87)
    raw = rng.normal(size=(10, 6))
    stats = _stats()
    dataset = MOSFETDataset(
        rng.normal(size=(10, 7)), (raw - stats.output_mean) / stats.output_std,
        np.arange(10) % 2, raw_outputs=raw, row_ids=np.arange(100, 110),
    )
    spec, ids = _spec(raw)
    torch.manual_seed(42)
    model = DirectNet(hidden_dim=8, n_layers=2, num_tech_codes=3, unknown_code_id=2)
    before = model_digest(model)
    state = torch.get_rng_state()
    arguments = (model, dataset, np.ones((10, 6)), ids, WorstGroupLoss(stats, spec),
                 np.arange(10).reshape(2, 5), torch.device("cpu"))
    records = calibrate_batches(*arguments)
    torch.set_rng_state(state)
    repeated = calibrate_batches(*arguments)
    assert records == repeated
    assert len(records) == 2
    assert all(row["base_gradient_norm"] > 0 and row["worst_gradient_norm"] > 0 for row in records)
    assert model_digest(model) == before
    assert all(parameter.grad is None for parameter in model.parameters())
