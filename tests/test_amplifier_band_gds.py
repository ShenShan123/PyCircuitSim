"""G must score the gds the circuit solver stamps, on band rows only, and stay paired.

Why these contracts matter (docs/plans/2026-12-04-amplifier-ac-accuracy.md):
open-loop amplifier error is NN saturation gds at sub-uA to uA bias. A loss
whose gds differs from the runtime stamp optimizes the wrong quantity; one
that maps through the predicted current can be lowered by moving the value
(the E1 failure); one that consumes RNG unpairs the fine-tune control.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from neural_network.config import DirectNetConfig  # noqa: E402
from neural_network.data.current_jacobian import (  # noqa: E402
    CurrentJacobianData, band_candidates,
)
from neural_network.data.normalize import NormStats  # noqa: E402
from neural_network.losses.band_gds import (  # noqa: E402
    BandGdsLoss, BandGdsObjective, saturated,
)
from neural_network.models.direct_net import DirectNet  # noqa: E402
from neural_network.training import trainer  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF, PMOS_DNF  # noqa: E402
from scripts.prepare_current_jacobian_data import select_rows  # noqa: E402

COLUMNS = ["i_d", "i_g", "i_b", "qd", "qg", "qb"]


def _stats() -> NormStats:
    return NormStats(
        mode="asinh",
        input_mean=np.array([0.3, 0.4, 0.0, -0.1, 1.5, 2e-8, 320.0]),
        input_std=np.array([0.2, 0.25, 1.0, 0.15, 0.8, 5e-9, 40.0]),
        input_min=np.array([-1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0]),
        input_max=np.array([1.0, 1.0, 0.0, 1.0, 8.0, 1e-6, 500.0]),
        output_mean=np.array([0.7, 0.0, 0.0, 0.0, 0.0, 0.0]),
        output_std=np.array([3.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        asinh_scale=np.array([2e-7, 1e-12, 1e-12, 1e-16, 1e-16, 1e-16]),
        output_columns=COLUMNS,
    )


def _bundle(root: Path) -> tuple[Path, DirectNet, NormStats]:
    torch.manual_seed(1204)
    model = DirectNet(input_dim=7, hidden_dim=16, n_layers=2, output_dim=6,
                      num_tech_codes=2, tech_embed_dim=2, tech_embed_dropout=0.0,
                      unknown_code_id=1)
    checkpoint = root / "g_best.pt"
    torch.save(model.state_dict(), checkpoint)
    stats = _stats()
    stats.save(str(root / "g_norm.npz"))
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()  # noqa: E731
    (root / "g_best.pt.complete").write_text(json.dumps({
        "family": "directnet-full", "checkpoint": checkpoint.name,
        "checkpoint_sha256": digest(checkpoint), "normalization": "g_norm.npz",
        "normalization_sha256": digest(root / "g_norm.npz"), "output_columns": COLUMNS}))
    model.eval()
    return checkpoint, model, stats


def _normalized(stats: NormStats, vd: float, vg: float, vb: float) -> torch.Tensor:
    raw = np.array([vd, vg, 0.0, vb, np.log2(2.0), 16e-9, 300.15])
    return torch.tensor((raw - stats.input_mean) / stats.input_std,
                        dtype=torch.float32).unsqueeze(0)


@pytest.mark.parametrize("device_class,bias", [(NMOS_DNF, (0.45, 0.35, -0.05)),
                                               (PMOS_DNF, (-0.45, -0.35, 0.05))])
def test_loss_gds_equals_runtime_stamp_when_value_is_exact(
        tmp_path: Path, device_class: type, bias: tuple[float, float, float]) -> None:
    checkpoint, model, stats = _bundle(tmp_path)
    vd, vg, vb = bias
    device = device_class(name="M", nodes=["d", "g", "s", "b"], model_path=str(checkpoint),
                          L=16e-9, NFIN=2, temperature=300.15, tech_code=0)
    currents, jacobian = device.get_terminal_stamp({"d": vd, "g": vg, "s": 0.0, "b": vb})

    x = _normalized(stats, vd, vg, vb).requires_grad_(True)
    prediction = model(x, tech_codes=torch.tensor([0]))
    loss = BandGdsLoss(stats, cap=3.0)
    gds = loss.gds(prediction, x, torch.tensor([currents[0]], dtype=torch.float64))
    assert float(gds.detach()) == pytest.approx(jacobian[0, 0], rel=1e-6, abs=0)
    # The physical loss of an exact slope is zero.
    exact = loss(prediction, x, torch.tensor([currents[0]], dtype=torch.float64),
                 torch.tensor([jacobian[0, 0]], dtype=torch.float64))
    assert float(exact.detach()) == pytest.approx(0, abs=1e-6)


def test_moving_the_predicted_current_cannot_lower_the_loss(tmp_path: Path) -> None:
    """E1 mapped labels through the predicted current and was gamed that way."""
    _, model, stats = _bundle(tmp_path)
    x = _normalized(stats, 0.45, 0.35, 0.0).requires_grad_(True)
    label_current = torch.tensor([3e-7], dtype=torch.float64)
    label_gds = torch.tensor([2e-8], dtype=torch.float64)
    loss = BandGdsLoss(stats, cap=3.0)
    before = float(loss(model(x, tech_codes=torch.tensor([0])), x, label_current, label_gds))
    with torch.no_grad():
        model.net[-1].bias[0] += 2.0  # shift the i_d value, not its slope
    after = float(loss(model(x, tech_codes=torch.tensor([0])), x, label_current, label_gds))
    assert after == pytest.approx(before, rel=1e-6)


def test_loss_is_bounded_and_fails_loud_on_nonfinite(tmp_path: Path) -> None:
    _, model, stats = _bundle(tmp_path)
    x = _normalized(stats, 0.45, 0.35, 0.0).requires_grad_(True)
    loss = BandGdsLoss(stats, cap=3.0)
    current = torch.tensor([3e-7], dtype=torch.float64)
    tiny = float(loss(model(x, tech_codes=torch.tensor([0])), x, current,
                      torch.tensor([1e-30], dtype=torch.float64)))
    assert 2.99 < tiny <= 3.0
    with pytest.raises(FloatingPointError):
        loss(model(x, tech_codes=torch.tensor([0])), x, current,
             torch.tensor([float("nan")], dtype=torch.float64))


def test_objective_consumes_no_rng_and_restores_training_mode(tmp_path: Path) -> None:
    _, _, stats = _bundle(tmp_path)
    model = DirectNet(input_dim=7, hidden_dim=8, n_layers=1, output_dim=6, num_tech_codes=2,
                      tech_embed_dim=2, tech_embed_dropout=0.5, unknown_code_id=1)
    model.train()
    rows = 5
    objective = BandGdsObjective(
        torch.randn(rows, 7), torch.zeros(rows, dtype=torch.long),
        torch.full((rows,), 3e-7, dtype=torch.float64),
        torch.full((rows,), 2e-8, dtype=torch.float64),
        BandGdsLoss(stats, cap=3.0), coefficient=0.1, batch_size=3, order_seed=7)
    state = torch.get_rng_state()
    value = objective(model)
    assert torch.equal(state, torch.get_rng_state())
    assert model.training
    value.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert objective.offset == 3


def test_band_rows_are_forward_biased_in_the_density_window() -> None:
    inputs = np.array([[0.30, 0.3, 0, 0], [0.004, 0.3, 0, 0], [-0.3, 0.3, 0, 0],
                       [0.30, 0.3, 0, 0], [0.30, 0.3, 0, 0]])
    outputs = np.zeros((5, 6))
    outputs[:, 0] = [-1e-6, -1e-6, 1e-6, -1e-8, -1e-4]
    geometry = np.full((5, 3), 2.0)
    np.testing.assert_array_equal(band_candidates(inputs, outputs, geometry, "nmos"),
                                  [True, False, False, False, False])
    np.testing.assert_array_equal(band_candidates(-inputs, -outputs, geometry, "pmos"),
                                  [True, False, False, False, False])


def test_band_selection_samples_only_candidates_and_validates_each_stratum() -> None:
    inputs = np.tile([[0.3, 0.5, 0, 0]], (18, 1))
    inputs[::2, 0] = -0.3  # reverse bias rows are never candidates
    arrays = dict(inputs=inputs, outputs=np.full((18, 6), -1e-6),
                  geometry=np.repeat([[2, 16e-9, 300.15], [3, 16e-9, 300.15],
                                      [4, 16e-9, 300.15]], 6, axis=0),
                  row_ids=np.arange(18) + 100,
                  split_partition=np.repeat([0, 1, 2], 6).astype(np.int8),
                  split_rank=np.tile(np.arange(6), 3))
    mask = band_candidates(arrays["inputs"], arrays["outputs"], arrays["geometry"], "nmos")
    selected, validated = select_rows(arrays, np.zeros(18), "nmos", 2, 42, mask)
    assert mask[selected].all() and len(selected) == 6
    assert len(validated) == 3 and set(validated) <= set(selected)


def test_saturation_mask_uses_label_gain() -> None:
    jacobian = np.zeros((3, 4, 4))
    jacobian[:, 0, 0] = [1e-7, 1e-7, 0.0]
    jacobian[:, 0, 1] = [6e-7, 4e-7, 1e-6]
    np.testing.assert_array_equal(saturated(jacobian), [True, False, False])


def _dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int = 40) -> Path:
    rng = np.random.default_rng(1204)
    path = tmp_path / "training.npz"
    np.savez(path, inputs=np.column_stack([rng.uniform(0.1, 0.6, (rows, 2)), np.zeros(rows),
                                           rng.uniform(-0.1, 0, rows)]),
             geometry=np.column_stack([np.full(rows, 2.0), np.full(rows, 16e-9),
                                       np.full(rows, 300.15), np.zeros((rows, 12))]),
             outputs=np.column_stack([-rng.uniform(1e-7, 1e-5, rows),
                                      rng.normal(scale=1e-12, size=(rows, 2)),
                                      rng.normal(scale=1e-15, size=(rows, 3))]),
             meta_output_columns=np.asarray(COLUMNS), sample_class=np.zeros(rows, dtype=np.int8),
             row_ids=np.arange(rows, dtype=np.int64) + 10)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".npz.complete").write_text(json.dumps(
        {"dataset": path.name, "dataset_sha256": digest, "source_commit": "a" * 40,
         "source_dirty": False}))
    monkeypatch.setattr("neural_network.eval.loo_labels.get_or_build_tech_variant_labels",
                        lambda *_a, **_k: np.zeros(rows, dtype=int))
    monkeypatch.setattr(trainer, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(trainer, "_NUM_WORKERS", 1)
    jacobian = np.zeros((rows, 4, 4))
    jacobian[:, 0, 0], jacobian[:, 0, 1] = -1e-8, -1e-6
    labels = CurrentJacobianData(np.arange(rows) + 10, np.zeros(rows, dtype=np.int8), jacobian,
                                 np.ones((4, 4)), {"selection": "band"})
    monkeypatch.setattr("neural_network.data.current_jacobian.load_current_jacobian",
                        lambda *_a: labels)
    (tmp_path / "band.npz").write_bytes(b"sidecar")
    (tmp_path / "band.npz.complete").write_text("{}")
    return path


def test_g_fine_tune_records_final_epoch_and_requires_matching_normalization(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _dataset(tmp_path, monkeypatch)
    config = DirectNetConfig(batch_size=16, trunk_hidden=8, trunk_layers=1, max_epochs=2,
                             patience=10)
    common = dict(device_str="cpu", overwrite=True, num_tech_codes=2, p_unknown=0.0,
                  split_mode="random")
    torch.manual_seed(1)
    trainer.train_directnet(str(data), config=config, save_prefix="base", **common)
    # Random split re-derives the same partition from the same seed, so the
    # warm start sees identical statistics; a refit mismatch must fail.
    monkeypatch.setattr(trainer, "load_and_split_bsimar", _forced_train_split(trainer.load_and_split_bsimar))
    torch.manual_seed(1)
    trainer.train_directnet(str(data), config=config, save_prefix="g", init_from="base",
                            band_gds=str(tmp_path / "band.npz"), lam_band_gds=0.1,
                            checkpoint_rule="final", require_init_normalization=True,
                            **{**common, "split_mode": "combo"})
    training = json.loads((tmp_path / "g_best.pt.complete").read_text())["training"]
    assert training["selected_epoch"] == training["epochs_run"] == 2
    assert training["checkpoint_rule"] == "final"
    assert training["band_gds"]["training_rows"] > 0
    stats = NormStats.load(str(tmp_path / "base_norm.npz"))
    stats.output_std = stats.output_std * 1.0001
    stats.save(str(tmp_path / "base_norm.npz"))
    with pytest.raises(ValueError, match="refit normalization differs"):
        trainer.train_directnet(str(data), config=config, save_prefix="g2", init_from="base",
                                require_init_normalization=True, **{**common, "split_mode": "combo"})


def _forced_train_split(original: Callable[..., Any]) -> Callable[..., Any]:
    """Use the random split for the combo-only G path on a one-geometry toy set."""
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        kwargs["split_mode"] = "random"
        return original(*args, **kwargs)
    return wrapper
