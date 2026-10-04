"""Opt-in ports of the earlier NN families must change only what they claim.

Each re-tried family is screened against a control retrained from the same
commit, so (1) the default path must stay bit-identical, and (2) each port
must supervise the quantity its original supervised; otherwise a rejection
or a pass would say nothing about the original mechanism.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.config import DirectNetConfig  # noqa: E402
from neural_network.data.charge_jacobian import (  # noqa: E402
    charge_label_mismatch, origin_ambiguous, validate_charge_jacobians,
)
from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER  # noqa: E402
from neural_network.data.current_jacobian import CurrentJacobianData  # noqa: E402
from neural_network.data.dataset import MOSFETDataset  # noqa: E402
from neural_network.data.normalize import NormStats, normalizer_from_stats  # noqa: E402
from neural_network.losses.bni_mae import compute_lds_weights_per_target  # noqa: E402
from neural_network.losses.current_jacobian import (  # noqa: E402
    ChargeSobolevLoss, IdSobolevLoss, SparseJacobianObjective,
)
from neural_network.training import trainer  # noqa: E402


def stats() -> NormStats:
    return NormStats(
        mode="asinh", input_mean=np.zeros(7), input_std=np.array([2., 3., 1., 4., 1., 1., 1.]),
        input_min=np.full(7, -10.), input_max=np.full(7, 10.),
        output_mean=np.arange(6) / 10, output_std=np.arange(1., 7.),
        asinh_scale=np.arange(1., 7.) * 1e-4,
        output_columns=list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
    )


# ── E7: LDS ────────────────────────────────────────────────────────────────

def skewed_targets() -> np.ndarray:
    rng = np.random.default_rng(3)
    common = rng.normal(0., .05, size=(20000, 1))
    rare = rng.uniform(2., 3., size=(200, 1))
    return np.vstack([common, rare])


def test_legacy_lds_is_inert_once_every_bin_is_populated() -> None:
    """Why E7 exists: the shipped clip makes populated datasets plain MAE."""
    y = np.repeat(np.linspace(-1., 1., 100)[:, None], 150, axis=0)
    weights = compute_lds_weights_per_target(y)
    np.testing.assert_allclose(weights, 1.0, rtol=1e-6)


def test_density_lds_up_weights_rare_targets_at_unit_mean() -> None:
    y = skewed_targets()
    legacy = compute_lds_weights_per_target(y)
    density = compute_lds_weights_per_target(y, reweight="density")
    np.testing.assert_allclose(density.mean(axis=0), 1.0, rtol=1e-6)
    common, rare = density[:20000, 0].mean(), density[20000:, 0].mean()
    assert rare > 10 * common
    # Legacy saturates the dense core and gives the rare tail only the clip
    # ratio, so density reweighting must move far more mass to the tail.
    assert rare / common > legacy[20000:, 0].mean() / legacy[:20000, 0].mean()


def test_unknown_lds_mode_fails_loudly() -> None:
    with pytest.raises(ValueError, match="LDS"):
        compute_lds_weights_per_target(skewed_targets(), reweight="sqrt")


# ── E1: id-Sobolev ─────────────────────────────────────────────────────────

class LinearSurface(torch.nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight.clone())

    def forward(self, x: torch.Tensor, *, tech_codes: torch.Tensor | None = None) -> torch.Tensor:
        del tech_codes
        return x @ self.weight.T


def physical_drain_jacobian(norm: NormStats, weight: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Analytic dI_d/dV of a linear normalized surface, in the label layout."""
    inner = prediction[:, 0].double() * norm.output_std[0] + norm.output_mean[0]
    factor = norm.asinh_scale[0] * torch.cosh(inner) * norm.output_std[0]
    target = torch.zeros((len(prediction), 4, 4), dtype=torch.float64)
    for column in (0, 1, 3):
        target[:, 0, column] = factor * weight[0, column].double() / norm.input_std[column]
    return target


def test_id_sobolev_is_zero_exactly_when_drain_slopes_match_osdi() -> None:
    norm = stats()
    weight = (torch.arange(42, dtype=torch.float32).reshape(6, 7) + 1) / 100
    x = torch.tensor([[.2, .1, 0., -.3, 0., 0., 0.], [.1, -.2, 0., .1, 0., 0., 0.]], requires_grad=True)
    model = LinearSurface(weight)
    prediction = model(x)
    target = physical_drain_jacobian(norm, weight, prediction.detach())
    reference = torch.full((2,), 1e-3, dtype=torch.float64)
    loss = IdSobolevLoss(norm)(prediction, x, target, reference)
    assert float(loss.detach()) < 1e-6
    wrong = target.clone()
    wrong[:, 0, 0] *= -1  # a negative output conductance is the K/W failure mode
    assert float(IdSobolevLoss(norm)(model(x), x, wrong, reference).detach()) > 1e-3


def test_id_sobolev_masks_noise_rows_and_boosts_conducting_rows() -> None:
    norm = stats()
    model = LinearSurface(torch.zeros(6, 7))
    x = torch.zeros((3, 7), requires_grad=True)
    target = torch.zeros((3, 4, 4), dtype=torch.float64)
    target[:, 0, 0] = 1e-6
    criterion = IdSobolevLoss(norm)
    losses = [float(criterion(model(x), x, target, torch.full((3,), value, dtype=torch.float64)))
              for value in (1e-13, 1e-8, 1e-5)]
    assert losses[0] == 0.0
    assert losses[1] > 0
    assert losses[2] == pytest.approx(4 * losses[1], rel=1e-5)


def test_id_sobolev_gradient_moves_a_wrong_slope_toward_the_label() -> None:
    norm = stats()
    model = LinearSurface(torch.zeros(6, 7))
    x = torch.zeros((4, 7))
    target = torch.zeros((4, 4, 4), dtype=torch.float64)
    target[:, 0, 0] = 1e-4
    objective = SparseJacobianObjective(x, torch.zeros(4, dtype=torch.long), target,
                                        IdSobolevLoss(norm), 1., 4,
                                        torch.full((4,), 1e-3, dtype=torch.float64))
    objective(model).backward()
    assert model.weight.grad[0, 0] < 0  # descent increases dI_d/dV_d
    assert torch.count_nonzero(model.weight.grad[1:]) == 0  # only the drain head


# ── E4: charge-Sobolev ─────────────────────────────────────────────────────

def test_charge_sobolev_supervises_qd_qg_against_vd_vg_in_the_stored_convention() -> None:
    norm = stats()
    weight = torch.arange(42, dtype=torch.float32).reshape(6, 7) / 100
    x = torch.tensor([[.2, .1, 0., -.3, 0., 0., 0.]], requires_grad=True)
    model = LinearSurface(weight)
    prediction = model(x)
    target = torch.zeros((1, 4, 4), dtype=torch.float64)
    for head, row in ((3, 0), (4, 1)):
        inner = prediction[0, head].double().detach() * norm.output_std[head] + norm.output_mean[head]
        factor = norm.asinh_scale[head] * torch.cosh(inner) * norm.output_std[head]
        for column in (0, 1):
            target[0, row, column] = factor * weight[head, column].double() / norm.input_std[column]
    assert float(ChargeSobolevLoss(norm, cap_floor=1e-30)(prediction, x, target).detach()) < 1e-6
    flipped = target.clone()
    flipped[0, 1, 0] *= -1  # the retired SPICE off-diagonal sign map
    assert float(ChargeSobolevLoss(norm, cap_floor=1e-30)(model(x), x, flipped).detach()) > 1e-3


def test_charge_labels_reject_finite_difference_or_closure_failures() -> None:
    label = np.array([[[2., -1., -1., 0.], [-1., 3., -1., -1.], [-1., -1., 3., -1.], [0., -1., -1., 2.]]]) * 1e-17
    validate_charge_jacobians(label, 1e-21)
    assert not charge_label_mismatch(label, label * (1 + 5e-4), 1e-3, 1e-21).any()
    assert charge_label_mismatch(label, label * 1.01, 1e-3, 1e-21).all()
    broken = label.copy()
    broken[0, 0, 0] *= 2
    with pytest.raises(ValueError, match="closure"):
        validate_charge_jacobians(broken, 1e-21)


# ── Trainer wiring ─────────────────────────────────────────────────────────

def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    norm = stats()
    rng = np.random.default_rng(12)
    normalizer = normalizer_from_stats(norm)
    datasets = []
    for offset, rows in ((0, 300), (400, 4), (500, 4)):
        x = rng.normal(scale=.1, size=(rows, 7))
        y = rng.normal(scale=.1, size=(rows, 6))
        # Sub-uA drain rows for E2/E3; a >100-row bin plus a rare tail for E7.
        rare = max(rows // 25, 2)
        y[:rows - rare, 0] = rng.uniform(1e-5, 1e-3, size=rows - rare)
        y[rows - rare:, 0] = 2.
        datasets.append(MOSFETDataset(x, y, np.zeros(rows, dtype=int),
            raw_outputs=normalizer.denormalize_outputs(y), row_ids=np.arange(offset, offset + rows)))
    labels = CurrentJacobianData(np.array([1, 3]), np.zeros(2, dtype=int),
        np.full((2, 4, 4), 1e-5), np.full((4, 4), 1e-4), {})
    for name in ("labels.npz", "charges.npz"):
        (tmp_path / name).write_bytes(b"unit-test sidecar")
        (tmp_path / name).with_suffix(".npz.complete").write_text("{}")
    monkeypatch.setattr(trainer, "_full_terminal_dataset_provenance", lambda _: {"dataset_sha256": "a"*64})
    monkeypatch.setattr(trainer, "load_and_split_bsimar", lambda *args, **kwargs: (*datasets, normalizer))
    monkeypatch.setattr("neural_network.data.current_jacobian.load_current_jacobian", lambda *args: labels)
    monkeypatch.setattr("neural_network.data.charge_jacobian.load_charge_jacobian", lambda *args: labels)
    monkeypatch.setattr(trainer, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setenv("BSIMAR_LOADER", "device")


def train(tmp_path: Path, name: str, **options: object) -> tuple[dict, dict]:
    torch.manual_seed(12)
    model, _ = trainer.train_directnet(
        "fixture.npz", config=DirectNetConfig(trunk_hidden=8, trunk_layers=1,
                                              batch_size=64, max_epochs=2, patience=3),
        save_prefix=name, num_tech_codes=2, p_unknown=0., **options)
    marker = json.loads((tmp_path / f"{name}_best.pt.complete").read_text())["training"]
    return marker, {key: value.clone() for key, value in model.state_dict().items()}


ARMS = {
    "E1": dict(current_jacobian="labels.npz", lam_current_jacobian=.02,
               jacobian_space="normalized-id", jacobian_batch_size=2),
    "E2": dict(subthresh=True, lam_subthresh=.002),
    "E3": dict(subthresh=True, lam_subthresh=.02, subthresh_s2=1e-7, subthresh_upper=3e-5),
    "E4": dict(charge_jacobian="charges.npz", lam_charge_jacobian=.05, charge_jacobian_batch_size=2),
    "E7": dict(lds_mode="density"),
}
RECORDED = {"E1": ("current_jacobian", "space"), "E2": ("subthresh", "coefficient"),
            "E3": ("subthresh", "s2"), "E4": ("charge_jacobian", "coefficient"), "E7": ("lds_mode", None)}


def test_defaults_are_bit_identical_and_record_no_retry_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture(tmp_path, monkeypatch)
    base_marker, base = train(tmp_path, "base")
    explicit_marker, explicit = train(tmp_path, "explicit", lds_mode="legacy", jacobian_space="physical",
                                      subthresh=False, lam_charge_jacobian=0.)
    assert all(torch.equal(base[key], explicit[key]) for key in base)
    for field in ("subthresh", "lds_mode", "charge_jacobian"):
        assert field not in base_marker and field not in explicit_marker


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_each_arm_changes_training_and_records_its_mechanism(
    arm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture(tmp_path, monkeypatch)
    base_marker, base = train(tmp_path, "base")
    marker, weights = train(tmp_path, arm, **(
        {**ARMS[arm], **{key: str(tmp_path / value) for key, value in ARMS[arm].items()
                         if key in ("current_jacobian", "charge_jacobian")}}))
    field, key = RECORDED[arm]
    assert field in marker and (key is None or key in marker[field])
    assert marker["optimizer_steps"] == base_marker["optimizer_steps"]
    assert any(not torch.equal(base[name], weights[name]) for name in base)


@pytest.mark.parametrize("options", [
    dict(subthresh=True, current_basis="kcl"),
    dict(lds_mode="density", amp=True),
    dict(charge_jacobian="charges.npz", lam_charge_jacobian=.05,
         current_jacobian="labels.npz", lam_current_jacobian=.01),
    dict(jacobian_space="sobolev"),
])
def test_invalid_retry_combinations_fail_before_training(options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        trainer.train_directnet("unused.npz", **options)


# ── Retry screen provenance ────────────────────────────────────────────────

def markers(arm: str) -> tuple[dict, dict]:
    from scripts.screen_retry_candidate import MATCHED_TRAINING_FIELDS, REGISTERED

    training = {field: None for field in MATCHED_TRAINING_FIELDS}
    training.update(tech_scope="tsmc5", training_dirty=False, training_commit="a"*40, amp=False,
                    split_mode="combo", optimizer_steps=10)
    base = dict(family="directnet-full", dataset_sha256="d", checkpoint="x_nmos_best.pt",
                output_columns=list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER), dataset_source_commit="c",
                dataset_completion_marker_sha256="m", normalization_sha256="n", training=training)
    candidate = json.loads(json.dumps(base))
    for field, value in REGISTERED[arm].items():
        candidate["training"][field] = dict(value) if isinstance(value, dict) else value
    return base, candidate


@pytest.mark.parametrize("arm", ["E2", "E3", "E7"])
def test_retry_screen_accepts_exactly_the_registered_mechanism(arm: str) -> None:
    from scripts.screen_retry_candidate import validate_retry_markers

    validate_retry_markers(*markers(arm), "d", "tsmc5", "nmos", arm)


@pytest.mark.parametrize("mutation", ["coefficient", "extra_mechanism", "control_mechanism", "commit"])
def test_retry_screen_rejects_a_comparison_that_is_not_the_registered_arm(mutation: str) -> None:
    """A tuned coefficient or a second mechanism would make the verdict about another arm."""
    from scripts.screen_retry_candidate import validate_retry_markers

    control, candidate = markers("E2")
    if mutation == "coefficient":
        candidate["training"]["subthresh"]["coefficient"] = 0.003
    elif mutation == "extra_mechanism":
        candidate["training"]["lds_mode"] = "density"
    elif mutation == "control_mechanism":
        control["training"]["lds_mode"] = "density"
    else:
        candidate["training"]["training_commit"] = "b"*40
    with pytest.raises(ValueError):
        validate_retry_markers(control, candidate, "d", "tsmc5", "nmos", "E2")


def test_e1b_drops_drain_origin_rows_from_id_sobolev_supervision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Origin rows demand normalized slopes in the hundreds; E1b must not see them."""
    fixture(tmp_path, monkeypatch)
    train_split = trainer.load_and_split_bsimar()[0]
    train_split.inputs[1, 0] = 0.0  # Vds = 0 V on a supervised row
    train_split.inputs[3, 0] = 0.5  # Vds = 1 V (input_std 2) stays
    options = dict(current_jacobian=str(tmp_path / "labels.npz"), lam_current_jacobian=.02,
                   jacobian_space="normalized-id", jacobian_batch_size=2)
    full, _ = train(tmp_path, "E1", **options)
    excluded, _ = train(tmp_path, "E1b", jacobian_exclude_origin=True, **options)
    assert full["current_jacobian"]["training_rows"] == 2
    assert excluded["current_jacobian"]["training_rows"] == 1
    assert excluded["current_jacobian"]["exclude_abs_vds_at_most"] == 0.005
    with pytest.raises(ValueError, match="origin exclusion"):
        trainer.train_directnet("unused.npz", jacobian_exclude_origin=True)


def test_charge_supervision_skips_only_the_source_drain_symmetry_point() -> None:
    """At Vds ~ 0 OSDI's matrix and the stored charges disagree; elsewhere labels are checked."""
    vds = np.array([0., 5e-5, -1e-4, 1.5e-4, -0.3])
    np.testing.assert_array_equal(origin_ambiguous(vds, 1e-4), [True, True, True, False, False])


def test_id_sobolev_gradients_stay_finite_when_a_prediction_leaves_float32_sinh_range() -> None:
    """Captured E1b failure: one derivative row reached inner 126 in float32."""
    norm = stats()
    norm.output_std[:] = 4.
    model = LinearSurface(torch.zeros(6, 7))
    with torch.no_grad():
        model.weight[0, 0] = 1.
    x = torch.tensor([[-35., 0., 0., 0., 0., 0., 0.], [.1, 0., 0., 0., 0., 0., 0.]], requires_grad=True)
    target = torch.zeros((2, 4, 4), dtype=torch.float64)
    target[:, 0, 0] = 1e-4
    loss = IdSobolevLoss(norm)(model(x), x, target, torch.full((2,), 1e-3, dtype=torch.float64))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(model.weight.grad).all()
