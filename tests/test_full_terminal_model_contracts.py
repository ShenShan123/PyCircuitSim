"""Shared contracts for the DirectNet and BSIM-AR families."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "external_compact_models"))

from neural_network.data.normalize import NormStats
from neural_network.models.direct_net import DirectNet, DirectNetEnsemble
from neural_network.models.transformer import (
    TransformerEncoderModel,
)

from scripts.build_directnet_ensemble import pack
from pycircuitsim.circuit import Circuit
from pycircuitsim.models.mosfet_bsimar import (
    NMOS_TFF,
    PMOS_TFF,
)
from pycircuitsim.models.mosfet_directnet import (
    NMOS_DNF,
    PMOS_DNF,
    prefetch_batched,
)
from pycircuitsim.parser import Parser, _resolve_nn_checkpoint_uncached
from pycircuitsim.solver import (
    _full_charge_stamp,
    _full_current_stamp,
    _is_mosfet,
    _require_nn_caps,
)

FULL_COLUMNS = ["i_d", "i_g", "i_b", "qd", "qg", "qb"]
TFF_COLUMNS = ["qg", "qb", "qd", "i_d", "i_g", "i_b"]
VOLTAGES = {"d": 0.20, "g": 0.30, "s": 0.05, "b": 0.10}


@dataclass(frozen=True)
class FullTerminalFamily:
    """The facts that vary across the two full-terminal adapters."""

    slug: str
    level: int
    family_parameter: str
    # Persisted in every bundle's completion marker; kept with its pre-V7.8.1
    # "-full" suffix so published and campaign bundles still load.
    marker_family: str
    nmos_type: type[Any]
    pmos_type: type[Any]
    checksum_artifacts: tuple[str, ...]


DIRECTNET = FullTerminalFamily(
    "directnet",
    75,
    "directnet",
    "directnet-full",
    NMOS_DNF,
    PMOS_DNF,
    ("best.pt", "norm.npz"),
)
BSIMAR = FullTerminalFamily(
    "bsimar",
    76,
    "bsimar",
    "bsimar-full",
    NMOS_TFF,
    PMOS_TFF,
    ("best.pt", "norm.npz", "config.npz"),
)
FAMILIES = (DIRECTNET, BSIMAR)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_checkpoint(
    root: Path,
    family: FullTerminalFamily,
    stem: str = "full",
    vocab: int = 2,
) -> Path:
    if family is DIRECTNET:
        model: torch.nn.Module = DirectNet(
            input_dim=7,
            hidden_dim=8,
            n_layers=1,
            output_dim=len(FULL_COLUMNS),
            num_tech_codes=vocab,
            tech_embed_dim=2,
            tech_embed_dropout=0.0,
            unknown_code_id=vocab - 1,
        )
    else:
        model = TransformerEncoderModel(
            input_dim=7,
            target_dim=len(TFF_COLUMNS),
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            dropout=0.0,
            num_tech_codes=vocab,
            tech_embed_dropout=0.0,
            unknown_code_id=vocab - 1,
        )

    checkpoint = root / f"{stem}_best.pt"
    torch.save(model.state_dict(), checkpoint)
    norm_path = root / f"{stem}_norm.npz"
    # The bound surfaces below are encoded so the runtime's s*sinh(u) recovers
    # each value. DirectNet uses a large scale with std 1/s, which keeps its
    # random-weight outputs in the near-linear range of sinh.
    scale = _DN_SCALE if family is DIRECTNET else 1.0
    NormStats(
        mode="asinh",
        input_mean=np.zeros(7),
        input_std=np.ones(7),
        input_min=np.asarray([-1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0]),
        input_max=np.asarray([1.0, 1.0, 0.0, 1.0, 8.0, 1e-6, 500.0]),
        output_mean=np.zeros(len(FULL_COLUMNS)),
        output_std=np.full(len(FULL_COLUMNS), 1.0 / scale),
        output_columns=FULL_COLUMNS,
        asinh_scale=np.full(len(FULL_COLUMNS), scale),
    ).save(str(norm_path))

    marker: dict[str, Any] = {
        "family": family.marker_family,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _sha256(checkpoint),
        "normalization": norm_path.name,
        "normalization_sha256": _sha256(norm_path),
        "output_columns": FULL_COLUMNS,
    }
    if family is BSIMAR:
        config_path = root / f"{stem}_config.npz"
        np.savez(
            config_path,
            input_dim=7,
            target_dim=len(TFF_COLUMNS),
            d_model=8,
            nhead=2,
            num_layers=1,
            dim_feedforward=16,
            dropout=0.0,
            num_tech_codes=vocab,
            ar_target_dim=len(TFF_COLUMNS),
            output_contract="full-terminal",
            target_columns=np.asarray(TFF_COLUMNS),
        )
        marker.update({
            "configuration": config_path.name,
            "configuration_sha256": _sha256(config_path),
            "target_columns": TFF_COLUMNS,
            "ar_target_dim": len(TFF_COLUMNS),
        })
    (root / f"{stem}_best.pt.complete").write_text(json.dumps(marker))
    return checkpoint


@pytest.fixture(params=FAMILIES, ids=lambda family: family.slug)
def family(request: pytest.FixtureRequest) -> FullTerminalFamily:
    return request.param


@pytest.fixture()
def checkpoint(tmp_path: Path, family: FullTerminalFamily) -> Path:
    # Batch-versus-single rounding depends on the sampled network.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(779)
        return _write_checkpoint(tmp_path, family, vocab=3)


def _surface_values(x: torch.Tensor) -> dict[str, torch.Tensor]:
    vd, vg, _vs, vb = (x[:, index] for index in range(4))
    return {
        "i_d": 2.0 * vd + 3.0 * vg + 5.0 * vb + 0.1,
        "i_g": -vd + 4.0 * vg + 2.0 * vb + 0.2,
        "i_b": 0.5 * vd - 2.0 * vg + 6.0 * vb - 0.3,
        "qd": 7e-15 * vd + 2e-15 * vg + 1e-15 * vb,
        "qg": -3e-15 * vd + 8e-15 * vg + 4e-15 * vb,
        "qb": 1e-15 * vd - 5e-15 * vg + 9e-15 * vb,
    }


_DN_SCALE = 1e6


def _dn_encode(value: torch.Tensor) -> torch.Tensor:
    """Inverse of the DirectNet fixture's s*sinh(u/s) output map."""
    return _DN_SCALE * torch.asinh(value / _DN_SCALE)


def _directnet_surfaces(self: object, x: torch.Tensor) -> torch.Tensor:
    del self
    values = _surface_values(x)
    return torch.stack([_dn_encode(values[name]) for name in FULL_COLUMNS], dim=1)


def _bsimar_surfaces(self: object, x: torch.Tensor) -> torch.Tensor:
    del self
    values = _surface_values(x)
    return torch.stack([torch.asinh(values[name]) for name in TFF_COLUMNS], dim=1)


def _bind_linear(device: Any, family: FullTerminalFamily) -> None:
    implementation = (
        _directnet_surfaces if family is DIRECTNET else _bsimar_surfaces
    )
    device._forward_model = MethodType(implementation, device)


def _bind_curved(device: Any, family: FullTerminalFamily) -> None:
    """Bind surfaces whose Jacobian changes with bias (a bilinear term)."""
    def curved(self: object, x: torch.Tensor) -> torch.Tensor:
        del self
        values = _surface_values(x)
        values["i_d"] = values["i_d"] + 4.0 * x[:, 0] * x[:, 1]
        values["qg"] = values["qg"] + 5e-15 * x[:, 1] * x[:, 1]
        if family is DIRECTNET:
            return torch.stack(
                [_dn_encode(values[name]) for name in FULL_COLUMNS], dim=1)
        return torch.stack(
            [torch.asinh(values[name]) for name in TFF_COLUMNS], dim=1)
    device._forward_model = MethodType(curved, device)


def test_full_terminal_families_reconstruct_closed_terminal_stamps(
    family: FullTerminalFamily,
    checkpoint: Path,
) -> None:
    device = family.nmos_type(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0, multiplier=2.0,
    )
    _bind_linear(device, family)

    currents, current_jacobian = device.get_terminal_stamp(VOLTAGES)
    charges, charge_jacobian = device.get_charge_stamp(VOLTAGES)

    assert np.sum(currents) == pytest.approx(0.0, abs=1e-14)
    assert np.sum(charges) == pytest.approx(0.0, abs=1e-28)
    np.testing.assert_allclose(current_jacobian.sum(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(current_jacobian.sum(axis=1), 0.0, atol=1e-14)
    np.testing.assert_allclose(charge_jacobian.sum(axis=0), 0.0, atol=1e-28)
    np.testing.assert_allclose(charge_jacobian.sum(axis=1), 0.0, atol=1e-28)
    np.testing.assert_allclose(
        current_jacobian[0], [4.0, 6.0, -20.0, 10.0], atol=1e-6,
    )
    np.testing.assert_allclose(
        charge_jacobian[1], [-6e-15, 16e-15, -18e-15, 8e-15], atol=1e-20,
    )
    assert _is_mosfet(device)
    assert _full_current_stamp(device) is not None
    assert _full_charge_stamp(device) is not None


@pytest.mark.parametrize("polarity", ("nmos", "pmos"))
def test_scalar_current_sign_does_not_mutate_full_terminal_stamp(
    family: FullTerminalFamily,
    checkpoint: Path,
    polarity: str,
) -> None:
    device_type = family.nmos_type if polarity == "nmos" else family.pmos_type
    device = device_type(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0, multiplier=2.0,
    )
    _bind_linear(device, family)
    currents_before, jacobian_before = device.get_terminal_stamp(VOLTAGES)
    expected = currents_before[0] if polarity == "nmos" else -currents_before[0]

    assert device.calculate_current(VOLTAGES) == pytest.approx(expected)
    currents_after, jacobian_after = device.get_terminal_stamp(VOLTAGES)
    np.testing.assert_array_equal(currents_after, currents_before)
    np.testing.assert_array_equal(jacobian_after, jacobian_before)


@pytest.mark.parametrize("polarity", ("nmos", "pmos"))
def test_instance_multiplier_scales_every_solver_facing_surface(
    family: FullTerminalFamily,
    checkpoint: Path,
    polarity: str,
) -> None:
    device_type = family.nmos_type if polarity == "nmos" else family.pmos_type
    reference = device_type(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    multiplied = device_type(
        "M4", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0, multiplier=4.0,
    )
    _bind_linear(reference, family)
    _bind_linear(multiplied, family)

    reference_current, reference_g = reference.get_terminal_stamp(VOLTAGES)
    multiplied_current, multiplied_g = multiplied.get_terminal_stamp(VOLTAGES)
    reference_charge, reference_c = reference.get_charge_stamp(VOLTAGES)
    multiplied_charge, multiplied_c = multiplied.get_charge_stamp(VOLTAGES)

    np.testing.assert_allclose(multiplied_current, 4.0 * reference_current)
    np.testing.assert_allclose(multiplied_g, 4.0 * reference_g)
    np.testing.assert_allclose(multiplied_charge, 4.0 * reference_charge)
    np.testing.assert_allclose(multiplied_c, 4.0 * reference_c)


def test_batched_vjp_is_off_by_default_and_reads_its_environment_knob(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A floating-point-perturbing change ships disabled (AGENTS.md)."""
    monkeypatch.delenv("PYCIRCUITSIM_NN_BATCHED_VJP", raising=False)
    device = family.nmos_type(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    assert device._batched_vjp is False
    monkeypatch.setenv("PYCIRCUITSIM_NN_BATCHED_VJP", "1")
    enabled = family.nmos_type(
        "M2", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    assert enabled._batched_vjp is True


@pytest.mark.parametrize("caps", (False, True), ids=("dc", "transient"))
def test_batched_vjp_moves_only_the_jacobian_and_only_by_float_noise(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
    caps: bool,
) -> None:
    """V7.7.9 P2: one batched backward pass replaces 3 or 6 sequential ones.

    Stamped currents and charges must stay bit-identical, so every converged
    operating point keeps the same KCL residual and only the Newton path can
    move. The Jacobian may differ only by float32 summation order; a real
    error in the cotangent seeding would swap or zero whole rows.
    """
    devices = []
    for flag in ("0", "1"):
        monkeypatch.setenv("PYCIRCUITSIM_NN_BATCHED_VJP", flag)
        device = family.pmos_type(
            "M1", ["d", "g", "s", "b"], str(checkpoint),
            L=16e-9, NFIN=2.0, vt_code=0, multiplier=2.0,
        )
        if caps:
            device.require_capacitance_jacobians()
        devices.append(device)
    for voltages in (VOLTAGES, {"d": -0.4, "g": 0.6, "s": 0.1, "b": -0.2}):
        sequential, batched = (device._eval(voltages) for device in devices)
        np.testing.assert_array_equal(batched[0], sequential[0])
        np.testing.assert_array_equal(batched[2], sequential[2])
        for index in (1, 3) if caps else (1,):
            scale = max(1.0, float(np.abs(sequential[index]).max()))
            np.testing.assert_allclose(
                batched[index], sequential[index], rtol=0.0,
                atol=1e-5 * scale)
        if not caps:
            assert batched[3] is None and sequential[3] is None


LAGGED_ENV = "PYCIRCUITSIM_NN_LAGGED_JACOBIAN"


def _lagged_device(family: FullTerminalFamily, checkpoint: Path) -> Any:
    device = family.nmos_type(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    device.require_capacitance_jacobians()
    return device


def test_lagged_jacobian_is_off_by_default_and_never_joins_the_limiter(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in, and never combined with the NN limiter (V7.7.9 P5).

    The limiter evaluates clamped trial states; a value cached at one
    could otherwise be stamped with another bias's Jacobian.
    """
    monkeypatch.delenv(LAGGED_ENV, raising=False)
    monkeypatch.delenv("PYCIRCUITSIM_NN_NR_LIMIT", raising=False)
    assert _lagged_device(family, checkpoint)._lag_jacobian is False
    monkeypatch.setenv(LAGGED_ENV, "1")
    assert _lagged_device(family, checkpoint)._lag_jacobian is True
    monkeypatch.setenv("PYCIRCUITSIM_NN_NR_LIMIT", "1")
    assert _lagged_device(family, checkpoint)._lag_jacobian is False


def test_value_only_commit_reproduces_stamped_values_bit_for_bit(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The commit's value-only forward must equal the stamp path exactly.

    Charge history is committed from these values and the next step's
    companion is stamped from a full evaluation; any difference would
    leak a phantom displacement current into every later step.
    """
    monkeypatch.delenv(LAGGED_ENV, raising=False)
    reference = _lagged_device(family, checkpoint)._eval(VOLTAGES)
    monkeypatch.setenv(LAGGED_ENV, "1")
    device = _lagged_device(family, checkpoint)
    charges = device.get_charges(VOLTAGES)
    currents, current_jacobian, cached_charges, charge_jacobian = (
        device._eval_cache)
    assert current_jacobian is None and charge_jacobian is None
    np.testing.assert_array_equal(currents, reference[0])
    np.testing.assert_array_equal(cached_charges, reference[2])
    assert list(charges.values()) == list(reference[2])


def test_lagged_jacobian_serves_one_permitted_stamp_then_is_withdrawn(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact values, last Jacobian, only while the solver permits it."""
    monkeypatch.setenv(LAGGED_ENV, "1")
    device = _lagged_device(family, checkpoint)
    fresh = _lagged_device(family, checkpoint)
    _bind_curved(device, family)
    _bind_curved(fresh, family)
    earlier = {**VOLTAGES, "d": 0.45, "g": 0.6}
    _, jacobian_earlier = device.get_terminal_stamp(earlier)

    # Unpermitted: a values-only cache entry is completed by a fresh eval.
    device.get_charges(VOLTAGES)
    _, jacobian = device.get_terminal_stamp(VOLTAGES)
    np.testing.assert_array_equal(
        jacobian, fresh.get_terminal_stamp(VOLTAGES)[1])
    assert device._jacobian_lagged is False

    # Permitted: exact values at the new bias, the last computed Jacobian.
    # 10 mV is inside the drift bound (17.9 mV at 300.15 K).
    later = {**VOLTAGES, "d": 0.19}
    device.get_charges(later)
    device.permit_lagged_jacobian(True)
    currents, jacobian = device.get_terminal_stamp(later)
    assert device._jacobian_lagged is True
    np.testing.assert_array_equal(jacobian, device._lagged_stamp[1])
    np.testing.assert_array_equal(
        jacobian, fresh.get_terminal_stamp(VOLTAGES)[1])
    assert not np.array_equal(jacobian, fresh.get_terminal_stamp(later)[1])
    np.testing.assert_array_equal(
        currents, fresh.get_terminal_stamp(later)[0])
    assert not np.array_equal(jacobian_earlier, jacobian)

    # Withdrawn: the lagged Jacobian is gone from the cache.
    device.permit_lagged_jacobian(False)
    assert device._jacobian_lagged is False
    np.testing.assert_array_equal(
        device.get_terminal_stamp(later)[1],
        fresh.get_terminal_stamp(later)[1])


def test_lagged_prediction_check_rejects_a_wrong_linearization(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lagged iteration stands only if its stamp predicts the device.

    On linear surfaces any true Jacobian predicts exactly, so the check
    passes; a stamp with a doubled conductance or capacitance must fail.
    """
    monkeypatch.setenv(LAGGED_ENV, "1")
    device = _lagged_device(family, checkpoint)
    _bind_linear(device, family)
    device.get_terminal_stamp({**VOLTAGES, "d": 0.21})
    device.get_charges(VOLTAGES)
    device.permit_lagged_jacobian(True)
    device.get_terminal_stamp(VOLTAGES)
    candidate = {**VOLTAGES, "d": 0.21, "g": 0.29}
    coefficient = 2.0 / 1e-12
    assert device.lagged_prediction_holds(
        candidate, coefficient, 1e-4, 1e-7, 1e-12)
    for index in (1, 3):
        stamp = list(device._lagged_stamp)
        stamp[index] = 2.0 * stamp[index]
        device._lagged_stamp = tuple(stamp)
        assert not device.lagged_prediction_holds(
            candidate, coefficient, 1e-4, 1e-7, 1e-12)
        stamp[index] = 0.5 * stamp[index]
        device._lagged_stamp = tuple(stamp)


def test_lagged_jacobian_is_refreshed_once_the_bias_drifts_past_the_bound(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chain of accepted lagged steps cannot reuse one Jacobian forever.

    The acceptance tolerance scales with the stamped companion, so a stale
    Jacobian from a different operating region (an on device now off) would
    widen its own window. Walking the drain in 5 mV commits, each permitted
    stamp lags only while the drift from the Jacobian's own bias stays
    within ``ln(2)*kT/q``; the first commit past it is evaluated afresh and
    becomes the new anchor. A common-mode shift is not drift.
    """
    monkeypatch.setenv(LAGGED_ENV, "1")
    device = _lagged_device(family, checkpoint)
    fresh = _lagged_device(family, checkpoint)
    _bind_curved(device, family)
    _bind_curved(fresh, family)
    bound = math.log(2.0) * 8.617333262e-5 * device.temperature
    assert 0.0175 < bound < 0.0185

    def commit_then_stamp(voltages: dict[str, float]) -> bool:
        device.get_charges(voltages)
        device.permit_lagged_jacobian(True)
        _, jacobian = device.get_terminal_stamp(voltages)
        lagged = device._jacobian_lagged
        if not lagged:
            np.testing.assert_array_equal(
                jacobian, fresh.get_terminal_stamp(voltages)[1])
        device.permit_lagged_jacobian(False)
        return lagged

    device.get_terminal_stamp(VOLTAGES)
    walk = [commit_then_stamp({**VOLTAGES, "d": VOLTAGES["d"] - 0.005 * k})
            for k in range(1, 9)]
    # 5, 10, 15 mV lag; 20 mV refreshes; then 5, 10, 15 mV from the new
    # anchor lag again and 20 mV refreshes again.
    assert walk == [True, True, True, False, True, True, True, False]
    shifted = {node: value + 0.1 for node, value in VOLTAGES.items()}
    device.get_terminal_stamp(VOLTAGES)
    assert commit_then_stamp(shifted)


BATCHED_DEVICES_ENV = "PYCIRCUITSIM_NN_BATCHED_DEVICES"


def _batch_members(
    family: FullTerminalFamily, checkpoint: Path, batched: bool, caps: bool,
) -> list[Any]:
    """Three devices with distinct nodes, geometry, multiplier and VT code."""
    devices = []
    for index, (nfin, multiplier, code) in enumerate(
            ((2.0, 1.0, 0), (8.0, 2.0, 1), (4.0, 3.0, 0))):
        device = family.nmos_type(
            f"M{index}", [f"{terminal}{index}" for terminal in "dgsb"],
            str(checkpoint), L=16e-9, NFIN=nfin, vt_code=code,
            multiplier=multiplier)
        device._batch_devices = batched
        if caps:
            device.require_capacitance_jacobians()
        devices.append(device)
    return devices


#: One bias per member, on its own nodes; the third has a lifted source.
BATCH_VOLTAGES = {
    "d0": 0.20, "g0": 0.30, "s0": 0.00, "b0": 0.00,
    "d1": 0.70, "g1": 0.10, "s1": 0.00, "b1": -0.20,
    "d2": 0.45, "g2": 0.65, "s2": 0.15, "b2": 0.05,
}


def test_batched_devices_is_off_by_default_and_never_joins_the_limiter(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in (it perturbs values), and off under the NN limiter (V7.7.9 P4).

    The limiter evaluates a clamped bias the prefetch does not know.
    """
    monkeypatch.delenv(BATCHED_DEVICES_ENV, raising=False)
    monkeypatch.delenv("PYCIRCUITSIM_NN_NR_LIMIT", raising=False)
    assert _lagged_device(family, checkpoint)._batch_devices is False
    monkeypatch.setenv(BATCHED_DEVICES_ENV, "1")
    assert _lagged_device(family, checkpoint)._batch_devices is True
    monkeypatch.setenv("PYCIRCUITSIM_NN_NR_LIMIT", "1")
    assert _lagged_device(family, checkpoint)._batch_devices is False


@pytest.mark.parametrize("batched_vjp", (False, True),
                         ids=("sequential_vjp", "batched_vjp"))
@pytest.mark.parametrize("caps", (False, True), ids=("dc", "transient"))
def test_prefetch_runs_one_pass_and_keeps_every_row_with_its_device(
    family: FullTerminalFamily,
    checkpoint: Path,
    caps: bool,
    batched_vjp: bool,
) -> None:
    """Each device reads its own row, denormalized with its own geometry.

    A batch row may differ from the batch-1 path only by float32 summation
    order. A row handed to the wrong device, a mis-seeded backward pass or a
    shared multiplier would still produce a convergent stamp, so every
    member must match its own batch-1 evaluation and no other, with the
    sequential and with the P2 batched backward pass.
    """
    batched = _batch_members(family, checkpoint, True, caps)
    for device in batched:
        device._batched_vjp = batched_vjp
    single = _batch_members(family, checkpoint, False, caps)
    assert prefetch_batched(
        [(device, BATCH_VOLTAGES) for device in batched]) == 1
    for index, device in enumerate(batched):
        assert device._cache_answers(device._cache_key(BATCH_VOLTAGES), True)
        got = device._eval(BATCH_VOLTAGES)
        want = single[index]._eval(BATCH_VOLTAGES)
        for k in range(4):
            if want[k] is None:
                assert got[k] is None
                continue
            np.testing.assert_allclose(
                got[k], want[k], rtol=0.0,
                atol=1e-5 * max(float(np.abs(want[k]).max()), 1e-30))
        own = np.abs(got[1] - want[1]).max()
        for other in single[:index] + single[index + 1:]:
            assert own < np.abs(got[1] - other._eval(BATCH_VOLTAGES)[1]).max()


def test_prefetch_leaves_singletons_support_failures_and_lags_to_eval(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the device's own ``_eval`` must still decide stays there.

    A singleton keeps the bit-identical batch-1 path; a member outside
    certified support is not evaluated, so its own stamp raises with its own
    message; a permitted lagged stamp is not replaced by a fresh evaluation.
    """
    first, second, third = _batch_members(family, checkpoint, True, True)
    assert prefetch_batched([(first, BATCH_VOLTAGES)]) == 0
    assert first._eval_cache is None

    outside = {**BATCH_VOLTAGES, "d1": 2.0}
    assert prefetch_batched(
        [(device, outside) for device in (first, second, third)]) == 1
    assert second._eval_cache is None
    with pytest.raises(ValueError, match="certified support"):
        second.get_terminal_stamp(outside)

    monkeypatch.setenv(LAGGED_ENV, "1")
    lagged = _batch_members(family, checkpoint, True, True)
    for device in lagged:
        device.get_terminal_stamp(BATCH_VOLTAGES)
    moved = {**BATCH_VOLTAGES, "d0": 0.205, "d1": 0.30, "d2": 0.30}
    for device in lagged:
        device.get_charges(moved)
        device.permit_lagged_jacobian(True)
    # Member 0 moved 5 mV and may lag; members 1 and 2 drifted past the
    # bound and need fresh Jacobians, which they get from one batch of two.
    assert prefetch_batched([(device, moved) for device in lagged]) == 1
    lagged[0].get_terminal_stamp(moved)
    assert lagged[0]._jacobian_lagged
    for device in lagged[1:]:
        device.get_terminal_stamp(moved)
        assert not device._jacobian_lagged


def test_value_only_batches_keep_lag_state_and_committed_charges(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P4 with P5: a value-only batch is a commit; a refresh keeps its values.

    A value-only batch must store no Jacobian and leave the last Jacobians
    alone, so the next permitted stamp still lags. A device whose lag is
    refused is refreshed in a batch of different composition; it must keep
    the committed values at that bias, or the step would stamp charges that
    differ from the committed history in float32.
    """
    monkeypatch.setenv(LAGGED_ENV, "1")
    devices = _batch_members(family, checkpoint, True, True)
    for device in devices:
        device.get_terminal_stamp(BATCH_VOLTAGES)
    anchors = [device._last_jacobian_key for device in devices]
    moved = {**BATCH_VOLTAGES, "d0": 0.205, "d1": 0.30, "d2": 0.30}
    assert prefetch_batched(
        [(device, moved) for device in devices], jacobian=False) == 1
    committed = []
    for device, anchor in zip(devices, anchors):
        currents, current_jacobian, charges, charge_jacobian = (
            device._eval_cache)
        assert current_jacobian is None and charge_jacobian is None
        assert device._last_jacobian_key == anchor
        committed.append((currents.copy(), charges.copy()))
        device.get_charges(moved)  # the commit reads the cached values
        device.permit_lagged_jacobian(True)
    assert prefetch_batched([(device, moved) for device in devices]) == 1
    lagged = devices[0].get_terminal_stamp(moved)
    assert devices[0]._jacobian_lagged
    np.testing.assert_array_equal(lagged[0], committed[0][0])
    for device, (currents, charges) in zip(devices[1:], committed[1:]):
        stamped_currents, _ = device.get_terminal_stamp(moved)
        stamped_charges, _ = device.get_charge_stamp(moved)
        assert not device._jacobian_lagged
        np.testing.assert_array_equal(stamped_currents, currents)
        np.testing.assert_array_equal(stamped_charges, charges)
        assert device._last_jacobian_key == device._cache_key(moved)


BYPASS_ENV = "PYCIRCUITSIM_NN_DEVICE_BYPASS"
#: The transient solver's (RELTOL, VNTOL, ABSTOL) bypass permission.
BYPASS_TOLERANCES = (1e-4, 1e-7, 1e-12)


def _bypass_device(
    family: FullTerminalFamily, checkpoint: Path,
) -> tuple[Any, list[int]]:
    """A bypass device on curved surfaces, with a forward-pass counter."""
    device = _lagged_device(family, checkpoint)
    assert device._bypass
    _bind_curved(device, family)
    forward, calls = device._forward_model, []

    def counted(x: torch.Tensor, *args: Any) -> torch.Tensor:
        calls.append(int(x.shape[0]))
        return forward(x, *args)

    device._forward_model = counted
    return device, calls


def test_device_bypass_is_off_by_default_and_never_joins_the_limiter(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opt-in (it replaces model values), and off under the NN limiter.

    The limiter evaluates a clamped bias the window test does not know.
    """
    monkeypatch.delenv(BYPASS_ENV, raising=False)
    monkeypatch.delenv("PYCIRCUITSIM_NN_NR_LIMIT", raising=False)
    assert _lagged_device(family, checkpoint)._bypass is False
    monkeypatch.setenv(BYPASS_ENV, "1")
    assert _lagged_device(family, checkpoint)._bypass is True
    monkeypatch.setenv("PYCIRCUITSIM_NN_NR_LIMIT", "1")
    assert _lagged_device(family, checkpoint)._bypass is False


def test_bypass_answers_inside_the_window_with_the_anchor_tangent_plane(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In the window: no forward, exactly ``i0 + G0 dV``; outside: the model.

    Stamped at the new bias, that answer is the companion linearized about
    the anchor, so committed and stamped values agree. A drift measured
    step by step instead of from the anchor could walk the tangent plane
    anywhere, and a missing permission would leak bypass into DC or AC.
    """
    monkeypatch.setenv(BYPASS_ENV, "1")
    device, calls = _bypass_device(family, checkpoint)
    fresh = _lagged_device(family, checkpoint)
    _bind_curved(fresh, family)
    anchor = device._eval(VOLTAGES)
    inside = {**VOLTAGES, "d": VOLTAGES["d"] + 1e-5}  # Vds window 15.1 uV

    # Unpermitted, an in-window bias is a forward pass.
    device._eval(inside)
    assert len(calls) == 2
    device._eval(VOLTAGES)  # re-anchor
    device.permit_bypass(BYPASS_TOLERANCES)
    got = device._eval(inside)
    assert len(calls) == 3 and device._bypass_key is not None
    delta = np.asarray(device._cache_key(inside)) - np.asarray(
        device._cache_key(VOLTAGES))
    np.testing.assert_array_equal(got[0], anchor[0] + anchor[1] @ delta)
    np.testing.assert_array_equal(got[2], anchor[2] + anchor[3] @ delta)
    assert got[1] is device._bypass_anchor[2]
    assert got[3] is device._bypass_anchor[4]
    assert not np.array_equal(got[1], fresh._eval(inside)[1])

    # A second in-window step is measured from the anchor, not from the
    # last answer: 10 + 10 uV leaves the 15.1 uV window and is evaluated.
    further = {**VOLTAGES, "d": VOLTAGES["d"] + 2e-5}
    got = device._eval(further)
    assert len(calls) == 4 and device._bypass_key is None
    for index in range(4):
        np.testing.assert_array_equal(got[index], fresh._eval(further)[index])
    assert device._bypass_anchor[0] == device._cache_key(further)


def test_bypass_refuses_a_large_predicted_current_change(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SPICE's current test: in the voltage window is not enough.

    A device whose current is near zero while its conductance is not would
    change by more than ``reltol*|i| + abstol``; it must be evaluated.
    """
    monkeypatch.setenv(BYPASS_ENV, "1")
    device, calls = _bypass_device(family, checkpoint)
    device._eval(VOLTAGES)
    device.permit_bypass(BYPASS_TOLERANCES)
    inside = {**VOLTAGES, "d": VOLTAGES["d"] + 1e-5}
    key = device._cache_key(inside)
    assert device._bypass_answer(key) is not None
    anchor = list(device._bypass_anchor)
    anchor[1] = np.zeros_like(anchor[1])
    device._bypass_anchor = tuple(anchor)
    assert device._bypass_answer(key) is None
    device._eval(inside)
    assert len(calls) == 2


def test_bypass_keeps_cached_values_and_is_dropped_when_withdrawn(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A surrogate never replaces model values and never outlives the march.

    Values cached at a bias (a value-only commit) are what the step's
    charge history holds, so a stamp there must not swap them for a tangent
    plane. Withdrawing the permission drops a surrogate from the cache:
    AC reads the Jacobian directly and must see the model.
    """
    monkeypatch.setenv(BYPASS_ENV, "1")
    monkeypatch.setenv(LAGGED_ENV, "1")
    device, calls = _bypass_device(family, checkpoint)
    fresh = _lagged_device(family, checkpoint)
    _bind_curved(fresh, family)
    device._eval(VOLTAGES)
    inside = {**VOLTAGES, "d": VOLTAGES["d"] + 1e-5}
    committed = device._values(inside)  # value-only, before any permission
    assert committed[1] is None and len(calls) == 2
    device.permit_bypass(BYPASS_TOLERANCES)
    stamped = device._eval(inside)
    assert len(calls) == 3 and device._bypass_key is None
    np.testing.assert_array_equal(stamped[0], committed[0])
    np.testing.assert_array_equal(stamped[2], committed[2])

    device._eval(VOLTAGES)
    other = {**VOLTAGES, "g": VOLTAGES["g"] + 1e-5}
    surrogate = device._eval(other)
    assert device._bypass_key == device._cache_key(other)
    device.permit_bypass(None)
    assert device._eval_cache is None and device._bypass_key is None
    model = device._eval(other)
    assert not np.array_equal(model[1], surrogate[1])
    np.testing.assert_array_equal(model[1], fresh._eval(other)[1])


def test_lagged_prediction_read_reaches_the_network_under_bypass(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P5 with bypass: the acceptance test reads the model, not a surrogate.

    Answered by bypass, it would compare two linearizations and pass for
    any stamp; the permission must also survive the read.
    """
    monkeypatch.setenv(BYPASS_ENV, "1")
    monkeypatch.setenv(LAGGED_ENV, "1")
    device, calls = _bypass_device(family, checkpoint)
    device._eval({**VOLTAGES, "d": 0.21})
    device._values(VOLTAGES)
    device.permit_lagged_jacobian(True)
    device.permit_bypass(BYPASS_TOLERANCES)
    device.get_terminal_stamp(VOLTAGES)
    assert device._jacobian_lagged and len(calls) == 2
    candidate = {**VOLTAGES, "d": 0.21 + 1e-5}
    assert device._bypass_answer(device._cache_key(candidate)) is not None
    device.lagged_prediction_holds(candidate, 2e12, *BYPASS_TOLERANCES)
    assert len(calls) == 3 and device._bypass_key is None
    assert device._bypass_tolerances == BYPASS_TOLERANCES


def test_unknown_embedding_is_reserved_for_training_dropout(
    family: FullTerminalFamily, checkpoint: Path,
) -> None:
    with pytest.raises(ValueError, match="reserved for UNKNOWN"):
        family.nmos_type("M1", list("dgsb"), str(checkpoint),
                         L=16e-9, NFIN=2.0, vt_code=2)


def test_full_terminal_families_reject_outside_certified_support(
    family: FullTerminalFamily,
    checkpoint: Path,
) -> None:
    device = family.nmos_type(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    with pytest.raises(ValueError, match="certified support"):
        device.get_terminal_stamp({**VOLTAGES, "d": 2.0})


def test_full_terminal_devices_share_one_verified_artifact_load(
    family: FullTerminalFamily,
    checkpoint: Path,
) -> None:
    first = family.nmos_type(
        "M1", ["d1", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    second = family.nmos_type(
        "M2", ["d2", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=4.0, vt_code=0,
    )
    assert first._nn_model is second._nn_model
    assert first._norm_stats is second._norm_stats


CHECKSUM_CASES = tuple(
    (family, artifact)
    for family in FAMILIES
    for artifact in family.checksum_artifacts
)


@pytest.mark.parametrize(
    ("family", "artifact"),
    CHECKSUM_CASES,
    ids=lambda value: value.slug if isinstance(value, FullTerminalFamily) else value,
)
def test_full_terminal_families_reject_artifact_checksum_mutation(
    tmp_path: Path,
    family: FullTerminalFamily,
    artifact: str,
) -> None:
    checkpoint = _write_checkpoint(tmp_path, family, "bad")
    target = tmp_path / f"bad_{artifact}"
    target.write_bytes(target.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        family.nmos_type(
            "Mbad", ["d", "g", "s", "b"], str(checkpoint),
            L=16e-9, NFIN=2.0, vt_code=0,
        )


def test_full_terminal_level_is_the_default_family_selector(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pycircuitsim.parser._resolve_nn_checkpoint",
        lambda **_kwargs: (str(checkpoint), 0),
    )
    parser = Parser()
    parser.parse_line(
        f".model full NMOS (LEVEL={family.level} TECH=tsmc5 VT=svt)"
    )
    parser.parse_line("M1 d g s b full L=16n NFIN=2 m=3")
    device = parser.circuit.components[-1]
    assert isinstance(device, family.nmos_type)
    assert device.m == 3.0

    asserted = Parser()
    asserted.parse_line(
        f".model asserted NMOS (LEVEL={family.level} "
        f"FAMILY={family.family_parameter} TECH=tsmc5 VT=svt)"
    )
    asserted.parse_line("M2 d g s b asserted L=16n NFIN=2")
    assert isinstance(asserted.circuit.components[-1], family.nmos_type)

    wrong_family = Parser()
    other_family = (
        "bsimar" if family is DIRECTNET else "directnet"
    )
    wrong_family.parse_line(
        f".model bad NMOS (LEVEL={family.level} FAMILY={other_family} "
        "TECH=tsmc5 VT=svt)"
    )
    with pytest.raises(ValueError, match=f"FAMILY={family.family_parameter}"):
        wrong_family.parse_line("M3 d g s b bad L=16n NFIN=2")


@pytest.mark.parametrize("level", (73, 74))
def test_retired_reduced_levels_are_rejected(level: int) -> None:
    parser = Parser()
    parser.parse_line(
        f".model retired NMOS (LEVEL={level} TECH=tsmc5 VT=svt)"
    )
    with pytest.raises(ValueError, match="Unsupported MOSFET LEVEL"):
        parser.parse_line("M1 d g s b retired L=16n NFIN=2")


def test_full_terminal_family_requires_completion_marker(
    family: FullTerminalFamily,
    checkpoint: Path,
) -> None:
    checkpoint.with_suffix(".pt.complete").unlink()
    with pytest.raises(FileNotFoundError, match="completion marker"):
        family.nmos_type(
            "Mbad", ["d", "g", "s", "b"], str(checkpoint),
            L=16e-9, NFIN=2.0, vt_code=0,
        )


@pytest.mark.parametrize(("level", "tag"), ((75, "dnf"), (76, "tff")))
def test_automatic_resolution_skips_incomplete_larger_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    level: int,
    tag: str,
) -> None:
    import neural_network.config as nn_config

    monkeypatch.setattr(nn_config, "CHECKPOINT_DIR", tmp_path)
    for name in (
        f"PYCIRCUITSIM_NN_CHECKPOINT_{tag.upper()}_NMOS",
        "PYCIRCUITSIM_NN_CHECKPOINT_NMOS",
        "PYCIRCUITSIM_NN_CHECKPOINT_OVERRIDE",
    ):
        monkeypatch.delenv(name, raising=False)
    large = tmp_path / f"tsmc5_{tag}_large_nmos_best.pt"
    large.touch()
    medium_stem = tmp_path / f"tsmc5_{tag}_medium_nmos"
    medium_model = medium_stem.with_name(medium_stem.name + "_best.pt")
    medium_model.touch()
    medium_stem.with_name(medium_stem.name + "_norm.npz").touch()
    medium_model.with_name(medium_model.name + ".complete").touch()
    if level == 76:
        medium_stem.with_name(medium_stem.name + "_config.npz").touch()

    path, _code, _name, _scope = _resolve_nn_checkpoint_uncached(
        level=level,
        device_key="nmos",
        tech_key="tsmc5",
        vt_key="svt",
        explicit_path=None,
    )

    assert Path(path) == medium_model


@pytest.mark.parametrize(("level", "tag"), ((75, "dnf"), (76, "tff")))
def test_resolved_stem_decides_the_variant_vocabulary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    level: int,
    tag: str,
) -> None:
    """A per-tech stem must map ``(tech, VT)`` through its local vocabulary.

    AGENTS.md: per-technology models carry a local embedding vocabulary, so
    the parser maps ``(scope, tech, variant)`` through ``local_variant_code``.
    TSMC5 cannot witness this — its local codes equal its registry codes — so
    this uses TSMC7, where ``svt`` is 0 locally and not 0 in the registry.  A
    resolver that lost the scope would index the wrong embedding row and run,
    so every path that cannot name a scope must raise instead.
    """
    import neural_network.config as nn_config

    monkeypatch.setattr(nn_config, "CHECKPOINT_DIR", tmp_path)
    for name in (
        f"PYCIRCUITSIM_NN_CHECKPOINT_{tag.upper()}_NMOS",
        "PYCIRCUITSIM_NN_CHECKPOINT_NMOS",
        "PYCIRCUITSIM_NN_CHECKPOINT_OVERRIDE",
    ):
        monkeypatch.delenv(name, raising=False)

    def complete_bundle(stem: str) -> Path:
        model = tmp_path / f"{stem}_best.pt"
        model.touch()
        (tmp_path / f"{stem}_norm.npz").touch()
        model.with_name(model.name + ".complete").touch()
        if level == 76:
            (tmp_path / f"{stem}_config.npz").touch()
        return model

    def resolve(tech: str = "tsmc7", explicit: str | None = None,
                vt: str = "svt", device: str = "nmos") -> tuple:
        return _resolve_nn_checkpoint_uncached(
            level=level, device_key=device, tech_key=tech, vt_key=vt,
            explicit_path=explicit,
        )

    registry_code = nn_config.tech_variant_to_code("tsmc7", "svt")
    local_code = nn_config.LOCAL_VARIANT_CODES["tsmc7"][("tsmc7", "svt")]
    assert local_code == 0 and registry_code != local_code

    with pytest.raises(FileNotFoundError, match=f"tsmc7_{tag}_large_nmos"):
        resolve()
    # Unknown inputs name what is supported instead of using the UNKNOWN row.
    with pytest.raises(ValueError, match=r"Unknown technology 'asap7'.*tsmc7 \(svt, lvt, ulvt\)"):
        resolve("asap7")
    with pytest.raises(ValueError, match=r"Unknown VT variant 'bogus' for tsmc7; supported: svt, lvt, ulvt"):
        resolve(vt="bogus")
    with pytest.raises(ValueError, match=r"Unknown device type 'nfet'; supported device types: nmos, pmos"):
        resolve(device="nfet")
    opposite = complete_bundle(f"tsmc7_{tag}_large_pmos")
    with pytest.raises(ValueError, match="opposite polarity"):
        resolve(explicit=str(opposite))
    other_tech = complete_bundle(f"tsmc5_{tag}_large_nmos")
    with pytest.raises(ValueError, match="TECH=tsmc7 cannot use a tsmc5 model"):
        resolve(explicit=str(other_tech))
    unnamed = complete_bundle(f"custom_{tag}_large_nmos")
    with pytest.raises(ValueError, match="does not name its technology"):
        resolve(explicit=str(unnamed))

    per_tech = complete_bundle(f"tsmc7_{tag}_small_nmos")
    path, code, _name, scope = resolve()
    assert (Path(path), scope, code) == (per_tech, "tsmc7", local_code)


def test_netlist_temperature_rebinds_both_full_terminal_families(
    family: FullTerminalFamily,
    checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pycircuitsim.parser._resolve_nn_checkpoint",
        lambda **_kwargs: (str(checkpoint), 0),
    )
    parser = Parser()
    parser.parse_line(".temp 125")
    parser.parse_line(
        f".model full NMOS (LEVEL={family.level} TECH=tsmc5 VT=svt)"
    )
    parser.parse_line("M1 d g s b full L=16n NFIN=2")
    device = parser.circuit.components[-1]
    assert device.temperature == 398.15

    device._cache_voltages = (0.1, 0.2, 0.0, 0.0)
    device._eval_cache = (np.ones(4), np.ones((4, 4)))
    parser.parse_line(".temp -25")
    assert device.temperature == 248.15
    assert device._cache_voltages is None
    assert device._eval_cache is None


def test_directnet_charge_jacobians_are_lazy_and_self_healing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _write_checkpoint(tmp_path, DIRECTNET)
    device = NMOS_DNF(
        "M1", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    _bind_linear(device, DIRECTNET)
    original_grad = torch.autograd.grad
    grad_calls = 0

    def _counted_grad(*args: object, **kwargs: object) -> object:
        nonlocal grad_calls
        grad_calls += 1
        return original_grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", _counted_grad)
    device.get_terminal_stamp(VOLTAGES)
    assert grad_calls == 3
    device.get_charge_stamp(VOLTAGES)
    assert grad_calls == 9
    device.get_charge_stamp(VOLTAGES)
    assert grad_calls == 9

    second = NMOS_DNF(
        "M2", ["d", "g", "s", "b"], str(checkpoint),
        L=16e-9, NFIN=2.0, vt_code=0,
    )
    _bind_linear(second, DIRECTNET)
    circuit = Circuit()
    circuit.add_component(second)
    _require_nn_caps(circuit)
    second.get_terminal_stamp(VOLTAGES)
    assert grad_calls == 15


def test_transformer_defaults_to_the_six_surface_contract() -> None:
    model = TransformerEncoderModel(
        d_model=8,
        nhead=2,
        num_layers=1,
        dim_feedforward=16,
        dropout=0.0,
        num_tech_codes=2,
    )
    inputs = torch.zeros((2, 7))
    codes = torch.zeros(2, dtype=torch.long)
    assert model(inputs, vt_codes=codes).shape == (2, 6)
    assert model(inputs, torch.zeros((2, 6)), vt_codes=codes).shape == (2, 6)


@pytest.mark.parametrize("current", ("i_d", "i_g", "i_b"))
def test_ar_cache_gate_detects_current_gradient_only_corruption(
    monkeypatch: pytest.MonkeyPatch,
    current: str,
) -> None:
    """Unchanged values and charges cannot excuse a wrong DC Jacobian."""
    from tests.perf import verify_ar_cache as gate

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(770)
        model = TransformerEncoderModel(
            d_model=8, nhead=2, num_layers=1, dim_feedforward=16,
            dropout=0.0, num_tech_codes=2,
        ).eval()
    monkeypatch.setattr(gate, "STEMS", ["test"])
    monkeypatch.setattr(gate, "_load", lambda _stem: (model, 2))
    assert all(ok for _label, ok, _detail in gate.level1())
    forward = model.forward

    def corrupt_current_gradient(
        x: torch.Tensor,
        vt_codes: torch.Tensor,
    ) -> torch.Tensor:
        output = forward(x, vt_codes=vt_codes)
        if gate.transformer_mod._AR_CACHE:
            selector = output.new_zeros(output.shape[1])
            selector[TFF_COLUMNS.index(current)] = 1.0
            output = output + (x[:, :1] - x[:, :1].detach()) * selector
        return output

    monkeypatch.setattr(model, "forward", corrupt_current_gradient)
    assert not gate.level1()[0][1], f"missed the {current} Jacobian mutation"


@pytest.fixture()
def ensemble_source(tmp_path: Path) -> Path:
    """Two polarities with distinct weights and a common transform per device."""
    source = tmp_path / "source"
    source.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(782)
        for polarity in ("nmos", "pmos"):
            for size in DirectNetEnsemble.SIZES:
                stem = f"tsmc5_dnf_{size}_{polarity}"
                checkpoint = _write_checkpoint(source, DIRECTNET, stem, vocab=5)
                marker = Path(f"{checkpoint}.complete")
                # Center Kelvin inputs and use a nonlinear output range to
                # distinguish the asinh mean from a physical-space mean.
                norm = source / f"{stem}_norm.npz"
                stats = NormStats.load(str(norm))
                stats.input_mean[6] = 300.15
                stats.output_std[:] = 1.
                stats.asinh_scale[:] = 1.
                stats.save(str(norm))
                data = f"tsmc5_dnf_{polarity}.npz"
                marker.write_text(json.dumps({
                    **json.loads(marker.read_text()), "normalization_sha256": _sha256(norm),
                    "dataset": data, "dataset_sha256": "a" * 64,
                    "dataset_completion_marker": data + ".complete",
                    "dataset_completion_marker_sha256": "b" * 64,
                    "dataset_source_commit": "c" * 40,
                }))
    return source


@pytest.mark.parametrize(("polarity", "kind"), [("nmos", NMOS_DNF), ("pmos", PMOS_DNF)])
def test_ensemble_differentiates_the_combined_six_surfaces(
    ensemble_source: Path, tmp_path: Path, polarity: str, kind: type,
) -> None:
    """Compare both stamps to independent differentiation of the member mean."""
    pack(ensemble_source, tmp_path, "tsmc5")
    bundle = tmp_path / f"tsmc5_dnf_ensemble_{polarity}_best.pt"
    device = kind("M1", list("dgsb"), str(bundle), L=16e-9, NFIN=2, vt_code=1)
    nets = [
        kind._artifact_loader(ensemble_source / f"tsmc5_dnf_{size}_{polarity}_best.pt")[0]
        for size in ("medium", "large", "xl")
    ]

    def physical(v: torch.Tensor) -> torch.Tensor:
        relative = v - v[2]
        x = torch.cat([relative, v.new_tensor([1., 16e-9, 0.])]).float()[None, :]
        y = sum(weight * net(x, torch.tensor([1]))
                for weight, net in zip((0.25, 0.5, 0.25), nets))
        independent = torch.sinh(y.double().reshape(2, 3))
        return torch.stack([independent[:, 0], independent[:, 1],
                            -independent.sum(dim=1), independent[:, 2]], dim=1)

    bias = torch.tensor([VOLTAGES[n] for n in "dgsb"], dtype=torch.float64)
    values = physical(bias).detach().numpy()
    jacobians = torch.autograd.functional.jacobian(physical, bias).numpy()
    current = device.get_terminal_stamp(VOLTAGES)
    assert device._eval_cache[3] is None
    charge = device.get_charge_stamp(VOLTAGES)
    for i, (value, matrix) in enumerate((current, charge)):
        np.testing.assert_allclose(value, values[i], atol=1e-7)
        np.testing.assert_allclose(matrix, jacobians[i], atol=1e-6)
        np.testing.assert_allclose(matrix.sum(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(matrix.sum(axis=1), 0, atol=1e-12)
    with pytest.raises(ValueError, match="certified support"):
        device.get_terminal_stamp({**VOLTAGES, "d": 2.0})


@pytest.mark.parametrize("mismatch", ["dataset", "transform", "weights"])
def test_ensemble_cannot_average_incompatible_bundles(
    ensemble_source: Path, tmp_path: Path, mismatch: str,
) -> None:
    path = ensemble_source / "tsmc5_dnf_xl_nmos_best.pt"
    marker = Path(f"{path}.complete")
    metadata = json.loads(marker.read_text())
    if mismatch == "dataset":
        metadata["dataset_sha256"] = "e" * 64
    elif mismatch == "transform":
        norm = ensemble_source / metadata["normalization"]
        stats = NormStats.load(str(norm))
        stats.input_mean[0] += 0.2
        stats.save(str(norm))
        metadata["normalization_sha256"] = _sha256(norm)
    else:
        path.write_bytes(b"corrupted member")
    marker.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="mismatch"):
        pack(ensemble_source, tmp_path, "tsmc5")
    assert not list(tmp_path.glob("*.complete"))


def test_ensemble_refuses_wrong_member_identity(
    ensemble_source: Path, tmp_path: Path,
) -> None:
    pack(ensemble_source, tmp_path, "tsmc5")
    checkpoint = tmp_path / "tsmc5_dnf_ensemble_nmos_best.pt"
    marker = Path(f"{checkpoint}.complete")
    metadata = json.loads(marker.read_text())
    members = metadata["members"]
    members["tsmc5_dnf_xl_pmos_best.pt"] = members.pop("tsmc5_dnf_xl_nmos_best.pt")
    marker.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Invalid DirectNet ensemble"):
        NMOS_DNF._artifact_loader(checkpoint)
