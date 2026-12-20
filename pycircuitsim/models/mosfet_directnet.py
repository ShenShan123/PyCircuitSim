"""Full-terminal DirectNet compact model (LEVEL=75).

This family learns three independent solver-positive terminal currents
(``i_d``, ``i_g``, ``i_b``) and three independent terminal charges
(``qd``, ``qg``, ``qb``).  Source values follow from closure.  The source
Jacobian column follows from voltage-translation invariance and the source
row follows from KCL, yielding full 4x4 current and charge stamps.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from pycircuitsim.models.base import Component


PROJECT_ROOT = Path(__file__).parent.parent.parent
_NN_PARENT = PROJECT_ROOT / "external_compact_models"
if str(_NN_PARENT) not in sys.path:
    sys.path.insert(0, str(_NN_PARENT))

from neural_network.data.contracts import (  # noqa: E402
    FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
    TRAINED_TEMPERATURES_K,
)
from neural_network.data.normalize import NormStats  # noqa: E402
from neural_network.models.direct_net import DirectNet, DirectNetEnsemble  # noqa: E402


_OUTPUT_COLUMNS = tuple(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
#: V7.7.6 opt-in NN-side Newton limiting (see ``nr_limit_voltages``). It
#: perturbs floating-point results, so it stays off until a full re-gate
#: clears it.
NR_LIMIT_ENV = "PYCIRCUITSIM_NN_NR_LIMIT"
#: V7.7.9 opt-in batched Jacobian: one vectorized backward pass instead of
#: one per differentiated surface. Values stay bit-identical; Jacobians
#: change in float32 rounding, so it stays off until a full re-gate.
BATCHED_VJP_ENV = "PYCIRCUITSIM_NN_BATCHED_VJP"
#: V7.7.9 opt-in lagged Jacobian (plan P5): value consumers (the transient
#: commit) skip the backward passes, and the next step's first Newton
#: iteration reuses the device's last computed Jacobian. It changes the
#: Newton path, so it stays off until a full re-gate.
LAGGED_JACOBIAN_ENV = "PYCIRCUITSIM_NN_LAGGED_JACOBIAN"
#: V7.7.9 opt-in batched device evaluation (plan P4): the solver hands every
#: NN device's bias to ``prefetch_batched`` before it stamps, and devices
#: sharing a checkpoint run one forward and backward pass together. A batch
#: row differs from a batch-1 evaluation in float32 rounding, values
#: included, so it stays off until a full re-gate.
BATCHED_DEVICES_ENV = "PYCIRCUITSIM_NN_BATCHED_DEVICES"
#: V7.7.9 opt-in transient device bypass (plan P5, second technique): while
#: the transient solver permits it, a device whose source-relative inputs
#: all lie inside the SPICE voltage window of its last full evaluation
#: answers with that evaluation's tangent plane instead of a forward pass.
#: It replaces model values, so it stays off until a full re-gate.
DEVICE_BYPASS_ENV = "PYCIRCUITSIM_NN_DEVICE_BYPASS"
#: Drift bound for a lagged Jacobian, as a companion factor.
#: ``lagged_prediction_holds`` scales its tolerance by the stamped (stale)
#: companion, so an unbounded stale Jacobian could widen its own acceptance
#: window. Each source-relative input may drift at most ``ln(factor)*kT/q``
#: from the Jacobian's bias. For an ideal subthreshold device
#: (``exp(dV/(n*Vt))``, ``n >= 1``) one drifting input then moves the
#: conductance by at most this factor, Vgs and Vds together by its square.
#: That is a device-physics heuristic, not a bound on an NN surface.
LAG_COMPANION_FACTOR = 2.0
_BOLTZMANN_OVER_Q = 8.617333262e-5  # V/K
#: (terminal index in ``nodes``, source-relative input index) per voltage pair.
_VOLTAGE_INPUTS = ((0, 0), (1, 1), (3, 3))
#: Input columns of (Vds, Vgs, Vbs): the Jacobian columns the solver needs.
_VOLTAGE_COLUMNS = np.asarray(
    [index for _, index in _VOLTAGE_INPUTS], dtype=np.intp)
#: Differentiated surfaces: currents (always), then charges (caps only).
_JACOBIAN_SURFACES = ("i_d", "i_g", "i_b", "qd", "qg", "qb")
_ArtifactBundle = Tuple[torch.nn.Module, NormStats, int, Tuple[str, ...]]
_ARTIFACT_CACHE: Dict[
    Tuple[Tuple[str, int, int], Tuple[str, int, int], Tuple[str, int, int]],
    _ArtifactBundle,
] = {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for block in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_key(path: Path) -> Tuple[str, int, int]:
    stat = path.stat()
    return (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))


def _load_artifacts(
    checkpoint: Path,
) -> _ArtifactBundle:
    """Verify and load one immutable full-terminal artifact bundle."""
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Full-terminal DirectNet checkpoint not found: {checkpoint}")
    marker = Path(f"{checkpoint}.complete")
    if not marker.exists():
        raise FileNotFoundError(
            f"Full-terminal DirectNet completion marker not found: {marker}")
    norm_path = checkpoint.parent / (
        checkpoint.stem.replace("_best", "_norm") + ".npz")
    if not norm_path.exists():
        raise FileNotFoundError(
            f"Full-terminal DirectNet norm artifact not found: {norm_path}")

    cache_key = (
        _artifact_key(checkpoint), _artifact_key(norm_path),
        _artifact_key(marker),
    )
    cached = _ARTIFACT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        marker_data = json.loads(marker.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid completion marker: {marker}") from exc
    if not isinstance(marker_data, dict):
        raise ValueError(f"Invalid completion marker schema: {marker}")
    if marker_data.get("family") != "directnet-full":
        raise ValueError(
            f"Completion marker {marker} is not family=directnet-full")
    if marker_data.get("checkpoint") != checkpoint.name:
        raise ValueError(
            f"Completion marker {marker} names a different checkpoint")
    checkpoint_sha256 = marker_data.get("checkpoint_sha256")
    if (not isinstance(checkpoint_sha256, str)
            or _sha256(checkpoint) != checkpoint_sha256):
        raise ValueError(
            f"Completion marker checkpoint SHA-256 mismatch: {checkpoint}")
    if marker_data.get("normalization") != norm_path.name:
        raise ValueError(
            f"Completion marker {marker} names a different normalization")
    normalization_sha256 = marker_data.get("normalization_sha256")
    if (not isinstance(normalization_sha256, str)
            or _sha256(norm_path) != normalization_sha256):
        raise ValueError(
            f"Completion marker normalization SHA-256 mismatch: {norm_path}")
    if tuple(marker_data.get("output_columns") or ()) != _OUTPUT_COLUMNS:
        raise ValueError(
            f"Completion marker output columns must be "
            f"{list(_OUTPUT_COLUMNS)}")

    norm_stats = NormStats.load(str(norm_path))
    if tuple(norm_stats.output_columns or ()) != _OUTPUT_COLUMNS:
        raise ValueError(
            "Full-terminal DirectNet norm output columns must be "
            f"{list(_OUTPUT_COLUMNS)}")
    if norm_stats.mode != "asinh":
        raise ValueError(
            f"Unsupported normalization mode {norm_stats.mode!r}")

    state = torch.load(str(checkpoint), weights_only=True, map_location="cpu")
    if "ensemble" in marker_data or isinstance(state, list):
        expected = {
            checkpoint.name.replace("_dnf_ensemble_", f"_dnf_{size}_")
            for size in DirectNetEnsemble.SIZES
        }
        members = marker_data.get("members")
        if (marker_data.get("ensemble") != DirectNetEnsemble.METHOD
                or not isinstance(state, list) or not isinstance(members, dict)
                or len(expected) != len(DirectNetEnsemble.SIZES)
                or set(members) != expected):
            raise ValueError(f"Invalid DirectNet ensemble: {checkpoint}")
        model = DirectNetEnsemble([_direct_net(member, checkpoint) for member in state])
    else:
        model = _direct_net(state, checkpoint)
    model.eval()
    loaded = (model, norm_stats, model.num_tech_codes, _OUTPUT_COLUMNS)
    _ARTIFACT_CACHE[cache_key] = loaded
    return loaded


def _direct_net(state: Dict[str, torch.Tensor], checkpoint: Path) -> DirectNet:
    """Reconstruct one MLP from its saved layer dimensions."""
    net_keys = sorted(
        (key for key in state
         if key.startswith("net.") and key.endswith(".weight")),
        key=lambda key: int(key.split(".")[1]),
    )
    if not net_keys or "tech_embedding.weight" not in state:
        raise ValueError(f"Invalid DirectNet checkpoint: {checkpoint}")
    output_dim = int(state[net_keys[-1]].shape[0])
    if output_dim != len(_OUTPUT_COLUMNS):
        raise ValueError(
            f"Full-terminal DirectNet head must have 6 outputs, got "
            f"{output_dim}")
    hidden_dim = int(state[net_keys[-1]].shape[1])
    n_layers = len(net_keys) - 1
    num_tech_codes, tech_embed_dim = (
        int(value) for value in state["tech_embedding.weight"].shape)
    input_dim = int(state[net_keys[0]].shape[1]) - tech_embed_dim
    model = DirectNet(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        output_dim=output_dim,
        num_tech_codes=num_tech_codes,
        tech_embed_dim=tech_embed_dim,
        tech_embed_dropout=0.0,
        unknown_code_id=num_tech_codes - 1,
    )
    model.load_state_dict(state)
    return model


class _FullTerminalNNBase(Component):
    """Architecture-neutral runtime for a six-surface terminal model."""

    _artifact_loader = staticmethod(_load_artifacts)
    _family_label = "DirectNet"

    def __init__(
        self,
        name: str,
        nodes: List[str],
        model_path: str,
        L: float,
        NFIN: float,
        temperature: float = 300.15,
        *,
        vt_code: int,
        multiplier: float = 1.0,
    ) -> None:
        super().__init__(name, nodes, None)
        if len(nodes) != 4:
            raise ValueError(
                f"Full-terminal DirectNet must have 4 nodes, got {len(nodes)}")
        if L <= 0.0 or NFIN <= 0.0 or multiplier <= 0.0:
            raise ValueError("L, NFIN, and instance multiplier must be positive")

        self.L = float(L)
        self.NFIN = float(NFIN)
        self.m = float(multiplier)
        self.temperature = float(temperature)

        (self._nn_model, self._norm_stats, num_tech_codes,
         model_output_columns) = self._artifact_loader(Path(model_path))
        self._model_output_columns = tuple(model_output_columns)
        if (len(self._model_output_columns) != len(_OUTPUT_COLUMNS)
                or set(self._model_output_columns) != set(_OUTPUT_COLUMNS)):
            raise ValueError(
                f"{self._family_label} model output columns must be a "
                f"permutation of {list(_OUTPUT_COLUMNS)}, got "
                f"{list(self._model_output_columns)}")

        # The caller names the (tech, VT) row; the parser maps it through
        # local_variant_code. There is no technology-agnostic default.
        self._vt_code = int(vt_code)
        if not 0 <= self._vt_code < num_tech_codes - 1:
            raise ValueError(
                f"vt_code {self._vt_code} is outside checkpoint vocabulary "
                f"for inference (row {num_tech_codes - 1} is reserved for UNKNOWN)")
        self._vt_code_tensor = torch.tensor(
            [self._vt_code], dtype=torch.long)

        self._input_std = np.asarray(
            self._norm_stats.input_std, dtype=np.float64).copy()
        self._input_std[self._input_std < 1e-12] = 1.0
        self._stats_idx = {
            name: index for index, name in enumerate(_OUTPUT_COLUMNS)}
        self._jacobian_rows = np.asarray(
            [self._model_output_columns.index(name)
             for name in _JACOBIAN_SURFACES], dtype=np.intp)
        self._input_std_voltage = self._input_std[_VOLTAGE_COLUMNS]
        self._batched_vjp = os.environ.get(BATCHED_VJP_ENV, "0") == "1"
        # One one-hot cotangent per differentiated surface, in row order.
        self._vjp_seeds = torch.zeros(
            len(_JACOBIAN_SURFACES), 1, len(self._model_output_columns))
        self._vjp_seeds[
            torch.arange(len(_JACOBIAN_SURFACES)), 0,
            torch.from_numpy(self._jacobian_rows)] = 1.0
        self._denorm_for: Optional[NormStats] = None
        self._denorm: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]] = (
            np.empty(0), np.empty(0), None)
        self._cache_voltages: Optional[Tuple[float, ...]] = None
        self._eval_cache: Optional[Tuple[np.ndarray, np.ndarray,
                                         np.ndarray,
                                         Optional[np.ndarray]]] = None
        self._caps_required = False
        self._q_prev: Optional[Dict[str, float]] = None
        self._q_prev2: Optional[Dict[str, float]] = None
        self._v_prev_tran: Optional[Dict[str, float]] = None
        self._i_prev_gate = 0.0
        self._i_prev_drain = 0.0
        self._i_prev_source = 0.0
        self._i_prev_bulk = 0.0
        # V7.7.6 NN-side Newton limiting state (see nr_limit_voltages).
        self._nr_limit_enabled = os.environ.get(NR_LIMIT_ENV, "0") == "1"
        self._nr_limited = False
        self._nr_v_eval: Optional[Dict[str, float]] = None
        self._nr_clamp_note = ""
        # V7.7.9 lagged-Jacobian state (see permit_lagged_jacobian). The
        # limiter evaluates clamped trial states, so the two never combine.
        self._lag_jacobian = (
            os.environ.get(LAGGED_JACOBIAN_ENV, "0") == "1"
            and not self._nr_limit_enabled)
        self._lag_permitted = False
        self._jacobian_lagged = False
        # V7.7.9 P4 batched evaluation; like P5 it never joins the limiter,
        # whose clamped evaluation bias the prefetch does not know.
        self._batch_devices = (
            os.environ.get(BATCHED_DEVICES_ENV, "0") == "1"
            and not self._nr_limit_enabled)
        self._last_jacobians: Optional[
            Tuple[np.ndarray, Optional[np.ndarray]]] = None
        # Node voltages (cache-key order) the last Jacobians were computed at.
        self._last_jacobian_key: Optional[Tuple[float, ...]] = None
        self._lagged_stamp: Optional[Tuple[np.ndarray, ...]] = None
        # V7.7.9 device bypass (see permit_bypass); never with the limiter,
        # whose clamped evaluation bias the window test does not know.
        self._bypass = (
            os.environ.get(DEVICE_BYPASS_ENV, "0") == "1"
            and not self._nr_limit_enabled)
        # (reltol, vntol, abstol) while the transient solver permits bypass.
        self._bypass_tolerances: Optional[Tuple[float, float, float]] = None
        # (key, currents, current Jacobian, charges, charge Jacobian) of the
        # last full forward evaluation; a bypass answer never replaces it.
        self._bypass_anchor: Optional[Tuple[
            Tuple[float, ...], np.ndarray, np.ndarray, np.ndarray,
            Optional[np.ndarray]]] = None
        # Cache key of the bypass answer held in the evaluation cache.
        self._bypass_key: Optional[Tuple[float, ...]] = None

    def _forward_model(
        self, x: torch.Tensor, vt_codes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate the checkpoint; kept as a seam for focused tests.

        ``vt_codes`` is given only by ``prefetch_batched``, one per row.
        """
        return self._nn_model(
            x, vt_codes=(self._vt_code_tensor if vt_codes is None
                         else vt_codes))

    def _raw_inputs(self, voltages: Dict[str, float]) -> np.ndarray:
        v_d, v_g, v_s, v_b = (
            float(voltages.get(node, 0.0)) for node in self.nodes)
        return np.asarray([
            v_d - v_s,
            v_g - v_s,
            0.0,
            v_b - v_s,
            math.log2(max(self.NFIN, 1.0)),
            self.L,
            self.temperature,
        ], dtype=np.float64)

    def _check_support(self, raw: np.ndarray) -> None:
        lower = np.asarray(self._norm_stats.input_min, dtype=np.float64)
        upper = np.asarray(self._norm_stats.input_max, dtype=np.float64)
        outside = np.flatnonzero((raw < lower) | (raw > upper))
        if outside.size:
            index = int(outside[0])
            raise ValueError(
                f"{self.name} is outside certified support at input "
                f"{index}: {raw[index]} not in [{lower[index]}, "
                f"{upper[index]}]")
        temperature = float(raw[6])
        if all(abs(temperature - trained) > 1e-6
               for trained in TRAINED_TEMPERATURES_K):
            raise ValueError(
                f"{self.name} temperature {temperature} K is not a trained "
                f"temperature {list(TRAINED_TEMPERATURES_K)}; NN models do "
                f"not interpolate between them")

    def reset_nr_limits(self) -> None:
        """Forget the last limited evaluation; solvers call this at solve entry."""
        self._nr_limited = False
        self._nr_v_eval = None
        self._nr_clamp_note = ""

    def nr_retreat_voltages(self) -> Optional[Dict[str, float]]:
        """No retreat: a clamped evaluation is already inside the box."""
        return None

    def nr_limit_voltages(self, voltages: Dict[str, float]) -> Dict[str, float]:
        """Return the terminal voltages to EVALUATE this device at.

        Off by default: ``voltages`` comes back unchanged and the device is
        never marked limited, so every solve is bit-identical to V7.7.5.

        With ``PYCIRCUITSIM_NN_NR_LIMIT=1`` (V7.7.6), a Newton trial state
        whose source-relative (Vds, Vgs, Vbs) leaves the persisted
        normalization box is evaluated at the nearest point of the box, and
        the solver linearizes the companion about that point with its true
        Jacobian, as LEVEL=72 does inside ``_NR_LIM_WINDOW``. A clamped
        iteration sets ``_nr_limited``, which the solvers never accept as
        converged, so a physical answer outside the box still fails to
        converge instead of being extrapolated. The box is the identity
        inside, so a solve that never leaves it is bit-identical.

        Terminals sharing a node clamp into the intersection of their
        intervals. A terminal tied to the source, an empty intersection, or
        a geometry/temperature input outside the box is left for
        ``_check_support`` to reject.
        """
        self._nr_limited = False
        self._nr_clamp_note = ""
        if not self._nr_limit_enabled:
            self._nr_v_eval = None
            return voltages
        lower = self._norm_stats.input_min
        upper = self._norm_stats.input_max
        source = self.nodes[2]
        v_s = float(voltages.get(source, 0.0))
        bounds: Dict[str, Tuple[float, float]] = {}
        for terminal, index in _VOLTAGE_INPUTS:
            node = self.nodes[terminal]
            if node == source:
                continue
            low, high = bounds.get(node, (-math.inf, math.inf))
            bounds[node] = (max(low, float(lower[index])),
                            min(high, float(upper[index])))
        clamped: Dict[str, float] = {}
        notes = []
        for node, (low, high) in bounds.items():
            relative = float(voltages.get(node, 0.0)) - v_s
            if low > high or low <= relative <= high:
                continue
            value = v_s + min(max(relative, low), high)
            # v_s + bound can round one ulp past the bound; step inward.
            for _ in range(4):
                if value - v_s > high:
                    value = math.nextafter(value, -math.inf)
                elif value - v_s < low:
                    value = math.nextafter(value, math.inf)
                else:
                    break
            clamped[node] = value
            notes.append(
                f"{node}-{source}={relative:.6g} V not in [{low:g}, {high:g}]")
        if not clamped:
            self._nr_v_eval = voltages
            return voltages
        v_eval = {**voltages, **clamped}
        self._nr_limited = True
        self._nr_clamp_note = f"{self.name}: " + ", ".join(notes)
        self._nr_v_eval = v_eval
        return v_eval

    def _denorm_constants(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return output std, mean and asinh scale in model-output order.

        Rebuilt whenever ``_norm_stats`` is replaced (tests swap in a
        support box after construction).
        """
        stats = self._norm_stats
        if self._denorm_for is not stats:
            order = [self._stats_idx[name]
                     for name in self._model_output_columns]
            if stats.asinh_scale is None:
                raise ValueError("asinh norm artifact is missing asinh_scale")
            scales = np.asarray(stats.asinh_scale, dtype=np.float64)[order]
            self._denorm = (
                np.asarray(stats.output_std, dtype=np.float64)[order],
                np.asarray(stats.output_mean, dtype=np.float64)[order],
                scales,
            )
            self._denorm_for = stats
        return self._denorm

    @staticmethod
    def _closed_values(independent: np.ndarray) -> np.ndarray:
        result = np.empty(4, dtype=np.float64)
        result[[0, 1, 3]] = independent
        result[2] = -float(independent.sum())
        return result

    @staticmethod
    def _closed_jacobian(independent: np.ndarray) -> np.ndarray:
        """Build a 4x4 invariant/KCL-closed matrix from three d/d(Vd,Vg,Vb)."""
        result = np.zeros((4, 4), dtype=np.float64)
        result[np.ix_([0, 1, 3], [0, 1, 3])] = independent
        result[[0, 1, 3], 2] = -independent.sum(axis=1)
        result[2, :] = -result[[0, 1, 3], :].sum(axis=0)
        return result

    def _cache_key(self, voltages: Dict[str, float]) -> Tuple[float, ...]:
        return tuple(float(voltages.get(node, 0.0)) for node in self.nodes)

    def _lag_available(self, key: Tuple[float, ...]) -> bool:
        """Whether a permitted lagged stamp may answer at ``key``."""
        if not (self._lag_permitted and self._last_jacobians is not None
                and self._lag_drift_ok(key)):
            return False
        return not self._caps_required or self._last_jacobians[1] is not None

    def _cache_answers(self, key: Tuple[float, ...], jacobian: bool) -> bool:
        """Whether ``_eval`` would answer at ``key`` without a forward pass."""
        cached = self._eval_cache
        if self._cache_voltages != key or cached is None:
            return self._bypass_answer(key) is not None
        if cached[1] is not None and (
                not self._caps_required or cached[3] is not None):
            return True
        return not jacobian or self._lag_available(key)

    def _bypass_answer(
        self, key: Tuple[float, ...],
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """The bypass anchor's tangent plane at ``key``, if bypass may answer.

        SPICE device bypass (BSIM ``*ld.c``), against the last full forward
        evaluation rather than step by step, so a chain of bypassed steps
        cannot walk away from where the model was evaluated:

        - every source-relative input (Vds, Vgs, Vbs) lies within
          ``reltol*max(|x|, |x0|) + vntol`` of the anchor's, the window the
          solver's own voltage test accepts;
        - every predicted terminal-current change ``G0 @ dV`` lies within
          ``reltol*max(|i0 + G0 @ dV|, |i0|) + abstol``.

        The answer is ``(i0 + G0 @ dV, G0, q0 + C0 @ dV, C0)``. Stamped at
        ``key`` it is exactly the companion linearized about the anchor;
        values cached at ``key`` (a commit) would then equal the stamp's.
        Transient charge consumers only: ``None`` without a permission
        (``permit_bypass``), an anchor, or charge Jacobians.
        """
        tolerances, anchor = self._bypass_tolerances, self._bypass_anchor
        if tolerances is None or anchor is None or not self._caps_required:
            return None
        anchor_key, currents, current_jacobian, charges, charge_jacobian = (
            anchor)
        if charge_jacobian is None:
            return None
        reltol, vntol, abstol = tolerances
        for terminal, _ in _VOLTAGE_INPUTS:
            x = key[terminal] - key[2]
            x0 = anchor_key[terminal] - anchor_key[2]
            if abs(x - x0) > reltol * max(abs(x), abs(x0)) + vntol:
                return None
        delta = np.asarray(key) - np.asarray(anchor_key)
        change = current_jacobian @ delta
        predicted = currents + change
        if np.any(np.abs(change) > reltol * np.maximum(
                np.abs(predicted), np.abs(currents)) + abstol):
            return None
        return (predicted, current_jacobian,
                charges + charge_jacobian @ delta, charge_jacobian)

    def _normalized_input(self, raw: np.ndarray) -> np.ndarray:
        """Return the float32 network input row for raw inputs ``raw``."""
        normalized = (
            (raw - np.asarray(self._norm_stats.input_mean, dtype=np.float64))
            / self._input_std)
        return normalized.astype(np.float32)

    def _finish_values(
        self, output_row: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Denormalize one output row: (physical, currents, charges).

        Float64 vectors in model-output order. Every element sees the same
        IEEE operations, in the same order, as the former per-element Python
        loop, so results are bit-identical to it.
        """
        std, mean, scales = self._denorm_constants()
        u = output_row.astype(np.float64) * std + mean
        physical = scales * np.sinh(u)
        currents = self._closed_values(
            physical[self._jacobian_rows[:3]]) * self.m
        charges = self._closed_values(
            physical[self._jacobian_rows[3:]]) * self.m
        return physical, currents, charges

    def _finish_jacobians(
        self, gradients: np.ndarray, physical: np.ndarray, rows: np.ndarray,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Scale one device's input gradients (one row per surface)."""
        std, _, scales = self._denorm_constants()
        normalized_jacobian = gradients[:, _VOLTAGE_COLUMNS].astype(np.float64)
        factor = np.sqrt(
            scales[rows] * scales[rows] + physical[rows] * physical[rows])
        derivatives = (
            normalized_jacobian * std[rows, None] * factor[:, None]
            / self._input_std_voltage)
        current_jacobian = self._closed_jacobian(derivatives[:3]) * self.m
        charge_jacobian = None
        if self._caps_required:
            charge_jacobian = self._closed_jacobian(derivatives[3:]) * self.m
        return current_jacobian, charge_jacobian

    @staticmethod
    def _finite(*values: Optional[np.ndarray]) -> bool:
        return all(np.all(np.isfinite(value))
                   for value in values if value is not None)

    def _store_eval(
        self,
        key: Tuple[float, ...],
        currents: np.ndarray,
        current_jacobian: Optional[np.ndarray],
        charges: np.ndarray,
        charge_jacobian: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray,
               Optional[np.ndarray]]:
        """Cache one evaluation; ``current_jacobian=None`` is value-only."""
        if not self._finite(currents, current_jacobian, charges,
                            charge_jacobian):
            raise RuntimeError(f"{self._family_label} produced NaN/Inf")
        self._cache_voltages = key
        self._eval_cache = (
            currents, current_jacobian, charges, charge_jacobian)
        if self._lag_jacobian and current_jacobian is not None:
            self._last_jacobians = (current_jacobian, charge_jacobian)
            self._last_jacobian_key = key
        if self._bypass and current_jacobian is not None:
            self._bypass_anchor = (
                key, currents, current_jacobian, charges, charge_jacobian)
        self._bypass_key = None
        return self._eval_cache

    def _eval(
        self, voltages: Dict[str, float], jacobian: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Return (currents, current Jacobian, charges, charge Jacobian).

        ``jacobian=False`` is a value consumer. Only with the lagged-Jacobian
        knob may it skip the backward passes; the result then caches the
        Jacobians as ``None``. While the transient solver permits device
        bypass, a bias the cache does not hold may be answered by
        ``_bypass_answer`` instead of a forward pass.
        """
        key = self._cache_key(voltages)
        cached = self._eval_cache
        if self._cache_voltages == key and cached is not None:
            if cached[1] is not None and (
                    not self._caps_required or cached[3] is not None):
                return cached
            if not jacobian:
                return cached
            if self._lag_available(key):
                current_jacobian, charge_jacobian = self._last_jacobians
                if not self._caps_required:
                    charge_jacobian = None
                self._lagged_stamp = (
                    cached[0], current_jacobian, cached[2],
                    charge_jacobian, np.asarray(key))
                self._jacobian_lagged = True
                self._eval_cache = (
                    cached[0], current_jacobian, cached[2], charge_jacobian)
                return self._eval_cache
        else:
            # Values already cached at this bias are never replaced by a
            # bypass answer: the charges a step stamps must be the ones its
            # commit stored there.
            answer = self._bypass_answer(key)
            if answer is not None:
                self._check_support(self._raw_inputs(voltages))
                self._cache_voltages = key
                self._eval_cache = answer
                self._bypass_key = key
                return answer

        raw = self._raw_inputs(voltages)
        self._check_support(raw)
        x = torch.from_numpy(
            self._normalized_input(raw)).requires_grad_().unsqueeze(0)
        output = self._forward_model(x)
        if output.shape != (1, len(self._model_output_columns)):
            raise RuntimeError(
                f"{self._family_label} returned shape {tuple(output.shape)}")

        physical, currents, charges = self._finish_values(
            output.detach().numpy()[0])
        if not jacobian and self._lag_jacobian:
            # Same grad-enabled forward as the stamp path, so the values
            # are bit-identical to a full evaluation; no backward pass.
            return self._store_eval(key, currents, None, charges, None)

        rows = (self._jacobian_rows if self._caps_required
                else self._jacobian_rows[:3])
        if self._batched_vjp:
            stacked = torch.autograd.grad(
                output, x, grad_outputs=self._vjp_seeds[:len(rows)],
                is_grads_batched=True,
            )[0][:, 0]
        else:
            stacked = torch.stack([
                torch.autograd.grad(
                    output[0, index], x,
                    retain_graph=gradient_index + 1 < len(rows),
                )[0][0]
                for gradient_index, index in enumerate(rows.tolist())
            ])
        current_jacobian, charge_jacobian = self._finish_jacobians(
            stacked.numpy(), physical, rows)
        return self._store_eval(
            key, currents, current_jacobian, charges, charge_jacobian)

    def _lag_drift_ok(self, key: Tuple[float, ...]) -> bool:
        """Whether the last Jacobian is close enough to ``key`` to lag.

        Every source-relative input (Vds, Vgs, Vbs) must lie within
        ``ln(LAG_COMPANION_FACTOR) * kT/q`` of the bias the Jacobian was
        computed at, measured from that bias rather than step by step, so a
        chain of accepted lagged steps cannot walk the Jacobian arbitrarily
        far from where it was computed.
        """
        anchor = self._last_jacobian_key
        if anchor is None:
            return False
        bound = (math.log(LAG_COMPANION_FACTOR) * _BOLTZMANN_OVER_Q
                 * self.temperature)
        return all(
            abs((key[terminal] - key[2]) - (anchor[terminal] - anchor[2]))
            <= bound
            for terminal, _ in _VOLTAGE_INPUTS)

    def permit_lagged_jacobian(self, permitted: bool) -> None:
        """Allow (or end) one lagged-Jacobian stamp; transient solver only.

        While permitted, a Jacobian request at a bias whose cache holds
        values only (the previous step's commit) is answered with those
        exact values and the device's last computed Jacobians, and
        ``_jacobian_lagged`` is set, provided that bias lies within the
        drift bound of the one those Jacobians were computed at
        (``_lag_drift_ok``); otherwise the device evaluates afresh. The solver never accepts such an
        iteration unless ``lagged_prediction_holds`` passes. Ending the
        permission strips the lagged Jacobians from the cache, so no later
        consumer can read them.
        """
        self._lag_permitted = permitted and self._lag_jacobian
        if permitted:
            return
        stamp = self._lagged_stamp
        if (stamp is not None and self._eval_cache is not None
                and self._cache_voltages == tuple(stamp[4])):
            cached = self._eval_cache
            self._eval_cache = (cached[0], None, cached[2], None)
        self._jacobian_lagged = False
        self._lagged_stamp = None

    def permit_bypass(
        self, tolerances: Optional[Tuple[float, float, float]],
    ) -> None:
        """Allow device bypass with ``(reltol, vntol, abstol)``, or end it.

        Transient solver only, for a whole march. While permitted, a request
        at a bias the cache does not hold is answered by ``_bypass_answer``
        when that applies, without a forward pass; the certified-support
        check still runs. Ending the permission (``None``) drops a bypass
        answer from the evaluation cache, so no later analysis (AC reads the
        Jacobian directly) can read a surrogate. A no-op without the knob.
        """
        self._bypass_tolerances = tolerances if self._bypass else None
        if tolerances is not None:
            return
        if (self._bypass_key is not None
                and self._cache_voltages == self._bypass_key):
            self._cache_voltages = None
            self._eval_cache = None
        self._bypass_key = None

    def lagged_prediction_holds(
        self,
        voltages: Dict[str, float],
        charge_coefficient: float,
        reltol: float,
        vntol: float,
        abstol: float,
    ) -> bool:
        """Device convergence test for a lagged-Jacobian iteration.

        Compares this device's terminal currents at ``voltages`` (the
        candidate solution) with the prediction of the linearization it was
        stamped with; the charge term enters as the companion current
        ``charge_coefficient * dq``. Each terminal's error must stay below
        the current that a voltage-tolerance perturbation
        (``vntol + reltol*|V|`` on every terminal) drives through the
        stamped companion, plus ``abstol``: the error is then smaller than
        what the solver's own voltage test already accepts. The value
        evaluation is cached, so the transient commit reuses it. It always
        reaches the network: a bypass answer would compare two
        linearizations instead of testing one against the model.
        """
        stamp = self._lagged_stamp
        if stamp is None:
            return True
        currents_0, current_jacobian, charges_0, charge_jacobian, v_0 = stamp
        bypass, self._bypass_tolerances = self._bypass_tolerances, None
        try:
            currents, _, charges, _ = self._eval(voltages, jacobian=False)
        finally:
            self._bypass_tolerances = bypass
        v_new = np.asarray([float(voltages.get(node, 0.0)) for node in self.nodes])
        delta = v_new - v_0
        error = currents - (currents_0 + current_jacobian @ delta)
        companion = current_jacobian
        if charge_jacobian is not None and charge_coefficient:
            error = error + charge_coefficient * (
                charges - (charges_0 + charge_jacobian @ delta))
            companion = companion + charge_coefficient * charge_jacobian
        v_tol = vntol + reltol * np.maximum(np.abs(v_new), np.abs(v_0))
        return bool(np.all(np.abs(error) <= np.abs(companion) @ v_tol + abstol))

    def get_terminal_stamp(
        self, voltages: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        currents, jacobian, _, _ = self._eval(voltages)
        return currents.copy(), jacobian.copy()

    def get_charge_stamp(
        self, voltages: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not self._caps_required:
            self.require_capacitance_jacobians()
        _, _, charges, jacobian = self._eval(voltages)
        assert jacobian is not None
        return charges.copy(), jacobian.copy()

    def require_capacitance_jacobians(self) -> None:
        """Declare a charge-Jacobian consumer and invalidate a DC-only cache."""
        if self._caps_required:
            return
        self._caps_required = True
        if self._eval_cache is None or self._eval_cache[3] is None:
            self.clear_cache()

    def get_nodes(self) -> List[str]:
        return self.nodes

    def stamp_conductance(
        self, matrix: np.ndarray, node_map: Dict[str, int],
    ) -> None:
        pass

    def stamp_rhs(self, rhs: np.ndarray, node_map: Dict[str, int]) -> None:
        pass

    def _values(
        self, voltages: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Evaluate for a value consumer; value-only only with the lag knob."""
        if self._lag_jacobian:
            return self._eval(voltages, jacobian=False)
        return self._eval(voltages)

    def calculate_current(self, voltages: Dict[str, float]) -> float:
        return float(self._values(voltages)[0][0])

    def get_conductance(
        self, voltages: Dict[str, float],
    ) -> Tuple[float, float, float]:
        jacobian = self._eval(voltages)[1]
        return (float(jacobian[0, 0]), float(jacobian[0, 1]),
                float(jacobian[0, 3]))

    def get_charges(self, voltages: Dict[str, float]) -> Dict[str, float]:
        charges = self._values(voltages)[2]
        return dict(zip(("qd", "qg", "qs", "qb"), map(float, charges)))

    def init_charge_state(self, voltages: Dict[str, float]) -> None:
        charges = self.get_charges(voltages)
        self._q_prev = charges.copy()
        self._q_prev2 = charges.copy()
        self._v_prev_tran = {
            key: float(voltages.get(node, 0.0))
            for key, node in zip(("d", "g", "s", "b"), self.nodes)
        }
        self._i_prev_gate = 0.0
        self._i_prev_drain = 0.0
        self._i_prev_source = 0.0
        self._i_prev_bulk = 0.0

    def update_charge_state(
        self,
        voltages: Dict[str, float],
        cap_currents: Optional[Dict[str, float]] = None,
    ) -> None:
        charges = self.get_charges(voltages)
        self._q_prev2 = (
            self._q_prev.copy() if self._q_prev is not None
            else charges.copy())
        self._q_prev = charges.copy()
        self._v_prev_tran = {
            key: float(voltages.get(node, 0.0))
            for key, node in zip(("d", "g", "s", "b"), self.nodes)
        }
        if cap_currents is not None:
            self._i_prev_gate = cap_currents.get("i_gate", 0.0)
            self._i_prev_drain = cap_currents.get("i_drain", 0.0)
            self._i_prev_source = cap_currents.get("i_source", 0.0)
            self._i_prev_bulk = cap_currents.get("i_bulk", 0.0)

    def set_temperature(self, temperature_kelvin: float) -> None:
        if temperature_kelvin <= 200.0:
            raise ValueError(
                f"Temperature must be in Kelvin (> 200 K), got "
                f"{temperature_kelvin}")
        self.temperature = float(temperature_kelvin)
        self.clear_cache()
        self._q_prev = None
        self._q_prev2 = None
        self._v_prev_tran = None

    def clear_cache(self) -> None:
        self._cache_voltages = None
        self._eval_cache = None
        self._last_jacobians = None
        self._last_jacobian_key = None
        self._lagged_stamp = None
        self._jacobian_lagged = False
        self._bypass_anchor = None
        self._bypass_key = None


def prefetch_batched(
    requests: Sequence[Tuple[_FullTerminalNNBase, Dict[str, float]]],
    jacobian: bool = True,
) -> int:
    """Evaluate same-checkpoint devices together (V7.7.9 P4, opt-in).

    ``requests`` pairs each device with the voltages its next stamp or
    value read will use. Devices built with ``PYCIRCUITSIM_NN_BATCHED_DEVICES``
    that would need a forward pass there are grouped by network and run as
    one forward and one set of backward passes per group; each row's result
    goes through the device's own denormalization into its evaluation
    cache, so the stamp or read that follows is a cache hit and stamping is
    unchanged. ``jacobian=False`` asks for values only, which a device
    honors only under the lagged-Jacobian knob, exactly as ``_eval`` does.

    Left to the device's own ``_eval``: anything its cache already answers
    (including a permitted lagged stamp), a bias outside certified support
    (it raises there, with its own message and in stamp order), a non-finite
    row, and any group with a single member, which therefore stays on the
    bit-identical batch-1 path. A batch row differs from that path in
    float32 rounding, values included, and depends on which devices share
    the batch; a device that already caches values at its bias keeps them
    and takes only the Jacobian from the batch.

    Returns the number of batched forward passes run.
    """
    groups: Dict[tuple, List[Tuple[_FullTerminalNNBase, Tuple[float, ...],
                                   np.ndarray, bool]]] = {}
    for device, voltages in requests:
        if not device._batch_devices:
            continue
        need_jacobian = jacobian or not device._lag_jacobian
        key = device._cache_key(voltages)
        if device._cache_answers(key, need_jacobian):
            continue
        raw = device._raw_inputs(voltages)
        try:
            device._check_support(raw)
        except ValueError:
            continue
        group = (type(device), id(device._nn_model),
                 device._model_output_columns, device._caps_required,
                 device._batched_vjp)
        groups.setdefault(group, []).append(
            (device, key, device._normalized_input(raw), need_jacobian))
    forwards = 0
    for members in groups.values():
        if len(members) > 1:
            _evaluate_group(members)
            forwards += 1
    return forwards


def _evaluate_group(
    members: List[Tuple[_FullTerminalNNBase, Tuple[float, ...], np.ndarray,
                        bool]],
) -> None:
    """One forward (and backward) pass for devices sharing a network."""
    lead = members[0][0]
    width = len(lead._model_output_columns)
    x = torch.from_numpy(np.stack([row for _, _, row, _ in members]))
    x.requires_grad_()
    codes = torch.tensor(
        [device._vt_code for device, _, _, _ in members], dtype=torch.long)
    output = lead._forward_model(x, codes)
    if output.shape != (len(members), width):
        raise RuntimeError(
            f"{lead._family_label} returned shape {tuple(output.shape)}")
    values = output.detach().numpy()
    finished = [device._finish_values(values[index])
                for index, (device, _, _, _) in enumerate(members)]

    gradients = None
    if any(need for _, _, _, need in members):
        rows = (lead._jacobian_rows if lead._caps_required
                else lead._jacobian_rows[:3])
        seeds = torch.zeros(len(rows), len(members), width)
        seeds[torch.arange(len(rows)), :, torch.from_numpy(rows)] = 1.0
        if lead._batched_vjp:
            stacked = torch.autograd.grad(
                output, x, grad_outputs=seeds, is_grads_batched=True)[0]
        else:
            stacked = torch.stack([
                torch.autograd.grad(
                    output, x, grad_outputs=seeds[index],
                    retain_graph=index + 1 < len(rows))[0]
                for index in range(len(rows))
            ])
        gradients = stacked.numpy()

    for index, ((device, key, _, need), (physical, currents, charges)) in (
            enumerate(zip(members, finished))):
        cached = device._eval_cache
        if device._cache_voltages == key and cached is not None:
            # Values already cached here (a value-only commit) may have come
            # from a batch of different composition, so they can differ in
            # float32; keep them, so the charges this step stamps are the
            # ones the commit stored, and take only the Jacobian.
            currents, charges = cached[0], cached[2]
        current_jacobian = charge_jacobian = None
        if need:
            current_jacobian, charge_jacobian = device._finish_jacobians(
                gradients[:, index, :], physical, rows)
        if device._finite(currents, current_jacobian, charges,
                          charge_jacobian):
            device._store_eval(
                key, currents, current_jacobian, charges, charge_jacobian)


class NMOS_DNF(_FullTerminalNNBase):
    """N-channel full-terminal DirectNet (LEVEL=75)."""


class PMOS_DNF(_FullTerminalNNBase):
    """P-channel full-terminal DirectNet (LEVEL=75)."""

    def calculate_current(self, voltages: Dict[str, float]) -> float:
        """Return the project PMOS scalar sign for comparison consumers."""
        return -super().calculate_current(voltages)


__all__ = ["NMOS_DNF", "PMOS_DNF", "prefetch_batched"]
