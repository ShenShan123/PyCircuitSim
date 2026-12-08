"""
DC and Transient Solvers for linear and non-linear circuits using Modified Nodal Analysis (MNA).

This module implements:
1. DCSolver: Solves for the DC operating point of circuits
2. TransientSolver: Performs time-domain analysis using Backward Euler integration

Both solvers use MNA formulation to construct and solve the circuit equations:

    [G  B] [v]     [i]
    [    ] [ ] =   [ ]
    [C  D] [j]     [e]

Where:
    - G: Conductance matrix from passive components
    - B/C: Voltage source connection matrices
    - v: Node voltages (unknown)
    - j: Voltage source currents (unknown)
    - i: Current source vector (known)
    - e: Voltage source values (known)

The solver handles:
- Linear resistors (conductance stamping)
- Voltage sources (augmented matrix with B and C blocks)
- Current sources (RHS vector stamping)
- Non-linear MOSFETs (Newton-Raphson iteration)
- Capacitors (Backward Euler companion model for transient analysis)
"""
import functools
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple, Optional
from pathlib import Path
import numpy as np
from scipy.sparse import lil_matrix, issparse, spmatrix
from scipy.sparse.linalg import spsolve, splu
from pycircuitsim.circuit import Circuit
from pycircuitsim.integration import bdf2_coefficients
from pycircuitsim.models.passive import VoltageSource, Capacitor
from pycircuitsim.logger import Logger, IterationInfo

# V7.2.0 Phase 4a' — opt-in sparse-LU column ordering
# (plan §5.2). scipy's spsolve default (COLAMD) can blow up fill on these
# structurally-symmetric MNA matrices; MMD_AT_PLUS_A holds fill flat.
# PERTURBING: a different pivot order rounds differently, so this ships
# default-off and gates with the Phase-3 flag bundle (§8.4). Unset (the
# default) leaves the spsolve path byte-identical. Unknown values raise
# at first use — no silent fallback (audit §B6 silent-green class).
_MNA_ORDERING = os.environ.get("PYCIRCUITSIM_MNA_ORDERING", "").strip()
_VALID_ORDERINGS = ("NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD")
if _MNA_ORDERING and _MNA_ORDERING not in _VALID_ORDERINGS:
    raise ValueError(
        f"PYCIRCUITSIM_MNA_ORDERING={_MNA_ORDERING!r} not one of "
        f"{_VALID_ORDERINGS}")


class SimStepLimit(Exception):
    """A transient sub-interval exceeded its sub-piece budget (V7.5.0).

    Deliberately NOT a RuntimeError: the adaptive-march retry ladder in
    ``TransientSolver.solve`` catches RuntimeError to shrink the local
    timestep, and a budget blow-out must escape that ladder, not feed it.
    """


def _create_mna_matrix(size: int) -> lil_matrix:
    """Create a sparse MNA matrix (LIL format for efficient element-by-element assembly)."""
    return lil_matrix((size, size), dtype=np.float64)


def _solve_mna(mna_matrix, rhs: np.ndarray) -> np.ndarray:
    """Solve MNA system Ax=b, using sparse solver if matrix is sparse.

    Raises:
        np.linalg.LinAlgError: if the matrix is singular or the solve returns a
            non-finite vector.

    ``scipy.sparse.linalg.spsolve`` does NOT raise on a singular matrix — it
    emits a ``MatrixRankWarning`` and returns NaN. Left unchecked, those NaNs
    flow into the convergence tests, where every ``dv >= threshold`` comparison
    is False, so the solvers declare convergence and write NaN to the waveform,
    CSV and plot. The dense path already raises, so normalizing the sparse path
    onto the same contract makes the surrounding ``except LinAlgError`` handlers
    (which were written for it) actually reachable.
    """
    if issparse(mna_matrix):
        if _MNA_ORDERING:
            # Phase 4a' opt-in: explicit LU with the chosen column
            # ordering. splu raises on exactly-singular input; the
            # non-finite check below still guards near-singular results,
            # mirroring the spsolve path's contract.
            try:
                lu = splu(mna_matrix.tocsc(), permc_spec=_MNA_ORDERING)
                solution = lu.solve(rhs)
            except RuntimeError as e:  # singular factorisation
                raise np.linalg.LinAlgError(
                    f"Singular MNA matrix (splu/{_MNA_ORDERING}): {e}"
                ) from e
        else:
            solution = spsolve(mna_matrix.tocsr(), rhs)
        if not np.all(np.isfinite(solution)):
            raise np.linalg.LinAlgError(
                "Singular MNA matrix: sparse solve returned a non-finite "
                "solution (check for floating nodes, duplicate voltage sources, "
                "or a node connected only through GMIN)."
            )
        return solution
    return np.linalg.solve(mna_matrix, rhs)


# Phase 6b — absolute KCL-residual floor for the residual-norm
# acceptance gate. A non-physical fixed point (no DC equilibrium) has a
# residual on the order of a device current (µA–mA); a SPICE-converged
# iterate's residual is orders of magnitude smaller. 1e-6 A sits in the
# gap: well above any converged inverter point, well below a stalled one.
_RESID_ABS_FLOOR: float = 1e-6

# V7.6.3 — keep full-terminal NN Newton iterates inside the checkpoint's
# certified voltage support. This changes only the iteration path, not the
# converged circuit equations.
_FULL_TERMINAL_NN_DV_LIMIT: float = 0.1


@dataclass(frozen=True)
class _VoltageSourceTailFit:
    """Topology-stable source incidence and its least-squares projector."""

    incidence: np.ndarray
    projector: np.ndarray


def _mna_residual_inf(mna_matrix, rhs: np.ndarray, x: np.ndarray) -> float:
    """Return ‖rhs − A·x‖∞ — the MNA residual at iterate ``x``.

    V6.4 Phase 6b. The NR fixed point of this solver satisfies A·x = rhs
    (full re-stamp formulation: the solve returns absolute voltages, not
    deltas). A small `Δv` between iterations does NOT by itself prove a
    physical solution — a stalled / oscillating iterate can have tiny
    `Δv` yet a large residual. This infinity-norm residual is used as an
    OR-gate in the convergence test and to guard averaged-solution
    acceptance, so a non-physical fixed point is rejected.

    Args:
        mna_matrix: assembled MNA matrix A (sparse LIL or dense).
        rhs: assembled RHS vector b.
        x: candidate solution vector (absolute node/branch values).

    Returns:
        ‖rhs − A·x‖∞ as a finite float; ``inf`` if the product is not finite.
    """
    if issparse(mna_matrix):
        ax = mna_matrix.tocsr().dot(x)
    else:
        ax = mna_matrix.dot(x)
    resid = rhs - ax
    if not np.all(np.isfinite(resid)):
        return float("inf")
    return float(np.max(np.abs(resid)))


def _branch_current_projector(incidence: np.ndarray) -> np.ndarray:
    """Return the least-squares branch-current projector for an incidence matrix."""
    if incidence.shape[1] == 0:
        return np.empty((0, incidence.shape[0]), dtype=np.float64)
    rcond = np.finfo(np.float64).eps * max(incidence.shape)
    return np.linalg.pinv(incidence, rcond=rcond)


def _voltage_source_tail_projector(
    circuit: Circuit,
    node_map: Dict[str, int],
    num_nodes: int,
    num_branches: int,
) -> np.ndarray:
    """Cache the topology-stable least-squares projector for voltage sources.

    The B/C incidence block is set solely by voltage-source terminal nodes, so
    it survives every nonlinear re-stamp.  ``pinv`` uses the same default rank
    cutoff as ``lstsq(..., rcond=None)`` while avoiding a fresh SVD per Newton
    iteration, including rank-deficient ideal-source loops.
    """
    if num_branches == 0:
        return np.empty((0, num_nodes), dtype=np.float64)
    key = (_topo_key(circuit), num_nodes, num_branches)
    cached = getattr(circuit, "_pcs_voltage_source_tail_projector", None)
    if cached is not None and cached[0] == key:
        return cached[1].projector

    incidence = np.zeros((num_nodes, num_branches), dtype=np.float64)
    branch = 0
    for component in circuit.components:
        if not isinstance(component, VoltageSource):
            continue
        pos_node, neg_node = component.nodes
        if pos_node != "0" and pos_node in node_map:
            incidence[node_map[pos_node], branch] += 1.0
        if neg_node != "0" and neg_node in node_map:
            incidence[node_map[neg_node], branch] -= 1.0
        branch += 1
    if branch != num_branches:
        raise ValueError(
            f"expected {num_branches} voltage-source branches, found {branch}"
        )
    projector = _branch_current_projector(incidence)
    circuit._pcs_voltage_source_tail_projector = (
        key, _VoltageSourceTailFit(incidence=incidence, projector=projector),
    )
    return projector


def _mna_residual_at_node_voltages(
    mna_matrix: np.ndarray | spmatrix,
    rhs: np.ndarray,
    node_voltages: np.ndarray,
    num_nodes: int,
    tail_projector: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Evaluate a candidate node state with its voltage-source currents fitted.

    Node voltages alone are not a complete MNA iterate: the augmented tail
    contains one current unknown per ideal voltage source. Leaving that tail at
    zero adds the supply current to the apparent KCL residual and lets the
    voltage-valued source rows inflate a current tolerance. Recover the branch
    currents that best balance the node rows, then evaluate the full MNA
    residual (including the voltage constraints). The returned scale is formed
    only from node/KCL RHS entries, whose units are amperes.

    Args:
        mna_matrix: Fully stamped MNA matrix.
        rhs: Fully stamped MNA right-hand side.
        node_voltages: Candidate values for the leading node-voltage block.
        num_nodes: Size of the node-voltage block.
        tail_projector: Cached least-squares projector for ideal-source branch
            currents, when the circuit topology is unchanged.

    Returns:
        ``(residual_inf, current_rhs_scale)`` for convergence gating.
    """
    node_values = np.asarray(node_voltages, dtype=np.float64)
    if node_values.shape != (num_nodes,):
        raise ValueError(
            f"expected {num_nodes} node voltages, got {node_values.shape}"
        )
    matrix_size = int(mna_matrix.shape[0])
    iterate = np.zeros(matrix_size, dtype=np.float64)
    iterate[:num_nodes] = node_values

    num_branches = matrix_size - num_nodes
    if num_branches > 0:
        if tail_projector is None:
            incidence = np.asarray(mna_matrix[:num_nodes, num_nodes:].toarray()
                                   if issparse(mna_matrix)
                                   else mna_matrix[:num_nodes, num_nodes:])
            tail_projector = _branch_current_projector(incidence)
        if tail_projector.shape != (num_branches, num_nodes):
            raise ValueError(
                "tail projector shape does not match the MNA branch block"
            )
        node_balance = rhs[:num_nodes] - mna_matrix.dot(iterate)[:num_nodes]
        iterate[num_nodes:] = tail_projector.dot(node_balance)

    current_rhs = rhs[:num_nodes]
    current_scale = (
        float(np.max(np.abs(current_rhs))) if current_rhs.size else 0.0
    )
    return _mna_residual_inf(mna_matrix, rhs, iterate), current_scale


def _lm_augment(mna_matrix, lam: float):
    """Return a copy of ``mna_matrix`` with λ added to its diagonal.

    V6.4 Phase 6a — Levenberg-Marquardt damping. Adding ``λ·I`` to the
    MNA Jacobian biases the Newton step toward steepest-descent, which
    re-establishes descent in ‖F(x)‖ when a pure Newton step overshoots.
    The fixed point is unchanged: at convergence the step → 0 so the
    ``λ·I`` term contributes nothing to the accepted solution — LM only
    changes the *path*, never the converged answer.

    Args:
        mna_matrix: assembled MNA matrix (sparse LIL or dense). Not mutated.
        lam: non-negative damping parameter λ.

    Returns:
        A new matrix equal to ``mna_matrix + λ·I``, same type as input.
    """
    if issparse(mna_matrix):
        augmented = mna_matrix.tocsr().copy()
        augmented.setdiag(augmented.diagonal() + lam)
        return augmented
    augmented = mna_matrix.copy()
    n = augmented.shape[0]
    augmented[np.diag_indices(n)] += lam
    return augmented

# --- Module-level MOSFET helpers (used by both DCSolver and TransientSolver) ---

@functools.lru_cache(maxsize=None)
def _mosfet_types() -> tuple:
    """Return the supported BSIM-CMG and full-terminal NN MOSFET classes.

    The tuple is fixed once the model modules are importable, but this is
    called once per component per stamp — 4462 times in a 70-point NN DC
    sweep before V7.0.1, each re-running four ``try: import`` blocks.
    Memoized: the classes are module-level singletons, so the tuple is a
    process-lifetime constant.
    """
    types = []
    try:
        from pycircuitsim.models.mosfet_cmg import NMOS_CMG, PMOS_CMG
        types.extend([NMOS_CMG, PMOS_CMG])
    except ImportError:
        pass
    try:
        from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF, PMOS_DNF
        types.extend([NMOS_DNF, PMOS_DNF])
    except ImportError:
        pass
    try:
        from pycircuitsim.models.mosfet_bsimar_full import NMOS_TFF, PMOS_TFF
        types.extend([NMOS_TFF, PMOS_TFF])
    except ImportError:
        pass
    return tuple(types)


def _is_mosfet(component) -> bool:
    """Check if component is any MOSFET variant."""
    return isinstance(component, _mosfet_types())


def _has_non_linear(circuit: Circuit) -> bool:
    """Check if circuit contains non-linear components (MOSFETs)."""
    return any(_is_mosfet(c) for c in circuit.components)


def _topo_key(circuit: Circuit):
    """Cache key for component-membership scans (V7.2.0 Phase 4a).

    ``Circuit._topo_version`` is bumped by ``add_component`` and by every
    in-repo direct ``components`` mutation via ``invalidate_topology``;
    ``len(components)`` is belt-and-braces against an un-hooked mutation
    (every real add/remove pattern changes the length at the point where
    the next solve begins).
    """
    return (getattr(circuit, "_topo_version", None), len(circuit.components))


def _has_nn_device(circuit: Circuit) -> bool:
    """Check if a circuit contains a full-terminal NN device.

    Cached per topology state (Phase 4a) — this is called several times
    per NR iteration.
    """
    key = _topo_key(circuit)
    cached = getattr(circuit, "_pcs_has_nn_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    from pycircuitsim.models.mosfet_directnet_full import _FullTerminalNNBase
    val = any(isinstance(c, _FullTerminalNNBase) for c in circuit.components)
    circuit._pcs_has_nn_cache = (key, val)
    return val


def _nn_batch_devices(circuit: Circuit) -> List[Any]:
    """NN devices built with the opt-in batched evaluation (V7.7.9 P4).

    Cached per topology state; empty unless ``PYCIRCUITSIM_NN_BATCHED_DEVICES=1``
    was set when the devices were built.
    """
    key = _topo_key(circuit)
    cached = getattr(circuit, "_pcs_nn_batch_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = [c for c in circuit.components
           if getattr(c, "_batch_devices", False)]
    circuit._pcs_nn_batch_cache = (key, val)
    return val


def _prefetch_nn(
    circuit: Circuit,
    voltages: Dict[str, float],
    jacobian: bool = True,
) -> None:
    """Batch the NN evaluations the next stamping or value pass will read.

    V7.7.9 P4, opt-in. The solver owns when to batch; the model groups its
    devices by network and fills their evaluation caches, so the per-device
    stamps that follow are unchanged. A no-op without a batched device.
    """
    devices = _nn_batch_devices(circuit)
    if len(devices) < 2:
        return
    from pycircuitsim.models.mosfet_directnet_full import prefetch_batched
    prefetch_batched([(device, voltages) for device in devices], jacobian)


def _full_current_stamp(device: object) -> Optional[Callable[..., Any]]:
    """Return the device's full terminal-current stamp, when available."""
    return getattr(device, "get_terminal_stamp", None)


def _full_charge_stamp(device: object) -> Optional[Callable[..., Any]]:
    """Return the device's full terminal-charge stamp, when available."""
    return getattr(device, "get_charge_stamp", None)


def _has_full_terminal_nn_device(circuit: Circuit) -> bool:
    """Return whether the circuit contains a LEVEL=75/76 NN device."""
    key = _topo_key(circuit)
    cached = getattr(circuit, "_pcs_has_full_nn_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    try:
        from pycircuitsim.models.mosfet_directnet_full import NMOS_DNF, PMOS_DNF
        from pycircuitsim.models.mosfet_bsimar_full import NMOS_TFF, PMOS_TFF
        val = any(
            isinstance(component, (NMOS_DNF, PMOS_DNF, NMOS_TFF, PMOS_TFF))
            for component in circuit.components
        )
    except ImportError:
        val = False
    circuit._pcs_has_full_nn_cache = (key, val)
    return val


def _has_full_stamp_device(circuit: Circuit) -> bool:
    """Any device with the V7.5.0 full 4-terminal stamp (BSIM-CMG L72)?

    Cached per topology state like ``_has_nn_device`` — consulted by the
    oscillation-average acceptance gates each time NR exhausts.
    """
    key = _topo_key(circuit)
    cached = getattr(circuit, "_pcs_has_l72_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = any(_full_current_stamp(c) is not None for c in circuit.components)
    circuit._pcs_has_l72_cache = (key, val)
    return val


def _nn_limiter_clamping(circuit: Circuit) -> bool:
    """True while the opt-in V7.7.6 NN limiter clamps a device evaluation.

    Only a full-terminal NN device with ``PYCIRCUITSIM_NN_NR_LIMIT=1`` sets
    this; LEVEL=72 limiting keeps its own path, and with the knob off the
    result is always False.
    """
    if not _has_nn_device(circuit):
        return False
    from pycircuitsim.models.mosfet_directnet_full import _FullTerminalNNBase
    return any(
        isinstance(c, _FullTerminalNNBase) and c._nr_limited
        for c in circuit.components
    )


def nn_limiter_note(circuit: Circuit) -> str:
    """Suffix for a non-convergence message naming still-clamped NN inputs.

    Empty unless the opt-in V7.7.6 limiter clamped the last evaluation, in
    which case the returned iterate lies outside certified support: the
    failure is a support limit, not a trial-state excursion.
    """
    if not _nn_limiter_clamping(circuit):
        return ""
    from pycircuitsim.models.mosfet_directnet_full import _FullTerminalNNBase
    notes = [
        c._nr_clamp_note for c in circuit.components
        if isinstance(c, _FullTerminalNNBase) and c._nr_limited
    ]
    return f" (NN limiter still clamping {'; '.join(notes)})"


def _require_nn_caps(circuit: Circuit) -> None:
    """Tell every NN device that this analysis reads charge Jacobians.

    Only ``TransientSolver`` and ``ACSolver`` consume MOSFET
    capacitances. Marking them here lets a ``.dc`` / ``.op`` run skip the
    charge-surface autograd sweeps. A no-op for circuits with no NN device,
    and ``get_charge_stamp`` self-heals if another caller needs the matrix.
    """
    for component in circuit.components:
        require = getattr(component, "require_capacitance_jacobians", None)
        if callable(require):
            require()


def _stamp_mosfet_dc(
    mosfet,
    mna_matrix: np.ndarray,
    rhs: np.ndarray,
    node_map: Dict[str, int],
    voltages: Dict[str, float],
    gmin: float,
    limit: bool = True,
    diagnostics: Optional[Dict[str, Tuple[float, Dict[str, float], Dict[str, float]]]] = None,
) -> None:
    """Stamp MOSFET conductance and NR current source to MNA matrix.

    Shared by DCSolver._stamp_mosfet and TransientSolver._stamp_mosfet_transient.
    The NR linearization stamps the complete four-terminal current Jacobian and
    its equivalent current source.

    Devices exposing ``nr_limit_voltages`` (LEVEL=72; LEVEL=75/76 when the
    opt-in V7.7.6 NN limiter is on) are EVALUATED at the
    limited bias V0' that method returns, and the whole companion —
    conductances AND i_eq — linearizes about V0' (V7.5.0, SPICE-style
    damped limiting). The extrapolated line keeps the true derivative, so
    the fixed point is unchanged; the limiter is the identity for small
    steps, so circuits that never stray stamp bit-identically.
    ``limit=False`` (residual probes) evaluates at ``voltages`` as given.
    """
    limiter = getattr(mosfet, "nr_limit_voltages", None) if limit else None
    if limiter is not None:
        voltages = limiter(voltages)
        # Even the limited bias can defeat the OSDI internal-node solve
        # for some geometries. Bisect back toward the last evaluable
        # anchor until the model evaluates; the convergence guard sees
        # _nr_limited=True, so such an iteration is never accepted.
        for _ in range(8):
            try:
                mosfet.get_conductance(voltages)
                break
            except RuntimeError:
                retreat = mosfet.nr_retreat_voltages()
                if retreat is None:
                    raise
                voltages = retreat

    # Every supported MOSFET exposes the complete terminal-current companion.
    full_stamp = _full_current_stamp(mosfet)
    if full_stamp is None:
        raise TypeError(
            f"MOSFET {mosfet.name} does not expose get_terminal_stamp()"
        )
    i_out, g4 = full_stamp(voltages)
    if diagnostics is not None:
        # Observe the evaluated companion before GMIN is added. Never call a
        # compact model again merely to log a not-yet-limited Newton trial.
        diagnostics[mosfet.name] = (
            float(i_out[0]),
            {"gds": float(g4[0, 0]), "gm": float(g4[0, 1]), "gmb": float(g4[0, 3])},
            {node: float(voltages.get(node, 0.0)) for node in mosfet.nodes},
        )
    idx = [node_map.get(n) if n not in ("0", "GND") else None
           for n in mosfet.nodes]
    v_eval = [voltages.get(n, 0.0) for n in mosfet.nodes]
    # SPICE GMIN across d-s and both body junctions (d-b, s-b): keeps every
    # terminal row invertible when the device is off.
    for a, b in ((0, 2), (0, 3), (2, 3)):
        g4[a, a] += gmin
        g4[b, b] += gmin
        g4[a, b] -= gmin
        g4[b, a] -= gmin
    for terminal in range(4):
        row = idx[terminal]
        if row is None:
            continue
        i_eq = i_out[terminal]
        for column_index in range(4):
            i_eq -= g4[terminal, column_index] * v_eval[column_index]
            column = idx[column_index]
            if column is not None:
                mna_matrix[row, column] += g4[terminal, column_index]
        rhs[row] -= i_eq


def _nr_step_converged(
    deltas: np.ndarray,
    scale_a: np.ndarray,
    scale_b: np.ndarray,
    reltol: float,
    vntol: float,
) -> bool:
    """SPICE voltage convergence test, shared by the DC and transient loops.

    Per node: ``|dV| < VNTOL + RELTOL * max(|scale_a|, |scale_b|)``; any node
    at or above its threshold fails the iteration. The callers pass the two
    voltages the threshold is scaled from (the new iterate and the previous
    one), so this helper owns the formula and nothing else.
    """
    threshold = vntol + reltol * np.maximum(np.abs(scale_a), np.abs(scale_b))
    return bool(not np.any(deltas >= threshold))


#: V7.5.0 diagnostic: PYCIRCUITSIM_NR_TRACE=1 prints one line per NR
#: iteration (worst node, delta, active limiters) in the transient loop.
_NR_TRACE = os.environ.get("PYCIRCUITSIM_NR_TRACE", "0") == "1"


class DCSolver:
    """
    DC Solver for linear and non-linear circuits using Modified Nodal Analysis.

    The DCSolver constructs the MNA matrix and solves for the DC operating
    point of a circuit. It handles linear components (resistors, voltage
    sources, current sources) and non-linear components (MOSFETs) using
    Newton-Raphson iteration.

    Attributes:
        circuit: Circuit object containing components and topology
        tolerance: Convergence tolerance for Newton-Raphson
        max_iterations: Maximum Newton-Raphson iterations
    """

    def __init__(self, circuit: Circuit, tolerance: float = 1e-9, max_iterations: int = 50,
                 output_file: Optional[Path] = None, initial_guess: Optional[Dict[str, float]] = None,
                 logger: Optional[Logger] = None, use_source_stepping: bool = True,
                 source_stepping_steps: int = 20,
                 damping_factor: float = 1.0,
                 reltol: float = 1e-4, vntol: float = 1e-7, gmin: float = 1e-12,
                 use_gmin_stepping: bool = False, force_ic: bool = False,
                 dv_limit: Optional[float] = None,
                 nodesets: Optional[Dict[str, float]] = None):
        """
        Initialize the DC Solver.

        Args:
            circuit: Circuit object to solve
            tolerance: Convergence tolerance for Newton-Raphson (default: 1e-9)
            max_iterations: Maximum Newton-Raphson iterations (default: 50)
            output_file: Optional path to output log file (.lis file)
            initial_guess: Optional initial voltage guess for Newton-Raphson (dictionary of node->voltage)
            logger: Optional external Logger instance for logging (reuses existing logger)
            use_source_stepping: Enable source stepping homotopy (default: True)
            source_stepping_steps: Number of source stepping steps (default: 20)
            damping_factor: Initial damping factor for Newton-Raphson (default: 1.0, 0.5 = aggressive damping)
            reltol: Relative convergence tolerance (default: 1e-4, tighter than SPICE 1e-3)
            vntol: Absolute voltage tolerance (default: 1e-7 V, tighter than SPICE 1e-6)
            gmin: Minimum MOSFET channel conductance (SPICE GMIN, default: 1e-12 S)
            use_gmin_stepping: Enable DC GMIN stepping for bistable convergence (default: False)
            force_ic: Enforce .ic as voltage constraints, not just initial guess (default: False)
            dv_limit: Per-iteration, per-node |ΔV| trust-region cap in volts
                (default None = 0.1 V for full-terminal NN models and OFF for
                non-NN models). There is otherwise NO voltage limiting on the
                LEVEL=72 path: `mosfet_cmg.py` hands
                raw node voltages to OSDI, so one bad Newton step (measured:
                a 2 µA current source into a node still at the 1e-12 S gds
                floor asks for ΔV ≈ 2e6 V) reaches the compact model as
                `g=-505225 V` and OSDI's internal-node solve raises. Capping
                the step is SPICE's own answer to this. Full-terminal NN
                circuits cap at 0.1 V. A value here overrides that automatic
                cap.
                The cap changes the Newton PATH, not the fixed point.

                MEASURED DEAD END, kept here so it is not retried: also
                ramping the CURRENT sources with the source-stepping homotopy
                (source stepping scales only VoltageSource, so the full bias
                current is applied while the rails sit at 1/N of nominal) does
                NOT fix that blow-up on its own — the same OSDI raise comes
                back with g = -25261 V instead of -505225 V, i.e. 1/20 of the
                step, still 4 orders of magnitude past the rail. Limiting the
                step is the fix; scaling the excitation only rescales it.
            nodesets: SPICE ``.nodeset`` hints, node -> volts (default None).
                These are NOT an initial guess: NGSPICE (spice3 MODEINITFIX)
                holds each nodeset node with a 1 S Thevenin clamp to its
                target (diag += 1 S, rhs += value * 1 S), converges the
                clamped system, releases the clamps, and re-converges from
                there. Seeding Newton with the raw values instead lands in a
                different basin (measured V7.5.10: the AnalogGym Song_DACFC
                amplifier's .nodeset-as-guess start converges 0.457 V from
                NGSPICE's operating point — a dead-amplifier root — while
                clamp-then-release reproduces NGSPICE to 4e-7 V).
        """
        self.circuit = circuit
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.output_file = output_file
        self.logger = logger  # Use external logger if provided
        self._mosfet_log_values: Dict[str, Tuple[float, Dict[str, float], Dict[str, float]]] = {}
        self.initial_guess = initial_guess
        self.use_source_stepping = use_source_stepping
        self.source_stepping_steps = source_stepping_steps
        self.damping_factor = damping_factor
        self.reltol = reltol
        self.vntol = vntol
        self.gmin = gmin
        self.use_gmin_stepping = use_gmin_stepping
        self.force_ic = force_ic
        self.dv_limit = (
            _FULL_TERMINAL_NN_DV_LIMIT
            if dv_limit is None and _has_full_terminal_nn_device(circuit)
            else dv_limit
        )
        self.nodesets = nodesets
        # True while the clamped (MODEINITFIX) pre-solve is running, so the
        # released re-solve and the gmin-fallback recursion do not re-enter it.
        self._in_nodeset_clamp: bool = False
        self._owns_logger = False  # Track if we created the logger (for cleanup)
        # V5 Phase A retry-design: True if the last `solve()` reached
        # SPICE convergence AND the returned voltage vector is finite.
        # The simulation orchestrator inspects this to decide whether
        # to retry with GMIN stepping enabled.
        self._last_solve_converged: bool = False
        # V6.4.6 Phase 1: KCL-residual telemetry for the force_ic path so
        # the SRAM probe can gate acceptance on a TRUE convergence check
        # (the released solution's MNA residual) instead of a stale flag.
        # These are set only on the force_ic release path; they stay None
        # on every other solve so a test reading them can tell whether the
        # value is live.
        self._last_dc_residual: Optional[float] = None
        self._last_dc_resid_threshold: Optional[float] = None

    def __enter__(self):
        """
        Enter the context manager and initialize the logger.

        Returns:
            DCSolver instance
        """
        if self.logger is None and self.output_file:
            # Create new logger only if we don't have one and output_file is specified
            netlist_name = getattr(self.circuit, 'netlist', 'Unknown')
            self.logger = Logger(netlist_name, self.output_file)
            self.logger.__enter__()
            self._owns_logger = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Exit the context manager and close the logger.

        Args:
            exc_type: Exception type if an error occurred
            exc_val: Exception value if an error occurred
            exc_tb: Exception traceback if an error occurred
        """
        if self.logger and self._owns_logger:
            self.logger.__exit__(exc_type, exc_val, exc_tb)
        return False  # Don't suppress exceptions

    def solve(self, skip_header: bool = False) -> Dict[str, float]:
        """
        Solve the circuit for DC operating point.

        This method checks if the circuit contains non-linear components (MOSFETs).
        - If linear: constructs the MNA matrix and solves directly
        - If non-linear: uses Newton-Raphson iteration

        The MNA matrix has size (num_nodes + num_voltage_sources) x (num_nodes + num_voltage_sources).

        Args:
            skip_header: If True, skip logging header (for use in DC sweep)

        Returns:
            Dictionary mapping node names to voltage values (including ground at 0V)

        Raises:
            np.linalg.LinAlgError: If the circuit matrix is singular (unsolvable)
            RuntimeError: If Newton-Raphson fails to converge
        """
        # Log header and circuit summary if logger is available
        if self.logger and not skip_header:
            self.logger.log_header("DC Operating Point Analysis", {})
            num_nodes = len(self.circuit.get_nodes())
            num_vsources = self.circuit.count_voltage_sources()
            self.logger.log_circuit_summary(
                component_count=len(self.circuit.components),
                node_count=num_nodes,
                vsource_count=num_vsources
            )

        # Check if circuit has non-linear components
        has_non_linear = self._has_non_linear_components()

        if has_non_linear:
            # Use Newton-Raphson for non-linear circuits.
            #
            # `_solve_newton` restores the source-stepping ramp on its way out,
            # but only on the path that RETURNS: a raise (NR blow-up, singular
            # matrix, a compact model rejecting a wild voltage) leaves every
            # VoltageSource at 1/N of nominal. The next solve on the same
            # circuit then reads those as its "original" values and ramps them
            # DOWN AGAIN — measured on the AnalogGym amplifier bench: one
            # failed solve, and the following one converged happily with
            # vdd = 0.65/400 V. A silent wrong answer that survives across
            # every remaining point of a sweep, so the snapshot is restored
            # here on the exception path. The success path is untouched.
            if self.nodesets and not self._in_nodeset_clamp:
                self._presolve_nodesets()
            _saved_v = [(c, c.voltage) for c in self.circuit.components
                        if isinstance(c, VoltageSource)]
            try:
                solution = self._solve_newton()
            except BaseException:
                for _comp, _value in _saved_v:
                    _comp.voltage = _value
                raise
        else:
            # Direct solve for linear circuits
            solution = self._solve_linear()
            # Linear solve either succeeds or raises — if we got here,
            # converged.
            self._last_solve_converged = True

        return solution

    def _has_non_linear_components(self) -> bool:
        """Check if circuit contains non-linear components (MOSFETs)."""
        return _has_non_linear(self.circuit)

    def _presolve_nodesets(self) -> None:
        """SPICE ``.nodeset`` semantics: clamp, converge, release.

        spice3's MODEINITFIX phase stamps ``diag += 1 S`` and
        ``rhs += 1 S * value`` on every nodeset node until the clamped system
        converges, then floats the nodes and re-converges. The clamp is the
        Norton pair (1 Ohm to ground + value/1 Ohm injected), added as
        temporary components so the whole existing NR machinery (limiting,
        damping, dv_limit, the L72 gmin-ladder fallback) applies to the
        clamped solve unchanged.

        On success the clamped solution replaces ``initial_guess`` and the
        caller's normal (released) solve continues from it. On any failure the
        original guess is kept — a nodeset hint must never make a solve worse
        than it would have been without one.
        """
        from pycircuitsim.models.passive import (              # noqa: PLC0415
            Component, CurrentSource, Resistor)

        # Nodeset names resolve case-insensitively, as in NGSPICE; hints
        # naming no live node are ignored (NGSPICE warns and continues).
        actual = {node.lower(): node for node in self.circuit.get_nodes()}
        clamps: List[Component] = []
        targets: Dict[str, float] = {}
        for name, value in self.nodesets.items():
            node = actual.get(str(name).lower())
            if node is None:
                continue
            targets[node] = float(value)
            clamps.append(Resistor(f"_R_ns_{node}", [node, "0"], 1.0))
            clamps.append(CurrentSource(f"_I_ns_{node}", ["0", node],
                                        float(value)))
        if not clamps:
            return

        saved_guess = self.initial_guess
        guess = dict(saved_guess or {})
        guess.update(targets)
        self.initial_guess = guess
        self._in_nodeset_clamp = True
        for clamp in clamps:
            self.circuit.add_component(clamp)
        _saved_v = [(c, c.voltage) for c in self.circuit.components
                    if isinstance(c, VoltageSource)]
        try:
            clamped = self._solve_newton()
            finite = all(np.isfinite(v) and abs(v) < 1.0e10
                         for v in clamped.values())
            if finite:
                self.initial_guess = {n: v for n, v in clamped.items()
                                      if n not in ("0", "GND")}
            else:
                self.initial_guess = saved_guess
        except BaseException:                       # noqa: BLE001 -- hint only
            for _comp, _value in _saved_v:
                _comp.voltage = _value
            self.initial_guess = saved_guess
        finally:
            for clamp in clamps:
                self.circuit.components.remove(clamp)
            self.circuit.invalidate_topology()
            self._in_nodeset_clamp = False

    def _solve_linear(self) -> Dict[str, float]:
        """
        Solve linear circuit directly using MNA.

        Returns:
            Dictionary mapping node names to voltage values

        Raises:
            np.linalg.LinAlgError: If the circuit matrix is singular (unsolvable)
        """
        # Get circuit topology
        nodes = self.circuit.get_nodes()
        node_map = self.circuit.get_node_map()
        num_nodes = len(nodes)
        num_voltage_sources = self.circuit.count_voltage_sources()

        # Matrix size: num_nodes + num_voltage_sources
        matrix_size = num_nodes + num_voltage_sources

        # Initialize MNA matrix and RHS vector
        mna_matrix = _create_mna_matrix(matrix_size)
        rhs = np.zeros(matrix_size)

        # Stamp conductances (G matrix) and current sources (RHS)
        for component in self.circuit.components:
            component.stamp_conductance(mna_matrix, node_map)
            component.stamp_rhs(rhs, node_map)

        # Handle voltage sources (B and C matrices)
        self._stamp_voltage_sources(mna_matrix, rhs, node_map, num_nodes, voltages=None)

        # Solve the linear system
        try:
            solution = _solve_mna(mna_matrix, rhs)
        except np.linalg.LinAlgError as e:
            raise np.linalg.LinAlgError(
                f"Circuit is singular or unsolvable. Check for floating nodes or short circuits."
            ) from e

        # Extract node voltages from solution
        voltages = self._extract_voltages(solution, nodes)

        # Extract and store voltage source currents
        self._store_source_currents(solution, nodes)

        # Log iteration for linear circuit (single iteration)
        if self.logger:
            # Calculate device currents
            currents = {}
            for comp in self.circuit.components:
                try:
                    current = comp.calculate_current(voltages)
                    currents[comp.name] = current
                except (NotImplementedError, AttributeError):
                    # Skip components that don't support current calculation
                    pass

            # Create iteration info
            iter_info = IterationInfo(
                iteration=0,
                voltages=voltages.copy(),
                deltas={},  # No deltas for linear solve
                currents=currents,
                conductances={}  # No conductances for linear solve
            )
            self.logger.log_iteration(point_num=0, iter_info=iter_info)

            # Log convergence
            self.logger.log_convergence(
                point_num=0,
                converged=True,
                iterations=1,
                tolerance=0.0  # Linear solve has exact solution
            )

        return voltages

    def _apply_gmin_stepping(self, mna_matrix, node_map: Dict[str, int], gmin: float) -> None:
        """Add minimum conductance from each node to ground for convergence aid."""
        for node, idx in node_map.items():
            mna_matrix[idx, idx] += gmin

    def _solve_newton(self) -> Dict[str, float]:
        """
        Solve non-linear circuit using Newton-Raphson iteration.

        Features:
        - Source stepping homotopy for improved convergence
        - GMIN stepping (opt-in) for bistable circuits (SRAM latches)
        - Adaptive damping with supply-relative thresholds
        - Oscillation detection with averaged-solution acceptance
        - Hard .ic mode (force_ic) via temporary voltage source constraints

        Returns:
            Dictionary mapping node names to voltage values

        Raises:
            RuntimeError: If Newton-Raphson fails to converge
            np.linalg.LinAlgError: If the circuit matrix is singular
        """
        # Reset damping to default for each solve
        self.damping_factor = 1.0

        # V7.5.0: forget NR-limiting anchors from a previous solve — the
        # first iteration then evaluates at the (window-clamped) initial
        # guess, which for sweep continuations is the previous solution.
        for component in self.circuit.components:
            reset = getattr(component, "reset_nr_limits", None)
            if reset is not None:
                reset()

        # Get circuit topology
        nodes = self.circuit.get_nodes()
        node_map = self.circuit.get_node_map()
        num_nodes = len(nodes)

        # --- Force IC: add temporary voltage source constraints ---
        _ic_temp_sources: List[VoltageSource] = []
        if self.force_ic and self.initial_guess:
            # Find nodes already constrained by existing voltage sources
            vs_constrained = set()
            for comp in self.circuit.components:
                if isinstance(comp, VoltageSource):
                    if comp.nodes[1] in ("0", "GND"):
                        vs_constrained.add(comp.nodes[0])
                    elif comp.nodes[0] in ("0", "GND"):
                        vs_constrained.add(comp.nodes[1])
            # Add temp VS for IC nodes not already constrained
            for node_name, voltage in self.initial_guess.items():
                if (node_name not in ("0", "GND")
                        and node_name not in vs_constrained
                        and node_name in node_map):
                    vs = VoltageSource(f"_V_ic_{node_name}", [node_name, "0"], voltage)
                    self.circuit.components.append(vs)
                    _ic_temp_sources.append(vs)
            if _ic_temp_sources:
                self.circuit.invalidate_topology()

        num_voltage_sources = self.circuit.count_voltage_sources()
        matrix_size = num_nodes + num_voltage_sources
        tail_projector = _voltage_source_tail_projector(
            self.circuit, node_map, num_nodes, num_voltage_sources,
        )

        # Store original voltage source values for source stepping
        original_voltages = []
        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                original_voltages.append(component.voltage)

        # Estimate supply voltage for supply-relative damping threshold
        max_vs_voltage = max((abs(v) for v in original_voltages), default=1.0) or 1.0

        # --- GMIN stepping schedule ---
        # V5 Phase A retry-design (2026-05-07): reduced from the 4-level
        # schedule [1e-6, 1e-8, 1e-10, self.gmin] to a 2-level schedule
        # [1e-8, self.gmin] when retry is invoked. Source stepping is
        # tried once per level, so 4 levels x 5 steps = 20 NR sweeps per
        # GMIN-on solve, which dominated the verify wall-time when GMIN
        # was default-on. 2 levels keeps the homotopy useful for the
        # cells that need it (high-gain NN VTC trip-point overflow)
        # while halving the slow-path cost.
        if self.use_gmin_stepping:
            if _has_nn_device(self.circuit):
                # V5 Phase A 2-level schedule (NN VTC trip-point path) —
                # unchanged, so the NN retry cost stays what was measured.
                gmin_schedule = [1e-8, self.gmin]
            else:
                # V7.5.0 — BSIM-CMG hard starts (hot-temperature operating
                # points with forward body junctions) need a real homotopy:
                # a large node shunt nearly linearizes the first solve and
                # each decade walks the solution down by continuation, as
                # NGSPICE's dynamic gmin stepping does. The 2-level
                # schedule jumped from a solved 1e-8 world straight to
                # 1e-12 and lost the 125 C amplifier start.
                gmin_schedule = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7,
                                 1e-8, 1e-9, 1e-10, 1e-11, self.gmin]
        else:
            gmin_schedule = [self.gmin]

        voltages: Dict[str, float] = {}
        final_converged = False
        _gmin_last_good: Optional[Dict[str, float]] = None

        for gmin_level in gmin_schedule:
            # Source stepping: gradually increase voltage source values
            num_steps = self.source_stepping_steps if (self._has_non_linear_components() and self.use_source_stepping) else 1
            for step in range(num_steps):
                # Scale voltage sources
                scale = (step + 1) / num_steps
                vs_idx = 0
                for component in self.circuit.components:
                    if isinstance(component, VoltageSource):
                        component.voltage = original_voltages[vs_idx] * scale
                        vs_idx += 1

                # Initial guess
                if step == 0 and gmin_level == gmin_schedule[0]:
                    if self.initial_guess is not None:
                        voltages = {node: 0.0 for node in nodes}
                        for node, voltage in self.initial_guess.items():
                            if node in voltages:
                                voltages[node] = voltage
                    else:
                        voltages = {node: 0.0 for node in nodes}
                voltages["0"] = 0.0
                voltages["GND"] = 0.0

                # --- Adaptive damping state ---
                damping = 1.0
                prev_max_delta = float('inf')
                stuck_counter = 0
                voltage_history: List[Dict[str, float]] = []

                # V7.5.0: fresh NR-limiting anchors per NR sweep — a stale
                # anchor from a failed gmin level / source step distorts
                # the first evaluations of this one (see the transient
                # solver's reset for the measured failure mode).
                for component in self.circuit.components:
                    reset = getattr(component, "reset_nr_limits", None)
                    if reset is not None:
                        reset()

                # --- Levenberg-Marquardt damping state (Phase 6a) ---
                # lm_lambda is the current λ; prev_residual is ‖F(x)‖∞ at
                # the last accepted iterate. LM only engages when a Newton
                # step fails to reduce the residual.
                lm_lambda = 0.0
                prev_residual = float('inf')

                # V7.2.0 Phase 2d — per-iteration node state as a vector.
                # ``v_arr`` mirrors ``voltages[node] for node in nodes``
                # and is maintained by the update step below; the
                # VS-constrained set is topology-static, so it is built
                # once per source step, not once per NR iteration.
                n_nodes = len(nodes)
                v_arr = np.fromiter(
                    (voltages[nd] for nd in nodes), np.float64, n_nodes)
                vs_constrained_nodes = set()
                for component in self.circuit.components:
                    if isinstance(component, VoltageSource):
                        pos_node = component.nodes[0]
                        neg_node = component.nodes[1]
                        if neg_node == "0":
                            vs_constrained_nodes.add(pos_node)
                        elif pos_node == "0":
                            vs_constrained_nodes.add(neg_node)
                vs_mask = np.fromiter(
                    (nd in vs_constrained_nodes for nd in nodes),
                    bool, n_nodes)

                # Newton-Raphson iteration for this source step
                nr_converged = False
                max_change = 0.0
                for iteration in range(self.max_iterations // num_steps):
                    # Initialize MNA matrix and RHS vector
                    mna_matrix = _create_mna_matrix(matrix_size)
                    rhs = np.zeros(matrix_size)

                    # Stamp linear components (resistors, current sources)
                    for component in self.circuit.components:
                        if not _is_mosfet(component):
                            component.stamp_conductance(mna_matrix, node_map)
                            component.stamp_rhs(rhs, node_map)

                    # Stamp every MOSFET through its full terminal companion.
                    _prefetch_nn(self.circuit, voltages)
                    for component in self.circuit.components:
                        if _is_mosfet(component):
                            self._stamp_mosfet(
                                component, mna_matrix, rhs,
                                node_map, voltages,
                            )

                    # Handle voltage sources (B and C matrices)
                    self._stamp_voltage_sources(mna_matrix, rhs, node_map, num_nodes, voltages=voltages)

                    # Apply node-level GMIN (conductance from each node to ground)
                    if gmin_level > self.gmin:
                        self._apply_gmin_stepping(mna_matrix, node_map, gmin_level)

                    # V7.2.0 Phase 4a — one LIL→CSR conversion per
                    # iteration, shared by the residual, the solve, and
                    # the LM ladder (``tocsr`` on a CSR input is a
                    # no-op, so the callees are unchanged).
                    mna_solve = (
                        mna_matrix.tocsr() if issparse(mna_matrix)
                        else mna_matrix)
                    # Complete the node state with the ideal-source branch
                    # currents before measuring KCL. A zero branch tail makes
                    # the supply current look like nonlinear residual.
                    iter_residual, iter_rhs_scale = (
                        _mna_residual_at_node_voltages(
                            mna_solve, rhs, v_arr, n_nodes, tail_projector,
                        )
                    )

                    # Solve the MNA system
                    try:
                        solution = _solve_mna(mna_solve, rhs)
                    except (np.linalg.LinAlgError, RuntimeError) as e:
                        raise np.linalg.LinAlgError(
                            f"Circuit matrix is singular at source step {step + 1}, iteration {iteration + 1}. "
                            f"Check circuit topology or initial guess."
                        ) from e

                    # --- Levenberg-Marquardt damping (Phase 6a) ---
                    # If the residual did not decrease vs the previous
                    # accepted iterate, the pure Newton step overshot.
                    # Add λ·I to the Jacobian and re-solve, scaling λ ×10
                    # (Nielsen rule) until the candidate's residual
                    # improves; shrink λ ÷3 on acceptance. Sits ALONGSIDE
                    # the trust-region rail cap below — it does not
                    # replace it. The fixed point is unchanged: λ only
                    # reshapes the step direction, never the converged
                    # answer.
                    if (_has_nn_device(self.circuit)
                            and np.isfinite(prev_residual)
                            and iter_residual > prev_residual + 1e-30):
                        lm_lambda = lm_lambda if lm_lambda > 0.0 else 1e-9
                        for _ in range(8):
                            try:
                                cand = _solve_mna(_lm_augment(mna_solve, lm_lambda), rhs)
                            except (np.linalg.LinAlgError, RuntimeError):
                                lm_lambda *= 10.0
                                continue
                            cand_residual = _mna_residual_inf(mna_solve, rhs, cand)
                            if cand_residual < iter_residual:
                                solution = cand
                                break
                            lm_lambda *= 10.0
                        else:
                            # No λ in the ladder helped — keep the plain
                            # Newton step and let damping handle it.
                            lm_lambda = 0.0
                    else:
                        # Step accepted on its own merit — relax λ.
                        lm_lambda = lm_lambda / 3.0 if lm_lambda > 1e-12 else 0.0

                    # V5' trust-region: cap NN per-iteration |ΔV| at one supply rail to kill NR runaway.
                    # (Phase 2d: vectorised; same per-element arithmetic.)
                    #
                    # `dv_limit` opens the SAME cap to non-NN circuits (and
                    # overrides the rail for NN ones) — see __init__. With
                    # dv_limit None the cap value and the arithmetic below are
                    # exactly what they were, so the NN path is bit-identical.
                    if self.dv_limit is not None:
                        dv_cap = self.dv_limit
                    elif _has_nn_device(self.circuit):
                        dv_cap = max_vs_voltage
                    else:
                        dv_cap = None
                    if dv_cap is not None:
                        d_head = solution[:n_nodes] - v_arr
                        solution[:n_nodes] = np.where(
                            d_head > dv_cap,
                            v_arr + dv_cap,
                            np.where(
                                d_head < -dv_cap,
                                v_arr - dv_cap,
                                solution[:n_nodes]))

                    # Calculate deltas (undamped, for adaptive damping)
                    sol_head = solution[:n_nodes]
                    max_delta = (
                        float(np.max(np.abs(sol_head - v_arr)))
                        if n_nodes else 0.0)

                    if _NR_TRACE and n_nodes and (
                            iteration % 50 == 0
                            or iteration >= self.max_iterations // num_steps - 6):
                        worst_i = int(np.argmax(np.abs(sol_head - v_arr)))
                        limited = [c.name for c in self.circuit.components
                                   if getattr(c, "_nr_limited", False)]
                        print(f"[DCNR g={gmin_level:.0e}] it={iteration} "
                              f"node={nodes[worst_i]} v {v_arr[worst_i]:+.4f}->"
                              f"{sol_head[worst_i]:+.4f} dmax={max_delta:.3e} "
                              f"resid={iter_residual:.3e} lim={limited[:6]}")

                    # Track voltage history for oscillation detection
                    voltage_snapshot = dict(zip(nodes, sol_head))
                    voltage_history.append(voltage_snapshot)
                    if len(voltage_history) > 5:
                        voltage_history.pop(0)

                    # --- Adaptive damping ---
                    improvement_ratio = max_delta / (prev_max_delta + 1e-15)

                    if improvement_ratio > 0.9 and iteration > 15:
                        stuck_counter += 1
                        if stuck_counter >= 2:
                            damping = max(0.1, damping * 0.8)
                            stuck_counter = 0
                    elif improvement_ratio < 0.5:
                        damping = min(1.0, damping * 1.1)
                        stuck_counter = 0
                    else:
                        stuck_counter = 0

                    # Supply-relative large-delta damping
                    if max_delta > 0.5 * max_vs_voltage:
                        damping = min(damping, 0.5)
                    elif max_delta < 0.05 * max_vs_voltage:
                        damping = min(1.0, damping * 1.2)

                    prev_max_delta = max_delta
                    # Record this iterate's residual for the next LM
                    # descent test (Phase 6a).
                    prev_residual = iter_residual

                    # Update voltages with damping (Phase 2d: vectorised;
                    # VS-constrained nodes take the solution directly,
                    # free nodes the damped blend — same expressions).
                    new_v = np.where(
                        vs_mask, sol_head,
                        damping * sol_head + (1.0 - damping) * v_arr)
                    deltas_arr = np.abs(new_v - v_arr)
                    max_change = (
                        float(np.max(deltas_arr)) if n_nodes else 0.0)
                    voltages.update(zip(nodes, new_v))
                    v_arr = new_v

                    # Log iteration if logger is available
                    if self.logger:
                        currents = {}
                        conductances = {}
                        for comp in self.circuit.components:
                            try:
                                if _is_mosfet(comp):
                                    current, conductance, _ = self._mosfet_log_values[comp.name]
                                    currents[comp.name] = current
                                    conductances[comp.name] = conductance
                                    continue
                                current = comp.calculate_current(voltages)
                                currents[comp.name] = current
                            except (NotImplementedError, AttributeError):
                                pass

                        iter_info = IterationInfo(
                            iteration=iteration,
                            voltages=voltages.copy(),
                            deltas=dict(zip(nodes, deltas_arr)),
                            currents=currents,
                            conductances=conductances,
                            device_voltages={name: values[2]
                                             for name, values in self._mosfet_log_values.items()},
                        )
                        self.logger.log_iteration(point_num=0, iter_info=iter_info)

                    # Check convergence: SPICE-standard RELTOL + VNTOL
                    # (Phase 2d: vectorised — per node,
                    # threshold = vntol + reltol·max(|v_new|, |v_new−dv|),
                    # not converged if any dv ≥ threshold.)
                    if n_nodes:
                        all_converged = _nr_step_converged(
                            deltas_arr, new_v, new_v - deltas_arr,
                            self.reltol, self.vntol)
                    else:
                        all_converged = True

                    # --- Residual-norm acceptance OR-gate (Phase 6b) ---
                    # The SPICE |ΔV| test alone can declare a stalled
                    # iterate "converged" — small step, but the KCL
                    # residual is still large (a non-physical fixed
                    # point with no DC equilibrium — ring oscillator,
                    # saddle latch). Require the MNA residual to also be
                    # small. iter_residual is ‖b−A·v‖∞ at the pre-step
                    # iterate; when |ΔV| is tiny the post-step voltages
                    # equal that iterate, so it is a valid residual at
                    # the accepted point. This ADDS a gate; it never
                    # relaxes the SPICE criterion.
                    #
                    # The threshold is deliberately generous. A genuine
                    # non-physical fixed point has a residual comparable
                    # to a full device current (µA–mA). A converged
                    # iterate's residual is ‖A·Δ‖ which, at the high-gain
                    # inverter trip, is the tiny step Δ amplified by the
                    # ~20× MNA gain — still far below a device current.
                    # Gating on max(_RESID_ABS_FLOOR, 100·reltol·‖b‖∞)
                    # cleanly separates the two and never misfires on a
                    # SPICE-converged inverter point.
                    if all_converged and _has_nn_device(self.circuit):
                        resid_threshold = max(_RESID_ABS_FLOOR,
                                              100.0 * self.reltol * iter_rhs_scale)
                        if iter_residual > resid_threshold:
                            all_converged = False

                    # --- NR-limiting acceptance gate (V7.5.0) ---
                    # An iteration whose matrix was stamped about LIMITED
                    # device biases is a linear extrapolation, not the
                    # circuit: never declare convergence on it. The
                    # limiter is the identity near a true solution, so
                    # this only delays acceptance while limiting is live.
                    if all_converged:
                        for component in self.circuit.components:
                            if getattr(component, "_nr_limited", False):
                                all_converged = False
                                break

                    if all_converged:
                        if self.logger:
                            self.logger.log_convergence(
                                point_num=0,
                                converged=True,
                                iterations=iteration + 1,
                                tolerance=max_change
                            )
                        nr_converged = True
                        break

                # --- Oscillation detection (NR exhausted without converging) ---
                if not nr_converged and len(voltage_history) >= 3:
                    max_rel_variance = 0.0
                    avg_voltages: Dict[str, float] = {}
                    for node in nodes:
                        values = [s.get(node, 0.0) for s in voltage_history[-3:]]
                        avg_voltages[node] = sum(values) / 3.0
                        variance = max(values) - min(values)
                        v_abs = max(abs(v) for v in values) if values else 0.0
                        threshold = self.vntol + self.reltol * v_abs
                        max_rel_variance = max(max_rel_variance, variance / (threshold + 1e-30))

                    # V7.7.6: while an NN limiter clamps, the average is
                    # refused below anyway, and probing it would evaluate
                    # the NN at an unclamped trial state outside support.
                    if (max_rel_variance < 10.0
                            and not _nn_limiter_clamping(self.circuit)):
                        # Oscillating within tolerance — but only accept
                        # the averaged solution if it also satisfies the
                        # MNA residual test (Phase 6b). A small inter-
                        # iteration variance does not prove the average
                        # is a physical fixed point; an oscillator with
                        # no DC equilibrium can satisfy the variance test
                        # while ‖b−A·v‖ stays large. Re-stamp at the
                        # average and check the residual.
                        avg_residual = self._dc_residual_at(
                            avg_voltages, node_map, nodes, num_nodes,
                            matrix_size, gmin_level,
                        )
                        rhs_scale = avg_residual[1]
                        resid_threshold = max(_RESID_ABS_FLOOR, 100.0 * self.reltol * rhs_scale)
                        # V7.5.1: the KCL gate now also covers BSIM-CMG
                        # circuits — a quiet-but-garbage average that gets
                        # accepted poisons every later warm start (measured
                        # on the charge pump: one such commit at t~0 wedged
                        # the transient march at femtosecond scale forever).
                        residual_ok = (not (_has_nn_device(self.circuit)
                                            or _has_full_stamp_device(self.circuit))
                                       or avg_residual[0] <= resid_threshold)
                        # V7.5.0: never average-accept while NR limiting
                        # was clamping a device — the recent iterates are
                        # extrapolations, not near-solutions.
                        if residual_ok:
                            for component in self.circuit.components:
                                if getattr(component, "_nr_limited", False):
                                    residual_ok = False
                                    break
                        if residual_ok:
                            # Oscillating within tolerance — accept averaged solution
                            for node in nodes:
                                voltages[node] = avg_voltages[node]
                            voltages["0"] = 0.0
                            voltages["GND"] = 0.0
                            nr_converged = True

                # V7.5.0 — the verdict of a homotopy is its LAST level at
                # the true GMIN, full sources. The old sticky OR let an
                # intermediate gmin level mark the whole solve converged
                # even when the final level then diverged (observed on the
                # 125 C amplifier: flag True with nodes at -666 V).
                if step == num_steps - 1:
                    final_converged = nr_converged

            # GMIN continuation: use converged solution as initial guess
            # for the next level; a FAILED level restarts the next one
            # from the last good homotopy point instead of its own wreck.
            if final_converged:
                self.initial_guess = voltages.copy()
                _gmin_last_good = voltages.copy()
            elif _gmin_last_good is not None:
                voltages = _gmin_last_good.copy()
            if _NR_TRACE:
                vmax = max((abs(v) for k, v in voltages.items()
                            if k not in ("0", "GND")), default=0.0)
                print(f"[GMIN {gmin_level:.0e}] converged={final_converged} "
                      f"max|V|={vmax:.3f}")

        # Restore original voltage source values
        vs_idx = 0
        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                component.voltage = original_voltages[vs_idx]
                vs_idx += 1

        # --- Force IC cleanup ---
        # The solver pins the .ic nodes with temp V-sources, converges
        # (correctly railed), then removes the pins and re-solves
        # UNCONSTRAINED, warm-started at the railed result, returning that.
        #
        # V6.4.6 Phase 1 — probe-hardening (Step 1) ONLY. The early `return`
        # here means the `_last_solve_converged` set at the bottom of
        # `_solve_newton` is NEVER reached on this path → it was stale. The
        # SRAM `force_ic` acceptance then trusted that stale flag plus a
        # rail-proximity check, with NO KCL-residual gate, so a pinned-node
        # artifact could false-PASS (the top Goodhart risk of V6.4.6). We now
        # compute the *released* (unconstrained) solution's KCL residual and
        # set `_last_solve_converged` honestly (finite AND residual within
        # the 100·reltol·‖b‖∞ band), plus expose `_last_dc_residual` /
        # `_last_dc_resid_threshold` so the test gates on a TRUE convergence
        # check, not a stale flag.
        #
        # The plan's Phase-1 Step-2 constraint-continuation homotopy (Norton
        # soft-pin g:1→0, tracking the railed branch P0-A proved exists) was
        # built and KILLED here as a dead end: on ALL 4 techs the railed
        # branch undergoes a fold/turning-point near g*≈1e-5 S and the
        # continuation slides into the symmetric metastable point
        # (q≈qb≈0.60/0.68/0.73), 0/8 — identical to the one-shot release.
        # Root cause: the railed point is a fixed point of the residual
        # ‖b−A·x‖ (≈8.5e-5, P0-A) but is UNSTABLE under the full re-stamp NR
        # map x→A(x)⁻¹b(x). A single re-stamp solve seeded EXACTLY at the
        # literal rail jumps qb 0→0.159 V in one step: the OFF storage node
        # has near-zero conductance to ground, so the step Δqb=residual/g_qb
        # explodes as the soft-pin conductance vanishes. The series-resistor
        # fallback is the Norton dual (R=1/g) and folds at the same R*=1/g*.
        # No single schedule rails any tech → the homotopy was reverted; only
        # the Step-1 probe-hardening ships. See
        # results/v6_4_6/phase1_force_ic_recovery.md.
        if _ic_temp_sources:
            for vs in _ic_temp_sources:
                self.circuit.components.remove(vs)
            self.circuit.invalidate_topology()
            # Re-solve without IC constraints using constrained result as guess
            saved_force_ic = self.force_ic
            self.force_ic = False
            self.initial_guess = voltages.copy()
            num_voltage_sources = self.circuit.count_voltage_sources()
            matrix_size = num_nodes + num_voltage_sources
            try:
                voltages = self._solve_newton()
            finally:
                self.force_ic = saved_force_ic
            # Released-solution KCL residual + honest convergence flag (Step 1).
            residual_inf, rhs_scale = self._dc_residual_at(
                voltages, node_map, nodes, num_nodes, matrix_size, self.gmin)
            resid_threshold = max(
                _RESID_ABS_FLOOR, 100.0 * self.reltol * rhs_scale)
            finite_voltages = all(
                (np.isfinite(v) and abs(v) < 1.0e10)
                for v in voltages.values())
            residual_ok = residual_inf <= resid_threshold
            self._last_dc_residual = float(residual_inf)
            self._last_dc_resid_threshold = float(resid_threshold)
            self._last_solve_converged = bool(finite_voltages and residual_ok)
            return voltages

        # Extract and store voltage source currents from final operating point
        mna_matrix_final = _create_mna_matrix(matrix_size)
        rhs_final = np.zeros(matrix_size)

        for component in self.circuit.components:
            if not _is_mosfet(component):
                component.stamp_conductance(mna_matrix_final, node_map)
                component.stamp_rhs(rhs_final, node_map)

        _prefetch_nn(self.circuit, voltages)
        for component in self.circuit.components:
            if _is_mosfet(component):
                self._stamp_mosfet(component, mna_matrix_final, rhs_final, node_map, voltages)

        self._stamp_voltage_sources(mna_matrix_final, rhs_final, node_map, num_nodes, voltages=voltages)

        try:
            solution_final = _solve_mna(mna_matrix_final, rhs_final)
            self._store_source_currents(solution_final, nodes)
        except (np.linalg.LinAlgError, RuntimeError):
            pass

        # V5 Phase A retry-design: surface convergence + finite-output
        # status so the simulation orchestrator can decide whether to
        # retry with GMIN homotopy on. Bad outputs (NaN / Inf / >1e10)
        # also count as failures because the DC solver does not raise
        # on NR exhaustion — it just returns the last (possibly garbage)
        # voltage vector.
        finite_voltages = all(
            (np.isfinite(v) and abs(v) < 1.0e10)
            for v in voltages.values()
        )
        self._last_solve_converged = bool(final_converged and finite_voltages)

        # V7.5.0 — automatic GMIN-homotopy fallback for BSIM-CMG circuits.
        # A cold plain-NR start can fall into an extrapolation-made hole
        # (measured on the LDO loop bench: a 5 mA load drags the output
        # below ground before the error amp biases up, and NR locks into
        # a fake equilibrium at vo=-3.9 V). The wide gmin ladder walks in
        # from a nearly-linear world and recovers the physical branch
        # (worst node 0.0 V vs NGSPICE, 2.7 s). NN circuits keep their own
        # `_solve_dc_with_retry` orchestration unchanged.
        if (not self._last_solve_converged
                and not self.use_gmin_stepping
                and not getattr(self, "_in_gmin_fallback", False)
                and _has_full_stamp_device(self.circuit)):
            # The ladder replaces source stepping (two homotopies at once
            # just splits the NR budget 20 ways) and needs a real
            # iteration budget of its own. If the ladder ALSO fails, the
            # primary iterate is returned — the fallback must never
            # replace a near-solution with its own wreck. The convergence
            # flag stays honest either way.
            self._in_gmin_fallback = True
            prev_src = self.use_source_stepping
            prev_maxit = self.max_iterations
            self.use_gmin_stepping = True
            self.use_source_stepping = False
            self.max_iterations = max(200, prev_maxit)
            try:
                fallback_voltages = self.solve(skip_header=True)
                if self._last_solve_converged:
                    return fallback_voltages
                return voltages
            finally:
                self.use_gmin_stepping = False
                self.use_source_stepping = prev_src
                self.max_iterations = prev_maxit
                self._in_gmin_fallback = False

        return voltages

    def _stamp_mosfet(
        self,
        mosfet,
        mna_matrix: np.ndarray,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        voltages: Dict[str, float],
        limit: bool = True,
    ) -> None:
        """Stamp MOSFET conductance and NR current source to MNA matrix (DC)."""
        _stamp_mosfet_dc(mosfet, mna_matrix, rhs, node_map, voltages, self.gmin,
                         limit=limit,
                         diagnostics=self._mosfet_log_values if self.logger and limit else None)

    def _dc_residual_at(
        self,
        voltages: Dict[str, float],
        node_map: Dict[str, int],
        nodes: List[str],
        num_nodes: int,
        matrix_size: int,
        gmin_level: float,
    ) -> Tuple[float, float]:
        """Re-stamp the DC MNA system at ``voltages`` and return its residual.

        Phase 6b. Used to validate the oscillation-detection averaged
        solution: a small inter-iteration variance does not prove the
        averaged voltages are a physical fixed point. This re-stamps the
        full MNA system (linear + MOSFET + voltage sources) at the
        candidate voltages and reports the infinity-norm KCL residual.

        Args:
            voltages: candidate node-voltage dict.
            node_map: node-name → matrix-index map.
            nodes: ordered non-ground node names.
            num_nodes: number of non-ground nodes.
            matrix_size: full MNA dimension (nodes + voltage sources).
            gmin_level: GMIN level to stamp (matches the active homotopy step).

        Returns:
            ``(residual_inf, rhs_scale)`` — the residual ‖b−A·v‖∞ and the
            current-valued node-RHS norm used to scale its threshold.
        """
        mna = _create_mna_matrix(matrix_size)
        rhs = np.zeros(matrix_size)
        for component in self.circuit.components:
            if not _is_mosfet(component):
                component.stamp_conductance(mna, node_map)
                component.stamp_rhs(rhs, node_map)
        for component in self.circuit.components:
            if _is_mosfet(component):
                # limit=False: a residual probe wants the TRUE KCL residual
                # at the candidate voltages, and must not advance the
                # NR-limiting anchor of the surrounding solve.
                self._stamp_mosfet(component, mna, rhs, node_map, voltages,
                                   limit=False)
        self._stamp_voltage_sources(mna, rhs, node_map, num_nodes, voltages=voltages)
        if gmin_level > self.gmin:
            self._apply_gmin_stepping(mna, node_map, gmin_level)
        node_values = np.fromiter(
            (voltages[node] for node in nodes), np.float64, num_nodes,
        )
        return _mna_residual_at_node_voltages(
            mna, rhs, node_values, num_nodes,
            _voltage_source_tail_projector(
                self.circuit, node_map, num_nodes, matrix_size - num_nodes,
            ),
        )

    def _stamp_voltage_sources(
        self,
        mna_matrix: np.ndarray,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        num_nodes: int,
        voltages: Dict[str, float] = None,
    ) -> None:
        """
        Stamp voltage source equations to MNA matrix.

        For each voltage source, we add:
        - B matrix column: connection to node voltages
        - C matrix row: voltage constraint equation
        - RHS entry: voltage source value (for linear) or mismatch (for Newton-Raphson)

        The voltage source equation is: V_pos - V_neg = V_source
        For Newton-Raphson: delta_V_pos - delta_V_neg = V_source - (V_pos_old - V_neg_old)

        Args:
            mna_matrix: MNA matrix to modify (in-place)
            rhs: RHS vector to modify (in-place)
            node_map: Mapping from node names to matrix indices
            num_nodes: Number of non-ground nodes
            voltages: Current voltage estimate (for Newton-Raphson), None for linear solve
        """
        voltage_source_index = 0

        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                # Get voltage source nodes
                pos_node = component.nodes[0]  # Positive terminal
                neg_node = component.nodes[1]  # Negative terminal
                voltage = component.voltage

                # The row index for this voltage source's equation
                vs_row = num_nodes + voltage_source_index

                # Stamp B matrix (voltage source current flows into nodes)
                if pos_node != "0" and pos_node in node_map:
                    pos_idx = node_map[pos_node]
                    mna_matrix[vs_row, pos_idx] += 1.0
                    mna_matrix[pos_idx, vs_row] += 1.0

                if neg_node != "0" and neg_node in node_map:
                    neg_idx = node_map[neg_node]
                    mna_matrix[vs_row, neg_idx] -= 1.0
                    mna_matrix[neg_idx, vs_row] -= 1.0

                # Stamp voltage source value to RHS
                # Use direct voltage value for companion model consistency.
                # The companion model for MOSFETs solves for V directly,
                # so voltage sources should also use direct form.
                rhs[vs_row] = voltage

                # Move to next voltage source
                voltage_source_index += 1

    def _extract_voltages(self, solution: np.ndarray, nodes: List[str]) -> Dict[str, float]:
        """
        Extract node voltages from solution vector.

        The solution vector contains:
        - First num_nodes entries: node voltages
        - Remaining entries: voltage source currents

        Args:
            solution: Solution vector from np.linalg.solve
            nodes: List of non-ground node names

        Returns:
            Dictionary mapping node names to voltages (including ground)
        """
        voltages = {}

        # Extract node voltages (first num_nodes entries)
        for idx, node in enumerate(nodes):
            voltages[node] = float(solution[idx])

        # Add ground node (reference voltage)
        voltages["0"] = 0.0
        voltages["GND"] = 0.0

        return voltages

    def _store_source_currents(self, solution: np.ndarray, nodes: List[str]) -> None:
        """
        Extract and store voltage source currents from solution vector.

        The solution vector contains voltage source currents after the node voltages.
        This method extracts those currents and stores them in the VoltageSource objects
        so they can be retrieved via calculate_current().

        Args:
            solution: Solution vector from np.linalg.solve
            nodes: List of non-ground node names
        """
        num_nodes = len(nodes)
        vs_idx = 0

        # Iterate through circuit components to find voltage sources in order
        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                # Extract current from solution vector (after node voltages)
                current_idx = num_nodes + vs_idx
                if current_idx < len(solution):
                    current = float(solution[current_idx])
                    # Store current in the voltage source object
                    if hasattr(component, 'set_current'):
                        component.set_current(current)
                vs_idx += 1

    def __repr__(self) -> str:
        """String representation of the solver."""
        return (
            f"DCSolver(circuit={self.circuit}, "
            f"tolerance={self.tolerance}, "
            f"max_iterations={self.max_iterations})"
        )


class TransientSolver:
    """
    Transient Solver for time-domain analysis using Backward Euler integration.

    The TransientSolver performs time-domain simulation of circuits with capacitors.
    It uses the Backward Euler method to discretize capacitors into companion models
    (equivalent conductance and current source) at each timestep.

    Algorithm:
    1. Perform DC analysis at t=0 to find initial conditions
    2. For each timestep:
       a. Update capacitor companion models (G_eq = C/dt, I_eq = G_eq * V_prev)
       b. Solve DC circuit at current timestep
       c. Update capacitor voltages for next timestep
       d. Store results

    Attributes:
        circuit: Circuit object containing components and topology
        t_stop: Stop time for simulation in seconds
        dt: Timestep size in seconds
    """

    def __init__(self, circuit: Circuit, t_stop: float, dt: float,
                 initial_guess: Optional[Dict[str, float]] = None,
                 debug: bool = False,
                 use_gmin_stepping: bool = True,
                 gmin_initial: float = 1e-8,
                 gmin_final: float = 1e-12,
                 gmin_steps: int = 5,
                 use_pseudo_transient: bool = True,
                 pseudo_transient_steps: int = 3,
                 pseudo_transient_cap: float = 1e-12,
                 nr_tolerance: float = 1e-7,
                 reltol: float = 1e-4, vntol: float = 1e-7, gmin: float = 1e-12,
                 max_substeps: int = 1, lte_safety_factor: float = 0.5,
                 integration_method: str = 'auto',
                 dv_limit: Optional[float] = None,
                 refine_output: bool = False,
                 refine_max_dt: Optional[float] = None,
                 device_bypass: bool = True):
        """
        Initialize the Transient Solver.

        Args:
            circuit: Circuit object to simulate
            t_stop: Stop time for simulation in seconds
            dt: Timestep size in seconds (must be positive)
            initial_guess: Optional initial voltage guess from DC operating point
            debug: Enable debug logging for convergence diagnostics
            use_gmin_stepping: Enable Gmin stepping for difficult convergence (default: True)
            gmin_initial: Initial Gmin value for stepping (default: 1e-8 S)
            gmin_final: Final Gmin value (default: 1e-12 S)
            gmin_steps: Number of Gmin stepping steps (default: 5)
            use_pseudo_transient: Enable pseudo-transient initialization (default: True)
            pseudo_transient_steps: Number of initial timesteps with pseudo-capacitance (default: 3)
            pseudo_transient_cap: Artificial capacitance value in Farads (default: 1e-12 F)
            nr_tolerance: Newton-Raphson convergence tolerance (default: 1e-7 V)
            reltol: Relative convergence tolerance (default: 1e-4, tighter than SPICE 1e-3)
            vntol: Absolute voltage tolerance (default: 1e-7 V, tighter than SPICE 1e-6)
            gmin: Minimum MOSFET channel conductance (SPICE GMIN, default: 1e-12 S)
            max_substeps: Max LTE-adaptive sub-steps per output interval (1=disabled, default: 1)
            lte_safety_factor: LTE acceptance threshold (default: 0.5)
            integration_method: 'auto' (default) reproduces the historical
                ladder BE(first accepted piece) -> Trap -> BDF-2 on stiffness;
                'gear2' keeps BE for the first accepted piece and then pins
                Gear-2/BDF-2 for every later piece with the stiffness trip
                disabled — for decks carrying `.options method=gear maxord=2`,
                where trapezoid ringing corrupts slew/overshoot metrics.
            dv_limit: Per-iteration, per-node |ΔV| trust-region cap in volts,
                applied at EVERY timestep. ``None`` selects the automatic
                family cap described by ``DCSolver``.
            refine_output: V7.5.2 — LTE-driven local refinement ON THE
                OUTPUT AXIS (default False = OFF, byte-identical; env
                ``PYCIRCUITSIM_TRAN_REFINE=1`` also enables). The fixed
                output grid records only interval endpoints, so fast
                events between grid points (the AnalogGym charge pump's
                ±4 µA / ~10 ps switching-current spike) are invisible to
                any downstream ``.meas`` no matter how accurately the
                march resolved them — NGSPICE saves every LTE-accepted
                internal point, so its .meas sees the spike. When on:
                every committed march piece is emitted into the returned
                waveform (time axis becomes non-uniform; the fixed grid
                points all remain present exactly); PULSE source corners
                become breakpoints (piece boundaries land on them, the
                following piece restarts small and integrates BE, as
                NGSPICE restarts after a breakpoint — this is what stops
                trapezoidal corner ringing); and each committed piece is
                LTE-checked (trapezoidal 3rd-divided-difference estimate,
                NGSPICE TRTOL=7) with depth-1 rollback: a piece whose
                LTE exceeds tolerance is rejected, device charge/voltage
                histories restored, and re-marched with a smaller dt.
            device_bypass: whether this march may grant the opt-in V7.7.9 NN
                device bypass to devices built with
                ``PYCIRCUITSIM_NN_DEVICE_BYPASS=1`` (see ``solve``). Without
                such a device it has no effect. The pseudo-transient DC
                fallback passes False, so a DC result never depends on a
                transient-only knob.

        Raises:
            ValueError: If dt or t_stop is not positive, or integration_method
                is not one of {'auto', 'gear2'}
            NotImplementedError: If the circuit contains an Inductor (DC/AC
                only — a silent DC short in a transient run would be a wrong
                answer, so it must be loud)
        """
        if dt <= 0:
            raise ValueError(f"Timestep dt must be positive, got {dt}")
        if t_stop <= 0:
            raise ValueError(f"Stop time t_stop must be positive, got {t_stop}")
        if integration_method not in ('auto', 'gear2', 'trap'):
            raise ValueError(
                f"Unknown integration_method '{integration_method}'. "
                "Supported: 'auto' (BE->Trap->BDF-2 on stiffness), 'gear2', "
                "'trap' (BE step 1, trapezoid pinned, no stiffness switch)")

        from pycircuitsim.models.passive import Inductor
        for _component in circuit.components:
            if isinstance(_component, Inductor):
                raise NotImplementedError(
                    f"Inductor is DC/AC only; {_component.name} has no "
                    "transient companion model")

        self.circuit = circuit
        self.t_stop = t_stop
        self.dt = dt
        self.initial_guess = initial_guess
        self.debug = debug
        self.device_bypass = device_bypass

        # Transient stamps the MOSFET capacitances every NR iteration, so NN
        # devices must compute their full charge Jacobian. A `.dc` / `.op`
        # run never declares this requirement.
        _require_nn_caps(circuit)

        # Gmin stepping parameters
        self.use_gmin_stepping = use_gmin_stepping
        self.gmin_initial = gmin_initial
        self.gmin_final = gmin_final
        self.gmin_steps = gmin_steps

        # Pseudo-transient initialization parameters
        self.use_pseudo_transient = use_pseudo_transient
        self.pseudo_transient_steps = pseudo_transient_steps
        self.pseudo_transient_cap = pseudo_transient_cap

        # Newton-Raphson convergence tolerance
        self.nr_tolerance = nr_tolerance

        # SPICE-standard convergence parameters
        self.reltol = reltol
        self.vntol = vntol
        self.gmin = gmin

        # LTE adaptive sub-stepping parameters
        self.max_substeps = max_substeps
        self.lte_safety_factor = lte_safety_factor

        # Active internal timestep (may differ from self.dt during sub-stepping)
        self._current_dt = dt
        self._previous_dt: Optional[float] = None

        # Requested integrator policy ('auto' | 'gear2'); the per-step method
        # actually in force is self._integration_method below.
        self.integration_method = integration_method

        # Per-iteration explicit/automatic |ΔV| cap; see __init__ docs.
        self.dv_limit = (
            _FULL_TERMINAL_NN_DV_LIMIT
            if dv_limit is None and _has_full_terminal_nn_device(circuit)
            else dv_limit
        )

        # Integration method: 'be', 'trap', or 'bdf2'
        self._integration_method = 'be'

        # C6a — per-committed-step branch currents of every VoltageSource
        # (name -> array aligned with the returned "time" vector). Populated
        # by solve(); deliberately NOT added to solve()'s returned dict,
        # because run_transient builds its CSV columns from that dict.
        self.source_currents: Dict[str, np.ndarray] = {}

        # Voltage-source tail (solution[num_nodes:]) of the last accepted
        # sub-step solve, or None when the step was accepted without one.
        self._last_solution_tail: Optional[np.ndarray] = None

        # Store pseudo-capacitor references for cleanup
        self._pseudo_capacitors: List = []

        # V5 Phase A — A3: dt-halve fallback event log. Each entry is a
        # dict with {step, sub_idx, sim_time, halve_num, dt_before, dt_after,
        # error_msg}. Read by verification scripts after a transient run
        # to flag cells that needed >1 halving.
        self._dt_halve_events: List[Dict] = []

        # V7.5.2 — opt-in LTE-driven output refinement (see __init__ docs).
        self.refine_output = (refine_output or
                              os.environ.get("PYCIRCUITSIM_TRAN_REFINE",
                                             "0") == "1")
        # NGSPICE's transient truncation-error tolerance multiplier.
        self._refine_trtol = 7.0
        # V7.5.5 — NGSPICE's tmax rule for the refine march: dctran never
        # takes a step larger than min(tstep, span/50) NO MATTER what its
        # (deliberately loose) LTE would allow, and that ceiling is what
        # keeps fast features resolved on a strided output grid. Callers
        # marching a strided grid (sub_dt = stride·tstep) pass the NATIVE
        # tstep-based cap here; None keeps the sub_dt-only cap. Refine
        # mode only — the fixed-grid path never reads it.
        _env_maxdt = os.environ.get("PYCIRCUITSIM_TRAN_REFINE_MAXDT", "")
        self._refine_max_dt: Optional[float] = (
            refine_max_dt if refine_max_dt is not None
            else (float(_env_maxdt) if _env_maxdt else None))
        # V7.5.5 — opt-in per-piece march trace (diagnostic, refine mode
        # only): JSONL rows (t_k, piece_dt, r_voltage, r_charge, nr_iters,
        # rejected, charge_argmax_device) written to the given path.
        self._refine_trace_path = os.environ.get(
            "PYCIRCUITSIM_REFINE_TRACE", "")

    def _collect_breakpoints(self) -> List[float]:
        """PULSE source corner times in (0, t_stop), sorted, coalesced.

        Corners per period k: td + k*per + {0, tr, tr+pw, tr+pw+tf} — the
        four slope discontinuities of the PULSE waveform. Only used by the
        refine_output mode; a deck without PULSE sources yields [].

        Corners closer than ``_breakpoint_min_break()`` are coalesced onto
        one time, as NGSPICE's CKTbreakSet does with CKTminBreak. The SAME
        nominal instant computed from two different sources' (td, k·per)
        float paths lands ~1 ulp apart (measured on the charge pump: two
        40.01 ns corners 6.7e-24 s apart) — kept distinct, the pair
        collapses the corner-restart gap and the V7.5.5 guard window to
        attoseconds, so the guard never engages where the switching spike
        lives.
        """
        from pycircuitsim.models.passive import (PulseVoltageSource,
                                                 PulseCurrentSource)
        bps: set = set()
        for c in self.circuit.components:
            if not isinstance(c, (PulseVoltageSource, PulseCurrentSource)):
                continue
            corners = (0.0, c.tr, c.tr + c.pw, c.tr + c.pw + c.tf)
            k = 0
            while c.td + k * c.per < self.t_stop:
                for corner in corners:
                    t = c.td + k * c.per + corner
                    if 0.0 < t < self.t_stop:
                        bps.add(t)
                k += 1
        min_break = self._breakpoint_min_break()
        merged: List[float] = []
        for t in sorted(bps):
            if merged and t - merged[-1] < min_break:
                continue
            merged.append(t)
        return merged

    def _breakpoint_min_break(self) -> float:
        """NGSPICE's CKTminBreak: 5e-5 of the max step (our output dt).

        Doubles as the on-breakpoint match tolerance in the refine march.
        The output-grid time is an accumulated sum while a corner is
        td + k·per + corner, so the same nominal instant differs by ~1 ulp
        (~1e-23 s at 40 ns) between the two; an EXACT <= comparison misses
        the corner, skipping the BE restart and the corner guard, and the
        march then crosses the whole source edge in one accepted piece
        (measured on the charge pump: an 8.6 ps piece across the 10 ps
        fall, up_imin fabricated 46% deep). 5e-5·dt is orders above the
        dust and orders below any restart scale (2^-6·dt).
        """
        return 5.0e-5 * self.dt

    def _snapshot_tran_state(self) -> List[tuple]:
        """Depth-1 snapshot of every device's committed transient history.

        Captures exactly the state the commit path mutates (Capacitor
        ``update_voltage``: v_prev/v_prev2/_i_prev; MOSFET
        ``update_charge_state``: _q_prev/_q_prev2/_v_prev_tran/_i_prev_*),
        so a piece rejected on LTE can be un-committed. Refine mode only.
        """
        snap: List[tuple] = []
        for c in self.circuit.components:
            if isinstance(c, Capacitor):
                snap.append((c, "cap", c.v_prev, c.v_prev2, c._i_prev))
            elif _is_mosfet(c) and hasattr(c, "update_charge_state"):
                qp = getattr(c, "_q_prev", None)
                qp2 = getattr(c, "_q_prev2", None)
                vpt = getattr(c, "_v_prev_tran", None)
                snap.append((
                    c, "mos",
                    qp.copy() if qp is not None else None,
                    qp2.copy() if qp2 is not None else None,
                    vpt.copy() if vpt is not None else None,
                    getattr(c, "_i_prev_gate", 0.0),
                    getattr(c, "_i_prev_drain", 0.0),
                    getattr(c, "_i_prev_source", 0.0),
                    getattr(c, "_i_prev_bulk", 0.0)))
        return snap

    def _restore_tran_state(self, snap: List[tuple]) -> None:
        """Undo one committed piece (see _snapshot_tran_state)."""
        for entry in snap:
            c, kind = entry[0], entry[1]
            if kind == "cap":
                c.v_prev, c.v_prev2, c._i_prev = entry[2], entry[3], entry[4]
            else:
                (c._q_prev, c._q_prev2, c._v_prev_tran, c._i_prev_gate,
                 c._i_prev_drain, c._i_prev_source, c._i_prev_bulk) = entry[2:]

    def _refine_lte_ratio(self, hist: List[tuple], t_new: float,
                          v_new: np.ndarray) -> float:
        """Worst-node LTE / (TRTOL·tol) for the candidate point.

        Trapezoidal per-step LTE = (h³/12)·|v'''|, with v''' estimated as
        6× the third divided difference over the last three ACCEPTED fine
        points plus the candidate (non-uniform spacing handled exactly).
        Ratio > 1 means the piece exceeds NGSPICE-equivalent truncation
        tolerance (TRTOL=7) and should be re-marched with a smaller dt.
        """
        (t0, v0), (t1, v1), (t2, v2) = hist[-3], hist[-2], hist[-1]
        h = t_new - t2
        if h <= 0.0:
            return 0.0
        dd01 = (v1 - v0) / (t1 - t0)
        dd12 = (v2 - v1) / (t2 - t1)
        dd23 = (v_new - v2) / h
        dd012 = (dd12 - dd01) / (t2 - t0)
        dd123 = (dd23 - dd12) / (t_new - t1)
        dd0123 = np.abs(dd123 - dd012) / (t_new - t0)
        lte = 0.5 * h ** 3 * dd0123          # (h³/12)·|6·DD3|
        tol = self._refine_trtol * (
            self.reltol * np.maximum(np.abs(v_new), np.abs(v2)) + self.vntol)
        return float(np.max(lte / tol))

    # V7.5.3 — tolerance constants for the per-device charge-state LTE test
    # (NGSPICE CKTterr shape): ABSTOL is the current-dimension floor, CHGTOL
    # the charge-dimension floor of the loosener term. NGSPICE's stock
    # CHGTOL=1e-14 C is calibrated for pF-scale board circuits; a FinFET
    # terminal charge is ~1e-16 C, so the stock floor over-loosens the test
    # by ~100x and it never binds (measured: charge pump up_imin unchanged).
    # 1e-18 C sits below the device charge scale, letting the physical
    # RELTOL*|q|/h term govern while still flooring near-zero charge states
    # (1e-17 left the charge pump's up_imin at 2.06 %, a hair over the gate).
    _REFINE_ABSTOL_I = 1e-12
    _REFINE_CHGTOL = 1e-18

    # V7.5.5 — CKTterr's per-method error coefficient for the (order+1)-th
    # divided difference (ngspice cktterr.c: trapCoeff/gearCoeff indexed by
    # order-1). NGSPICE deliberately uses the RAW divided difference as the
    # derivative estimate — NOT the textbook q''' ≈ 6·DD3 — so its order-2
    # charge test is 6× (trap) / 2.25× (gear2) looser than the V7.5.3 form
    # this replaces (which was, exactly, NGSPICE's ORDER-1 coefficient 0.5
    # applied to order-2 marches).
    _CKTTERR_FACTOR = {"be": 0.5, "trap": 1.0 / 12.0, "bdf2": 2.0 / 9.0}

    def _refine_charge_lte_ratio(self, hist: List[tuple], t_new: float,
                                 q_new: np.ndarray, i_new: np.ndarray,
                                 factor: float) -> float:
        """Worst charge-state LTE / (TRTOL·tol) for one device's candidate.

        NGSPICE CKTterr, exactly: the charge-state truncation error as a
        current, ``err_i = factor·h²·|DD3|`` with ``factor`` the method's
        cktterr.c coefficient (see :data:`_CKTTERR_FACTOR`), compared
        against ``tol = max(ABSTOL + RELTOL·max(|i_new|,|i_prev|),
        RELTOL·max(|q_new|,|q_prev|,CHGTOL)/h)``. The second term is
        NGSPICE's loosener: at timesteps small enough that the third
        divided difference is NR-noise-dominated it grows as 1/h and
        switches the test off — the branch-current-LTE dead end
        (CHANGELOG §V7.5.2, dt-independent noise d³ → 4096-piece thrash)
        is exactly what it prevents. ``hist`` holds the last three
        ACCEPTED (t, q[4], i[4]) entries in terminal order [g, d, s, b].
        Because err_i scales as h², the matching timestep suggestion is
        ``h·r^(-1/2)`` (CKTterr's order-2 sqrt), not the voltage test's
        cube root.
        """
        (t0, q0, _), (t1, q1, _), (t2, q2, i2) = hist[-3], hist[-2], hist[-1]
        h = t_new - t2
        if h <= 0.0:
            return 0.0
        dd01 = (q1 - q0) / (t1 - t0)
        dd12 = (q2 - q1) / (t2 - t1)
        dd23 = (q_new - q2) / h
        dd012 = (dd12 - dd01) / (t2 - t0)
        dd123 = (dd23 - dd12) / (t_new - t1)
        dd0123 = np.abs(dd123 - dd012) / (t_new - t0)
        err_i = factor * h ** 2 * dd0123
        tol = np.maximum(
            self._REFINE_ABSTOL_I
            + self.reltol * np.maximum(np.abs(i_new), np.abs(i2)),
            self.reltol * np.maximum(
                np.maximum(np.abs(q_new), np.abs(q2)),
                self._REFINE_CHGTOL) / h)
        return float(np.max(err_i / (self._refine_trtol * tol)))

    def _has_non_linear_components(self) -> bool:
        """Check if circuit contains non-linear components (MOSFETs)."""
        return _has_non_linear(self.circuit)

    def _has_nn_devices(self) -> bool:
        """Return True if the circuit contains a full-terminal NN device.

        Used to gate the V5 Phase A dt-halve fallback so
        BSIM-CMG (LEVEL=72) transients keep their existing behaviour.
        """
        return _has_nn_device(self.circuit)

    def _add_pseudo_capacitors(self) -> None:
        """Add pseudo-capacitors scaled to circuit capacitance for initialization."""
        from pycircuitsim.models.passive import Capacitor

        # Auto-detect max circuit capacitance
        max_circuit_cap = 0.0
        for component in self.circuit.components:
            if isinstance(component, Capacitor) and not component.name.startswith("_pseudo_"):
                max_circuit_cap = max(max_circuit_cap, component.capacitance)

        # Scale pseudo-cap: 5x the largest circuit cap, or use user-specified value
        if max_circuit_cap > 0 and self.pseudo_transient_cap > 10 * max_circuit_cap:
            effective_cap = 5.0 * max_circuit_cap
            if self.debug:
                print(f"  Auto-scaling pseudo-cap: {self.pseudo_transient_cap:.2e} -> "
                      f"{effective_cap:.2e} (5x max circuit cap {max_circuit_cap:.2e})")
        else:
            effective_cap = self.pseudo_transient_cap

        nodes = self.circuit.get_nodes()
        pseudo_cap_idx = 0
        for node in nodes:
            cap = Capacitor(f"_pseudo_{pseudo_cap_idx}", [node, "0"], effective_cap)
            self.circuit.components.append(cap)
            self._pseudo_capacitors.append(cap)
            pseudo_cap_idx += 1
        if self._pseudo_capacitors:
            self.circuit.invalidate_topology()

    def _remove_pseudo_capacitors(self) -> None:
        """
        Remove pseudo-capacitors added for pseudo-transient initialization.
        """
        for cap in self._pseudo_capacitors:
            if cap in self.circuit.components:
                self.circuit.components.remove(cap)
        if self._pseudo_capacitors:
            self.circuit.invalidate_topology()
        self._pseudo_capacitors.clear()

    def _apply_gmin_stepping(self, mna_matrix: np.ndarray, node_map: Dict[str, int], gmin: float) -> None:
        """
        Apply Gmin stepping by adding minimum conductance to all nodes.

        Args:
            mna_matrix: MNA matrix to modify (in-place)
            node_map: Mapping from node names to matrix indices
            gmin: Current Gmin value to apply
        """
        # Add gmin from each non-ground node to ground
        for node, idx in node_map.items():
            mna_matrix[idx, idx] += gmin

    def _solve_timestep_newton(self, *args: Any, **kwargs: Any) -> Dict[str, float]:
        """Solve one timestep; grants the opt-in lagged Jacobian (V7.7.9 P5).

        Devices built with ``PYCIRCUITSIM_NN_LAGGED_JACOBIAN=1`` may stamp
        the first Newton iteration with their last computed Jacobian. The
        permission is always withdrawn on exit, including on failure, so no
        later consumer can read a lagged Jacobian. Without such a device
        this is a plain call.
        """
        lag_devices = [
            component for component in self.circuit.components
            if getattr(component, "_lag_jacobian", False)]
        self._lag_devices = lag_devices
        if not lag_devices:
            return self._newton_timestep(*args, **kwargs)
        for device in lag_devices:
            device.permit_lagged_jacobian(True)
        try:
            return self._newton_timestep(*args, **kwargs)
        finally:
            for device in lag_devices:
                device.permit_lagged_jacobian(False)

    def _charge_coefficient(self, mosfet: Any) -> float:
        """dq-to-current factor of the charge companion this piece stamps.

        Mirrors the method selection in ``_stamp_mosfet_transient``; zero
        when that stamp is skipped because no charge history exists yet.
        """
        if getattr(mosfet, "_q_prev", None) is None:
            return 0.0
        dt = self._current_dt
        method = getattr(self, "_integration_method", "trap")
        if method == "bdf2" and getattr(mosfet, "_q_prev2", None) is not None:
            return bdf2_coefficients(dt, self._previous_dt)[0]
        if method in ("trap", "bdf2"):
            return 2.0 / dt
        return 1.0 / dt

    def _newton_timestep(
        self,
        nodes: List[str],
        node_map: Dict[str, int],
        num_nodes: int,
        num_voltage_sources: int,
        initial_voltages: Dict[str, float],
        time: float,
        step_index: int = 0,
        use_gmin: bool = True
    ) -> Dict[str, float]:
        """
        Solve circuit at a single timestep using Newton-Raphson iteration.

        This method is used for non-linear circuits (with MOSFETs).
        It iteratively linearizes the circuit equations until convergence.

        Args:
            nodes: List of non-ground node names
            node_map: Mapping from node names to matrix indices
            num_nodes: Number of non-ground nodes
            num_voltage_sources: Number of voltage sources
            initial_voltages: Initial voltage guess from previous timestep
            time: Current simulation time
            step_index: Current timestep index (for Gmin stepping)

        Returns:
            Dictionary mapping node names to voltage values

        Raises:
            RuntimeError: If Newton-Raphson fails to converge
        """
        # Matrix size: num_nodes + num_voltage_sources
        matrix_size = num_nodes + num_voltage_sources

        # C6a — drop any tail from an earlier sub-step so a failed/averaged
        # solve can never commit stale branch currents.
        self._last_solution_tail = None

        # V7.5.0: fresh NR-limiting anchors for THIS solve. An anchor left
        # at the limiting window by a failed attempt would distort the
        # first evaluations of the retry near the (good) starting point,
        # and the charge companion amplifies any eval distortion by 1/dt —
        # measured as ~1e2 A phantom residuals at the operating point.
        for component in self.circuit.components:
            reset = getattr(component, "reset_nr_limits", None)
            if reset is not None:
                reset()

        # Use previous timestep's voltages as initial guess
        voltages = initial_voltages.copy()

        # Newton-Raphson parameters (aligned with DC solver)
        tolerance = self.nr_tolerance
        max_iterations = 200  # Increased from 100 for difficult convergence

        # Calculate Gmin value for this timestep (if enabled)
        gmin = self.gmin_final
        if use_gmin and self.use_gmin_stepping and step_index < self.gmin_steps:
            # Exponential decay from gmin_initial to gmin_final
            alpha = step_index / (self.gmin_steps - 1) if self.gmin_steps > 1 else 1.0
            gmin = self.gmin_initial * (1 - alpha) + self.gmin_final * alpha
            if self.debug:
                print(f"  Gmin stepping: step {step_index}, gmin = {gmin:.2e}")

        # Start with full damping (no damping); reduce if needed during iteration
        damping = 1.0

        # Track previous max_delta for adaptive damping
        prev_max_delta = float('inf')
        stuck_counter = 0  # Count iterations with minimal improvement

        # --- Levenberg-Marquardt damping state (Phase 6a) ---
        lm_lambda = 0.0
        prev_residual = float('inf')

        # Track recent voltages for oscillation detection
        voltage_history = []

        # Debug: Track convergence behavior (if enabled)
        debug_log = [] if self.debug else None

        # V7.2.0 Phase 2d — per-iteration node state as a vector (see
        # the DC loop); the VS-constrained set is topology-static, so it
        # is built once per timestep, not once per NR iteration.
        n_nodes = len(nodes)
        v_arr = np.fromiter(
            (voltages[nd] for nd in nodes), np.float64, n_nodes)
        tail_projector = _voltage_source_tail_projector(
            self.circuit, node_map, n_nodes, num_voltage_sources,
        )
        vs_constrained_nodes = set()
        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                pos_node = component.nodes[0]
                neg_node = component.nodes[1]
                # If one terminal is ground, the other is constrained
                if neg_node == "0":
                    vs_constrained_nodes.add(pos_node)
                elif pos_node == "0":
                    vs_constrained_nodes.add(neg_node)
        vs_mask = np.fromiter(
            (nd in vs_constrained_nodes for nd in nodes), bool, n_nodes)

        # V7.5.1 — fail-fast bookkeeping. A step that is going to fail
        # used to burn all `max_iterations` before the adaptive march cut
        # dt; on switching edges (charge pump) that is hundreds of
        # 200-iteration NR runs per edge. Track the best |ΔV| seen in a
        # trailing window; a stagnant far-from-converged iterate bails to
        # the dt-cut early. Failure-path only: any iterate still making
        # 2x progress per window — and any within 100x of tolerance — is
        # untouched, so converging trajectories are bit-identical.
        _ff_window = 30
        _ff_best = float("inf")
        _ff_best_at = 0

        lag_devices = getattr(self, "_lag_devices", ())
        for iteration in range(max_iterations):
            if iteration == 1:
                # V7.7.9 P5: only the first iteration may stamp a lagged
                # Jacobian; every later stamp is a fresh evaluation.
                for device in lag_devices:
                    device.permit_lagged_jacobian(False)

            # Build MNA matrix and RHS
            mna_matrix = _create_mna_matrix(matrix_size)
            rhs = np.zeros(matrix_size)

            # Stamp linear components (resistors, capacitors)
            for component in self.circuit.components:
                if not _is_mosfet(component):
                    component.stamp_conductance(mna_matrix, node_map)
                    self._stamp_component_rhs(component, rhs, node_map, time)

            # Stamp voltage sources (with time-varying support)
            self._stamp_voltage_sources(mna_matrix, rhs, node_map, num_nodes, time, voltages)

            # Stamp every MOSFET through its full current/charge companion.
            _prefetch_nn(self.circuit, voltages)
            for component in self.circuit.components:
                if _is_mosfet(component):
                    self._stamp_mosfet_transient(
                        component, mna_matrix, rhs, node_map, voltages,
                    )

            # Apply Gmin stepping (if enabled)
            if gmin > self.gmin_final:
                self._apply_gmin_stepping(mna_matrix, node_map, gmin)

            # V7.2.0 Phase 4a — one LIL→CSR conversion per iteration,
            # shared by the residual, the solve, and the LM ladder.
            mna_solve = (
                mna_matrix.tocsr() if issparse(mna_matrix) else mna_matrix)
            # Complete the node state with ideal-source branch currents before
            # measuring the nonlinear KCL residual (DC uses the same helper).
            iter_residual, iter_rhs_scale = _mna_residual_at_node_voltages(
                mna_solve, rhs, v_arr, n_nodes, tail_projector,
            )

            # Solve for voltage updates
            try:
                solution = _solve_mna(mna_solve, rhs)
            except (np.linalg.LinAlgError, RuntimeError):
                raise RuntimeError(
                    f"Circuit matrix is singular at t={time:.6e}s during Newton-Raphson iteration {iteration+1}"
                )

            # --- Levenberg-Marquardt damping (Phase 6a) ---
            # When the residual fails to decrease, the Newton step
            # overshot — add λ·I to the Jacobian and re-solve, scaling λ
            # ×10 (Nielsen rule) until the candidate residual improves,
            # ÷3 on acceptance. Sits alongside the trust-region rail cap
            # below; the fixed point is unchanged.
            if (_has_nn_device(self.circuit)
                    and np.isfinite(prev_residual)
                    and iter_residual > prev_residual + 1e-30):
                lm_lambda = lm_lambda if lm_lambda > 0.0 else 1e-9
                for _ in range(8):
                    try:
                        cand = _solve_mna(_lm_augment(mna_solve, lm_lambda), rhs)
                    except (np.linalg.LinAlgError, RuntimeError):
                        lm_lambda *= 10.0
                        continue
                    cand_residual = _mna_residual_inf(mna_solve, rhs, cand)
                    if cand_residual < iter_residual:
                        solution = cand
                        break
                    lm_lambda *= 10.0
                else:
                    lm_lambda = 0.0
            else:
                lm_lambda = lm_lambda / 3.0 if lm_lambda > 1e-12 else 0.0

            # V5' trust-region: cap NN per-iteration |ΔV| at one supply rail to kill NR runaway.
            # (Phase 2d: vectorised; same per-element arithmetic.)
            #
            # `dv_limit` opens the same cap to non-NN circuits — the DC
            # counterpart, same rationale (see DCSolver.__init__), needed at
            # every timestep and not only at the operating point because a
            # transient NR step blows up the same way. With dv_limit None the
            # cap and the arithmetic are unchanged.
            if self.dv_limit is not None:
                vdd_cap = self.dv_limit
            elif _has_nn_device(self.circuit):
                vdd_cap = max(
                    (abs(c.voltage) for c in self.circuit.components if isinstance(c, VoltageSource)),
                    default=1.0,
                ) or 1.0
            else:
                vdd_cap = None
            if vdd_cap is not None:
                d_head = solution[:n_nodes] - v_arr
                solution[:n_nodes] = np.where(
                    d_head > vdd_cap, v_arr + vdd_cap,
                    np.where(d_head < -vdd_cap, v_arr - vdd_cap,
                             solution[:n_nodes]))

            # Extract voltages from solution (matches DC solver approach)
            # Solution contains NEW voltages, not deltas (due to MNA
            # formulation). Phase 2d: vectorised; the old per-node
            # ``deltas`` dict was write-only in this loop and is gone.
            sol_head = solution[:n_nodes]
            dv_arr = np.abs(sol_head - v_arr)
            max_delta = float(np.max(dv_arr)) if n_nodes else 0.0

            if _NR_TRACE and n_nodes:
                worst_i = int(np.argmax(dv_arr))
                limited = [c.name for c in self.circuit.components
                           if getattr(c, "_nr_limited", False)]
                print(f"[NR t={time:.3e}] it={iteration} node={nodes[worst_i]} "
                      f"v {v_arr[worst_i]:+.4f}->{sol_head[worst_i]:+.4f} "
                      f"dmax={max_delta:.3e} resid={iter_residual:.3e} "
                      f"lim={limited[:6]}")

            # V7.5.1 fail-fast (see the bookkeeping above the loop).
            if max_delta < _ff_best * 0.5:
                _ff_best = max_delta
                _ff_best_at = iteration
            elif (iteration - _ff_best_at >= _ff_window
                  and iteration >= 2 * _ff_window
                  and max_delta > max(100.0 * tolerance, 1e-2)):
                # The 1e-2 V floor keeps this strictly above the
                # oscillation-average acceptance ceiling (10x the
                # vntol + reltol·|v| threshold, sub-mV on these rails),
                # so a fast-switcher that would be accepted by averaging
                # is never stolen from that path.
                raise RuntimeError(
                    f"Newton-Raphson stagnant at t={time:.6e}s: no 2x "
                    f"progress in {iteration - _ff_best_at} iterations "
                    f"(max delta {max_delta:.2e}); failing fast to the "
                    f"timestep-cut ladder")

            # Track voltage history for oscillation detection (store last 5 iterations)
            voltage_snapshot = dict(zip(nodes, sol_head))
            voltage_history.append(voltage_snapshot)
            if len(voltage_history) > 5:
                voltage_history.pop(0)

            # DEBUG: Log first few and last few iterations
            if self.debug and (iteration < 5 or iteration >= max_iterations - 5):
                debug_log.append(f"  Iter {iteration}: max_delta={max_delta:.6e}, damping={damping:.2f}, gmin={gmin:.2e}")

            # Check convergence: SPICE-standard RELTOL + VNTOL
            # (Phase 2d: vectorised — dv = |sol−old| against
            # vntol + reltol·max(|sol|, |old|), any violation fails.)
            if n_nodes:
                all_converged = _nr_step_converged(
                    dv_arr, sol_head, v_arr, self.reltol, self.vntol)
            else:
                all_converged = True

            # --- Residual-norm acceptance OR-gate (Phase 6b) ---
            # Reject a stalled iterate: small |ΔV| but large KCL
            # residual is a non-physical fixed point. Adds a gate on top
            # of the SPICE |ΔV| test, never relaxes it. The threshold is
            # generous (see the DC analog) so it never misfires on a
            # SPICE-converged timestep.
            if all_converged and _has_nn_device(self.circuit):
                resid_threshold = max(
                    _RESID_ABS_FLOOR,
                    100.0 * self.reltol * iter_rhs_scale,
                )
                if iter_residual > resid_threshold:
                    all_converged = False

            # --- NR-limiting acceptance gate (V7.5.0) ---
            # Same rule as the DC loop: a timestep stamped about limited
            # device biases is an extrapolation — do not accept it.
            if all_converged:
                for component in self.circuit.components:
                    if getattr(component, "_nr_limited", False):
                        all_converged = False
                        break

            # --- Lagged-Jacobian acceptance gate (V7.7.9 P5, opt-in) ---
            # The residual gate above is blind to the Jacobian: a stale
            # one can shrink |dV| without the iterate being a fixed point.
            # Accept only if every lagged device's linearization predicts
            # its own currents and charges at the candidate solution.
            if all_converged and iteration == 0:
                lagged = [device for device in lag_devices
                          if device._jacobian_lagged]
                if lagged:
                    candidate = dict(voltages)
                    candidate.update(zip(nodes, sol_head))
                    candidate["0"] = candidate["GND"] = 0.0
                    # P4: these value reads are also the commit's, if the
                    # candidate is accepted.
                    _prefetch_nn(self.circuit, candidate, jacobian=False)
                    all_converged = all(
                        device.lagged_prediction_holds(
                            candidate, self._charge_coefficient(device),
                            self.reltol, self.vntol, self._REFINE_ABSTOL_I)
                        for device in lagged)

            if all_converged:
                # Converged! Use new voltages directly
                voltages.update(zip(nodes, sol_head))
                # C6a — keep the voltage-source branch-current tail of the
                # accepted iterate; solve() reads it when it commits the step.
                self._last_solution_tail = np.array(solution[num_nodes:])
                self._last_nr_iterations = iteration + 1
                if self.debug and debug_log is not None and len(debug_log) > 0:
                    print(f"\nDEBUG: Converged at t={time:.6e}s after {iteration+1} iterations")
                break

            # Adaptive damping: adjust based on convergence behavior
            improvement_ratio = max_delta / (prev_max_delta + 1e-12)

            # Reduce damping aggressively if not converging well
            if improvement_ratio > 0.9 and iteration > 3:
                # Stuck or oscillating: reduce damping more
                stuck_counter += 1
                if stuck_counter >= 2:
                    damping = max(0.25, damping * 0.8)  # Reduce damping
                    stuck_counter = 0
            elif improvement_ratio < 0.5:
                # Good progress: increase damping
                damping = min(1.0, damping * 1.1)
                stuck_counter = 0
            else:
                stuck_counter = 0

            # Apply damping based on voltage deltas (match DC solver threshold)
            if max_delta >= 1.0:
                damping = min(damping, 0.5)  # Force damping if deltas are very large
            elif max_delta < 0.1:
                damping = 1.0  # No damping needed for small deltas

            prev_max_delta = max_delta
            # Record residual for the next LM descent test (Phase 6a).
            prev_residual = iter_residual

            # Update voltages with damping (match DC solver approach;
            # Phase 2d: vectorised — VS-constrained nodes take the
            # solution directly, free nodes the damped blend).
            new_v = np.where(
                vs_mask, sol_head,
                damping * sol_head + (1.0 - damping) * v_arr)
            voltages.update(zip(nodes, new_v))
            v_arr = new_v
        else:
            # Did not converge - check if it's "good enough"
            # For fast-switching circuits, accept solution if oscillating around stable point
            # Check if we're oscillating (voltages bouncing between similar values)
            if len(voltage_history) >= 3:
                # Calculate average of last 3 iterations
                avg_voltages = {}
                for node in nodes:
                    sum_v = 0.0
                    for snapshot in voltage_history[-3:]:
                        sum_v += snapshot.get(node, 0.0)
                    avg_voltages[node] = sum_v / 3.0

                # Check oscillation: variance relative to SPICE tolerance
                max_rel_variance = 0.0
                for node in nodes:
                    values = [s.get(node, 0.0) for s in voltage_history[-3:]]
                    variance = max(values) - min(values)
                    v_abs = max(abs(v) for v in values) if values else 0.0
                    threshold = self.vntol + self.reltol * v_abs
                    max_rel_variance = max(max_rel_variance, variance / (threshold + 1e-30))

                # Accept if oscillation is within 10x convergence
                # tolerance AND the averaged solution also passes the
                # MNA residual test (Phase 6b) — a small variance does
                # not prove the average is a physical fixed point.
                residual_ok = True
                # V7.7.6: skip the probe while an NN limiter clamps (see
                # the DC twin); the limiter gate below refuses the average.
                if max_rel_variance < 10.0 and (
                        _has_nn_device(self.circuit)
                        or _has_full_stamp_device(self.circuit)) and (
                        not _nn_limiter_clamping(self.circuit)):
                    # V7.5.1: gate extended to BSIM-CMG circuits — an
                    # averaged garbage point that commits here corrupts the
                    # charge history and, through the 1/dt companion, every
                    # subsequent piece of the march (see the DC twin).
                    avg_resid, rhs_scale = self._transient_residual_at(
                        avg_voltages, node_map, nodes, num_nodes,
                        matrix_size, gmin, time,
                    )
                    resid_threshold = max(_RESID_ABS_FLOOR, 100.0 * self.reltol * rhs_scale)
                    residual_ok = avg_resid <= resid_threshold
                # V7.5.0: never average-accept while NR limiting was
                # clamping a device — those iterates are extrapolations.
                if residual_ok:
                    for component in self.circuit.components:
                        if getattr(component, "_nr_limited", False):
                            residual_ok = False
                            break

                if max_rel_variance < 10.0 and residual_ok:
                    if self.debug:
                        print(f"  WARNING: Newton-Raphson oscillating at t={time:.6e}s")
                        print(f"  Max variance = {max_rel_variance:.2e} (accepting averaged solution)")
                    # Use averaged voltages
                    for node in nodes:
                        voltages[node] = avg_voltages[node]
                    voltages["0"] = 0.0
                    voltages["GND"] = 0.0
                    # C6a — there is no solution vector behind an averaged
                    # acceptance, so this step has no branch currents.
                    self._last_solution_tail = None
                    return voltages

            # Not good enough - print debug log and raise error
            if self.debug and debug_log is not None and len(debug_log) > 0:
                print(f"\nDEBUG: Convergence failure at t={time:.6e}s:")
                for log_line in debug_log:
                    print(log_line)
                print(f"\n  Final voltages:")
                for node in nodes[:5]:  # Print first 5 nodes
                    print(f"    {node}: {voltages[node]:.6f}V")

            raise RuntimeError(
                f"Newton-Raphson failed to converge at t={time:.6e}s after {max_iterations} iterations. "
                f"Final max delta: {max_delta:.2e} (tolerance: {tolerance:.2e})"
            )

        # Add ground nodes
        voltages["0"] = 0.0
        voltages["GND"] = 0.0

        return voltages

    def _stamp_mosfet_transient(
        self,
        mosfet,
        mna_matrix: np.ndarray,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        voltages: Dict[str, float],
        limit: bool = True,
    ) -> None:
        """Stamp MOSFET conductance/current (DC part) + charge-based capacitance for transient."""
        # DC conductance + NR current source stamping (shared with DCSolver)
        _stamp_mosfet_dc(mosfet, mna_matrix, rhs, node_map, voltages, self.gmin,
                         limit=limit)

        # The charge companion below must linearize about the SAME bias
        # the resistive companion evaluated at: when NR limiting clamped
        # this device (V7.5.0), pick up the limited mapping it cached.
        # Identity case returns the original dict, so this is bit-neutral
        # for every unclamped iteration and for all non-L72 devices.
        if limit:
            v_lim = getattr(mosfet, "_nr_v_eval", None)
            if v_lim is not None:
                voltages = v_lim

        # Charge-based intrinsic capacitance stamping supports BE,
        # trapezoidal, and BDF-2 integration. Every supported MOSFET exposes
        # the complete dQ/dV matrix, including bulk and source rows.
        full_q = _full_charge_stamp(mosfet)
        if full_q is None:
            raise TypeError(
                f"MOSFET {mosfet.name} does not expose get_charge_stamp()"
            )
        if getattr(mosfet, "_q_prev", None) is None:
            return
        q4, c4 = full_q(voltages)
        dt = self._current_dt
        method = getattr(self, '_integration_method', 'trap')
        qp = mosfet._q_prev
        qp2 = getattr(mosfet, "_q_prev2", None)
        keys = ("qd", "qg", "qs", "qb")
        iprev = (getattr(mosfet, "_i_prev_drain", 0.0),
                 getattr(mosfet, "_i_prev_gate", 0.0),
                 getattr(mosfet, "_i_prev_source", 0.0),
                 getattr(mosfet, "_i_prev_bulk", 0.0))
        if method == 'bdf2' and qp2 is not None:
            coeff, history1, history2 = bdf2_coefficients(dt, self._previous_dt)
            hist = [history1 * qp[key] - history2 * qp2[key]
                    for key in keys]
        elif method == 'trap' or (method == 'bdf2' and qp2 is None):
            coeff = 2.0 / dt
            hist = [coeff * qp[key] + prior
                    for key, prior in zip(keys, iprev)]
        else:  # 'be'
            coeff = 1.0 / dt
            hist = [coeff * qp[key] for key in keys]
        idx = [node_map.get(node) if node not in ("0", "GND") else None
               for node in mosfet.nodes]
        v_eval = [voltages.get(node, 0.0) for node in mosfet.nodes]
        for terminal in range(4):
            row = idx[terminal]
            if row is None:
                continue
            equivalent = coeff * q4[terminal] - hist[terminal]
            for column_index in range(4):
                equivalent -= (
                    coeff * c4[terminal, column_index] * v_eval[column_index]
                )
                column = idx[column_index]
                if column is not None:
                    mna_matrix[row, column] += (
                        coeff * c4[terminal, column_index]
                    )
            rhs[row] -= equivalent

    def _transient_residual_at(
        self,
        voltages: Dict[str, float],
        node_map: Dict[str, int],
        nodes: List[str],
        num_nodes: int,
        matrix_size: int,
        gmin: float,
        time: float,
    ) -> Tuple[float, float]:
        """Re-stamp the transient MNA system at ``voltages``; return its residual.

        Phase 6b. Validates the oscillation-detection averaged solution
        in the transient NR loop: small inter-iteration variance does
        not prove the averaged voltages satisfy KCL (an oscillator with
        no DC equilibrium can fool the variance test). Re-stamps the
        full transient system — linear components, voltage sources at
        ``time``, and charge-based MOSFET stamps — at the candidate
        voltages and reports the infinity-norm residual.

        Args:
            voltages: candidate node-voltage dict.
            node_map: node-name → matrix-index map.
            nodes: ordered non-ground node names.
            num_nodes: number of non-ground nodes.
            matrix_size: full MNA dimension.
            gmin: GMIN level to stamp (matches the active stepping level).
            time: simulation time for time-varying voltage sources.

        Returns:
            ``(residual_inf, rhs_scale)``.
        """
        mna = _create_mna_matrix(matrix_size)
        rhs = np.zeros(matrix_size)
        for component in self.circuit.components:
            if not _is_mosfet(component):
                component.stamp_conductance(mna, node_map)
                component.stamp_rhs(rhs, node_map)
        self._stamp_voltage_sources(mna, rhs, node_map, num_nodes, time, voltages)
        for component in self.circuit.components:
            if _is_mosfet(component):
                # limit=False: residual probes must see the true KCL residual
                # and must not advance the NR-limiting anchor (V7.5.0).
                self._stamp_mosfet_transient(component, mna, rhs, node_map,
                                             voltages, limit=False)
        if gmin > self.gmin_final:
            self._apply_gmin_stepping(mna, node_map, gmin)
        node_values = np.fromiter(
            (voltages[node] for node in nodes), np.float64, num_nodes,
        )
        return _mna_residual_at_node_voltages(
            mna, rhs, node_values, num_nodes,
        )

    def solve(self) -> Dict[str, np.ndarray]:
        """Run the transient march; grants the opt-in device bypass (V7.7.9).

        Devices built with ``PYCIRCUITSIM_NN_DEVICE_BYPASS=1`` may answer a
        bias inside the voltage window of their last full evaluation with
        its tangent plane, for the whole march: Newton stamps, the
        oscillation-average residual probe (which therefore tests KCL of
        the same device representation the iteration stamped) and the
        commit, so the charge a step commits is the one the next step first
        stamps at that bias. A failed attempt can move the anchor first; a
        retry then restamps that bias afresh, which differs from the
        committed charge only as much as any window-edge handoff. The
        permission is withdrawn on exit, including on failure, which drops
        every bypass answer from the evaluation caches. Without such a
        device, or with ``device_bypass=False``, this is a plain call.
        """
        devices = [
            component for component in self.circuit.components
            if getattr(component, "_bypass", False)
        ] if self.device_bypass else []
        if not devices:
            return self._march()
        tolerances = (self.reltol, self.vntol, self._REFINE_ABSTOL_I)
        for device in devices:
            device.permit_bypass(tolerances)
        try:
            return self._march()
        finally:
            for device in devices:
                device.permit_bypass(None)

    def _march(self) -> Dict[str, np.ndarray]:
        """
        Perform transient analysis from t=0 to t=t_stop.

        This method:
        1. Performs DC analysis at t=0 to find initial operating point
        2. Iterates through timesteps, updating capacitor companion models
        3. Solves circuit at each timestep using DC solver
        4. Returns time series of node voltages

        Returns:
            Dictionary containing:
                - "time": numpy array of time points
                - node names: numpy arrays of voltages at each time point

        Raises:
            np.linalg.LinAlgError: If the circuit matrix is singular (unsolvable)
            RuntimeError: If DC solver fails to converge
        """
        # Get circuit topology
        nodes = self.circuit.get_nodes()
        node_map = self.circuit.get_node_map()
        num_nodes = len(nodes)
        num_voltage_sources = self.circuit.count_voltage_sources()

        # V7.5.0: fresh NR-limiting anchors for this analysis. They then
        # persist ACROSS timesteps (SPICE semantics: the anchor is the
        # previous accepted evaluation), not per step.
        for component in self.circuit.components:
            reset = getattr(component, "reset_nr_limits", None)
            if reset is not None:
                reset()

        # Calculate number of timesteps.
        #
        # A bare ceil(t_stop/dt) is wrong when the quotient is an exact
        # integer mathematically but lands a hair above it in IEEE-754:
        # 5e-9/1e-11 == 500.00000000000006, so ceil returned 501, the loop ran
        # one extra step whose time clamped to t_stop, and the final sample was
        # duplicated (502 points for a 500-interval sweep). Snap to the nearest
        # integer when the quotient is within a relative epsilon of it; ceil
        # only a genuinely partial final step.
        ratio = self.t_stop / self.dt
        nearest = round(ratio)
        if abs(ratio - nearest) <= 1e-9 * max(1.0, abs(ratio)):
            num_intervals = int(nearest)
        else:
            num_intervals = int(np.ceil(ratio))
        num_intervals = max(1, num_intervals)
        num_steps = num_intervals + 1

        # Initialize storage arrays
        time = np.zeros(num_steps)
        voltages_over_time = {node: np.zeros(num_steps) for node in nodes}

        # C6a — per-step voltage-source branch currents, in the SAME ordinal
        # order as _stamp_voltage_sources / _store_source_currents walks the
        # component list. Index 0 is the pre-transient state (t=0): there is no
        # transient solve behind it, so it carries whatever the caller's DC
        # operating-point solve stored on the source (0.0 if there was none).
        vsources = [c for c in self.circuit.components
                    if isinstance(c, VoltageSource)]
        self.source_currents = {
            c.name: np.full(num_steps, np.nan) for c in vsources}
        for c in vsources:
            self.source_currents[c.name][0] = c.calculate_current({})

        # V5 Phase A — A3.2: track the highest committed step so the
        # the NN inverter-tran runner can recover a partial
        # waveform when NR exhausts mid-transient (turns ERROR row into
        # numeric FAIL row).
        self._last_committed_step = 0
        self._partial_time = time
        self._partial_voltages = voltages_over_time

        # Step 1: Initial conditions from capacitor voltages
        # For transient analysis, we use the capacitor's initial voltage (v_prev)
        # instead of doing a DC solve (which would give steady-state, not transient)

        # Build initial voltage estimate based on capacitor v_prev values
        initial_voltages = {"0": 0.0, "GND": 0.0}

        # Use initial_guess if provided (from DC operating point)
        if self.initial_guess is not None:
            for node, voltage in self.initial_guess.items():
                if node not in ["0", "GND"]:
                    initial_voltages[node] = voltage

            # Initialize capacitor v_prev from DC operating point
            # This is critical: capacitors must start with their DC voltage,
            # otherwise the transient analysis will have incorrect initial conditions
            for component in self.circuit.components:
                if isinstance(component, Capacitor):
                    node_i, node_j = component.nodes[0], component.nodes[1]
                    v_i = self.initial_guess.get(node_i, 0.0)
                    v_j = self.initial_guess.get(node_j, 0.0)
                    # v_prev is the voltage across the capacitor (V_i - V_j)
                    component.v_prev = v_i - v_j

        # For each capacitor, estimate the node voltages based on v_prev
        for component in self.circuit.components:
            if isinstance(component, Capacitor):
                node_i, node_j = component.nodes[0], component.nodes[1]

                # If one node is ground, the other is at v_prev
                if node_j == "0" or node_j == "GND":
                    initial_voltages[node_i] = component.v_prev
                elif node_i == "0" or node_i == "GND":
                    initial_voltages[node_j] = -component.v_prev
                else:
                    # Both nodes are non-ground: we can't determine individual voltages
                    # from just the difference, so set them to 0 for now
                    # The first timestep will correct this
                    if node_i not in initial_voltages:
                        initial_voltages[node_i] = 0.0
                    if node_j not in initial_voltages:
                        initial_voltages[node_j] = 0.0

        # For any remaining nodes, set to 0V
        for node in nodes:
            if node not in initial_voltages:
                initial_voltages[node] = 0.0

        # Initialize MOSFET charge state for intrinsic capacitance tracking.
        for component in self.circuit.components:
            if _is_mosfet(component) and hasattr(component, 'init_charge_state'):
                component.init_charge_state(initial_voltages)

        # Store initial voltages
        time[0] = 0.0
        for node in nodes:
            voltages_over_time[node][0] = initial_voltages.get(node, 0.0)

        # Debug: Print initial voltages
        if self.debug:
            print(f"Initial transient voltages:")
            for node in sorted(nodes)[:5]:
                print(f"  V{node} = {initial_voltages.get(node, 0.0):.4f} V")

        # Step 2: Add pseudo-capacitors if enabled AND no DC OP provided
        # If a valid DC operating point was provided as initial_guess, skip
        # pseudo-transient and Gmin stepping — they create startup artifacts.
        has_dc_op = self.initial_guess is not None and len(self.initial_guess) > 0
        if has_dc_op:
            # DC OP provides correct initial conditions; convergence aids not needed
            effective_use_pseudo = False
            effective_use_gmin = False
            if self.debug:
                print(f"DC operating point provided — skipping pseudo-transient and Gmin stepping")
        else:
            effective_use_pseudo = self.use_pseudo_transient
            effective_use_gmin = self.use_gmin_stepping

        if effective_use_pseudo and self._has_non_linear_components():
            if self.debug:
                print(f"Adding pseudo-capacitors for better DC convergence (first {self.pseudo_transient_steps} steps)")
            self._add_pseudo_capacitors()

        # Step 3: Adaptive time-stepping with LTE-based sub-stepping
        # V7.5.0: the retry ladder is an adaptive march (see below); the
        # local piece may shrink to sub_dt·2⁻²⁴ before a step is declared
        # unconvergable. (The V5 Phase A 4/5-halve caps applied to the old
        # fixed-target ladder, which made the companions stiffer instead
        # of the step smaller and is gone.)
        has_non_linear = self._has_non_linear_components()
        is_nn_circuit = self._has_nn_devices()

        # LTE-adaptive sub-stepping: uses constructor parameters
        adaptive_substeps = 1
        max_substeps = self.max_substeps
        lte_safety_factor = self.lte_safety_factor

        self._previous_dt = None

        # Stiffness tracking for BDF-2 auto-switching
        _stiff_switched = False  # Once True, stays on BDF-2

        # V7.5.2 — refine_output state (see __init__ docs). All of it must
        # live ACROSS output intervals: the adaptive piece size, the LTE
        # history and the breakpoint cursor survive interval boundaries,
        # or the refinement would re-seed ringing at every grid point.
        refine = self.refine_output
        if refine:
            _bps = self._collect_breakpoints()
            _min_break = self._breakpoint_min_break()
            _bp_idx = 0
            _v_init_vec = np.array([voltages_over_time[n][0] for n in nodes])
            _lte_hist: List[tuple] = [(0.0, _v_init_vec)]
            _dense_t: List[float] = [0.0]
            _dense_v: List[np.ndarray] = [_v_init_vec]
            _dense_i: List[Optional[np.ndarray]] = [None]
            _refine_cap = (self.dt if self._refine_max_dt is None
                           else min(self.dt, self._refine_max_dt))
            _refine_dt_carry = _refine_cap
            # V7.5.5 — corner guard: hold pieces at the breakpoint-restart
            # scale until 2 local corner gaps past the corner. A PULSE
            # switching spike (the charge pump's 10 ps reversal) lives in
            # [corner, corner + 2·gap]; letting the growth law race out at
            # 2×/piece makes its peak sampling a phase lottery across
            # strides and controller variants (measured: up_imin scatter
            # 1.3–5.2 % over otherwise-passing marches).
            _bp_guard_until = 0.0
            _bp_guard_cap = float("inf")
            _force_be_piece = False
            _RESTART_FRAC = 2.0 ** -6  # piece restart after a breakpoint
            # V7.5.3 — per-device charge-state LTE: accepted (t, q[4], i[4])
            # histories, 3-deep + the candidate = the four points DD3 needs.
            # Seeded at the DC point exactly like _lte_hist (dQ/dt = 0 there).
            _QKEYS = ("qg", "qd", "qs", "qb")
            _IKEYS = ("i_gate", "i_drain", "i_source", "i_bulk")
            _q_hist: Dict[int, List[tuple]] = {}
            for c in self.circuit.components:
                if _is_mosfet(c) and getattr(c, "_q_prev", None) is not None:
                    _q_hist[id(c)] = [(0.0, np.array(
                        [c._q_prev.get(k, 0.0) for k in _QKEYS]),
                        np.zeros(len(_IKEYS)))]
            _cand_q: List[tuple] = []
            _trace: Optional[List[tuple]] = (
                [] if self._refine_trace_path else None)

        for step in range(1, num_steps):
            # Current output time
            current_time = step * self.dt
            time[step] = self.t_stop if step == num_steps - 1 else current_time

            # Remove pseudo-capacitors after specified steps
            if effective_use_pseudo and step == self.pseudo_transient_steps + 1:
                if self.debug:
                    print(f"Removing pseudo-capacitors at step {step}")
                self._remove_pseudo_capacitors()

            # Integration policy after the first accepted piece. Startup
            # and breakpoint BE restarts are selected inside the piece loop.
            #   'auto'  : Trap → BDF-2 (on stiffness)
            #   'gear2' : BDF-2 pinned, stiffness trip irrelevant. Matches
            #             `.options method=gear maxord=2` decks, where the
            #             trapezoid's ringing corrupts exactly the measured
            #             quantities (slew crossing time, over/undershoot).
            if self.integration_method == 'gear2':
                self._integration_method = 'bdf2'
            elif self.integration_method == 'trap':
                # V7.5.2: pinned trapezoid (NGSPICE's default method) —
                # the stiffness trip must not silently swap the
                # integrator mid-run when comparing methods.
                self._integration_method = 'trap'
            elif _stiff_switched:
                self._integration_method = 'bdf2'
            else:
                self._integration_method = 'trap'

            # Set capacitor integration flags
            use_trap = self._integration_method == 'trap'
            for component in self.circuit.components:
                if isinstance(component, Capacitor):
                    component._use_trapezoidal = use_trap
                    component._method = self._integration_method
            # V7.5.2 — the step-level method; refine-mode pieces may
            # deviate to BE right after a breakpoint and must know what
            # to restore for the pieces that follow.
            _step_method = self._integration_method

            # Starting voltages for this output interval
            current_voltages = {}
            for node in nodes:
                current_voltages[node] = voltages_over_time[node][step - 1]
            current_voltages["0"] = 0.0
            current_voltages["GND"] = 0.0

            # Sub-step within this output interval
            n_subs = adaptive_substeps
            # The last interval can be shorter than the output stride.
            # Clip the actual solve, not just its reported timestamp.
            interval_dt = (time[step] - time[step - 1]
                           if step == num_steps - 1 else self.dt)
            sub_dt = interval_dt / n_subs

            for sub_idx in range(n_subs):
                sub_time = (time[step] if sub_idx == n_subs - 1
                            else time[step - 1] + (sub_idx + 1) * sub_dt)
                self._current_dt = sub_dt

                # Retry loop for NR convergence failures.
                #
                # V7.5.0 — a failed attempt now CUTS THE LOCAL TIMESTEP
                # and marches through the interval adaptively: halve the
                # piece from the last committed time on failure, double
                # it back (up to sub_dt) after success. The old ladder
                # halved the companion dt while keeping the SAME target
                # time, which is not a smaller step at all — the cap
                # companions then demand the full interval's dV inside
                # dt/2^n, so every "halving" made the system STIFFER
                # (measured on the AnalogGym charge pump: residual pinned
                # at ~2e3 A at "minimum dt"). A bistable element mid-
                # transition (the same deck's quench comparator) needs
                # fs-scale local steps for the capacitive terms to
                # dominate its loop gain, exactly as NGSPICE's timestep
                # control provides. A step that converges on the first
                # attempt takes the exact old code path, so never-failing
                # circuits are byte-identical.
                t_now = sub_time - sub_dt
                dt_try = min(sub_dt, _refine_dt_carry) if refine else sub_dt
                min_piece_dt = sub_dt * 2.0 ** -24
                pieces_done = 0
                halvings = 0
                _rejects = 0
                _MAX_PIECES = 4096

                while True:
                    remaining = sub_time - t_now
                    piece_dt = dt_try if dt_try < remaining else remaining
                    t_k = sub_time if piece_dt >= remaining else t_now + piece_dt
                    _on_bp = False
                    if refine:
                        # Advance past any breakpoint at/behind the march
                        # position, then clamp the piece so it LANDS on the
                        # next one instead of integrating across the slope
                        # discontinuity. Matching is tolerant to
                        # _min_break (NGSPICE CKTminBreak): the grid time
                        # is an accumulated sum and the corner is
                        # td + k·per + corner, ~1 ulp apart for the same
                        # nominal instant — an exact compare misses the
                        # corner and the march leaps the source edge (see
                        # _breakpoint_min_break).
                        while (_bp_idx < len(_bps)
                               and _bps[_bp_idx] <= t_now
                               + max(min_piece_dt, _min_break)):
                            _bp_idx += 1
                        if (_bp_idx < len(_bps)
                                and _bps[_bp_idx] <= t_k + _min_break):
                            _on_bp = True
                            if _bps[_bp_idx] < t_k:
                                t_k = _bps[_bp_idx]
                                piece_dt = t_k - t_now
                        # BE for the piece FOLLOWING a breakpoint: the
                        # trapezoid's current history from before the
                        # corner is inconsistent across the discontinuity
                        # and is what seeds the corner ringing (NGSPICE
                        # likewise restarts at order 1 after breakpoints).
                        # V7.5.5 — guard-window integrator experiments,
                        # all measured on the charge-pump reversal spike
                        # (−4.03 µA reference) and all REVERTED: a BE hold
                        # flattens it to −3.78 µA; a BDF-2 hold reads
                        # −3.82/−4.13 µA depending on stride; guard-pinned
                        # trap pieces under the LOOSE charge test zigzag
                        # to −5.63 µA. What holds both strides is the
                        # step method plus the LEGACY (V7.5.3) LTE flavor
                        # inside the guard window — see the guard branch
                        # in the LTE section below.
                    # A rejected startup piece remains BE until a piece is
                    # accepted; later pieces in that same output interval
                    # already use the requested higher-order method.
                    piece_method = (
                        'be' if self._previous_dt is None
                        or (refine and _force_be_piece) else _step_method
                    )
                    if self._integration_method != piece_method:
                        self._integration_method = piece_method
                        _piece_trap = piece_method == 'trap'
                        for component in self.circuit.components:
                            if isinstance(component, Capacitor):
                                component._use_trapezoidal = _piece_trap
                                component._method = piece_method
                    try:
                        self._current_dt = piece_dt

                        # Update capacitor companion models
                        for component in self.circuit.components:
                            if isinstance(component, Capacitor):
                                component.get_companion_model(
                                    piece_dt, component.v_prev, self._previous_dt)

                        # Solve for node voltages
                        if has_non_linear:
                            timestep_voltages = self._solve_timestep_newton(
                                nodes=nodes,
                                node_map=node_map,
                                num_nodes=num_nodes,
                                num_voltage_sources=num_voltage_sources,
                                initial_voltages=current_voltages,
                                time=t_k,
                                step_index=step - 1,
                                use_gmin=effective_use_gmin
                            )
                        else:
                            matrix_size = num_nodes + num_voltage_sources
                            mna_matrix = _create_mna_matrix(matrix_size)
                            rhs = np.zeros(matrix_size)

                            for component in self.circuit.components:
                                component.stamp_conductance(mna_matrix, node_map)
                                self._stamp_component_rhs(
                                    component, rhs, node_map, t_k)

                            self._stamp_voltage_sources(mna_matrix, rhs, node_map, num_nodes, t_k)

                            try:
                                solution = _solve_mna(mna_matrix, rhs)
                            except (np.linalg.LinAlgError, RuntimeError) as e:
                                raise np.linalg.LinAlgError(
                                    f"Circuit matrix is singular at t={t_k:.6f}s. "
                                    f"Check for floating nodes or short circuits."
                                ) from e

                            timestep_voltages = {}
                            for idx, node in enumerate(nodes):
                                timestep_voltages[node] = float(solution[idx])
                            timestep_voltages["0"] = 0.0
                            timestep_voltages["GND"] = 0.0
                            # C6a — branch-current tail of this linear solve.
                            self._last_solution_tail = np.array(
                                solution[num_nodes:])

                        # Piece succeeded — commit state
                        if refine:
                            _pre_commit = self._snapshot_tran_state()
                        for component in self.circuit.components:
                            if isinstance(component, Capacitor):
                                component.update_voltage(timestep_voltages)

                        if refine:
                            _cand_q = []
                        _prefetch_nn(self.circuit, timestep_voltages,
                                     jacobian=False)
                        for component in self.circuit.components:
                            if _is_mosfet(component) and hasattr(component, 'update_charge_state'):
                                terminal_currents = {}
                                if hasattr(component, '_q_prev') and component._q_prev is not None:
                                    charges_new = component.get_charges(timestep_voltages)
                                    dt_eff = piece_dt
                                    method = self._integration_method
                                    if method == 'bdf2' and hasattr(component, '_q_prev2') and component._q_prev2 is not None:
                                        coeff, history1, history2 = bdf2_coefficients(
                                            dt_eff, self._previous_dt)
                                        h_g = history1 * component._q_prev["qg"] - history2 * component._q_prev2["qg"]
                                        h_d = history1 * component._q_prev["qd"] - history2 * component._q_prev2["qd"]
                                    elif method == 'trap':
                                        coeff = 2.0 / dt_eff
                                        h_g = coeff * component._q_prev["qg"] + getattr(component, '_i_prev_gate', 0.0)
                                        h_d = coeff * component._q_prev["qd"] + getattr(component, '_i_prev_drain', 0.0)
                                    else:  # 'be'
                                        coeff = 1.0 / dt_eff
                                        h_g = coeff * component._q_prev["qg"]
                                        h_d = coeff * component._q_prev["qd"]
                                    terminal_currents["i_gate"] = coeff * charges_new["qg"] - h_g
                                    terminal_currents["i_drain"] = coeff * charges_new["qd"] - h_d
                                    # V7.5.1: the full 4-terminal charge
                                    # companion needs source/bulk history too.
                                    if _full_charge_stamp(component) is not None:
                                        for key, name in (("qs", "i_source"),
                                                          ("qb", "i_bulk")):
                                            if method == 'bdf2' and hasattr(component, '_q_prev2') and component._q_prev2 is not None:
                                                h_t = history1 * component._q_prev[key] - history2 * component._q_prev2[key]
                                            elif method == 'trap':
                                                h_t = coeff * component._q_prev[key] + getattr(
                                                    component, f"_i_prev_{name[2:]}", 0.0)
                                            else:
                                                h_t = coeff * component._q_prev[key]
                                            terminal_currents[name] = coeff * charges_new[key] - h_t
                                    # V7.5.3 — candidate charge states for
                                    # the per-device LTE test below.
                                    if refine:
                                        _cand_q.append((component, np.array(
                                            [charges_new.get(k, 0.0)
                                             for k in _QKEYS]), np.array(
                                            [terminal_currents.get(k, 0.0)
                                             for k in _IKEYS])))
                                component.update_charge_state(timestep_voltages, terminal_currents)

                        if refine:
                            _v_vec = np.array(
                                [timestep_voltages[n] for n in nodes])
                            # V7.5.5 — NGSPICE dctran.c semantics: each LTE
                            # test yields a timestep SUGGESTION (its own
                            # order exponent); the piece is accepted while
                            # the combined suggestion exceeds 0.9·h, and
                            # the suggestion is then used EXACTLY (capped
                            # at 2×) — no safety multiplier on growth and
                            # no max(1,·) clamp. The V7.5.3 growth law
                            # `0.9·r^(-1/3)` froze dt for any accepted r in
                            # [0.729, 1) (the item-1 dead zone) and its
                            # r>1 reject threshold discarded 34 % of all NR
                            # solves on the Basic_LDO march.
                            # V7.5.5 — the corner-guard window keeps the
                            # LEGACY (V7.5.3) controller: honest 0.5·h²·DD3
                            # charge error, reject at r>1 with the shallow
                            # 0.25-floored cut, dead-zone growth. That
                            # flavor is the only one measured to hold the
                            # charge-pump reversal at BOTH strides; its
                            # cost pathology is bounded here by the 2·gap
                            # window. Open water gets the NGSPICE
                            # semantics (CKTterr factors, per-test
                            # suggestions, 0.9h accept band).
                            _in_guard = t_now < _bp_guard_until
                            _r_v = 0.0
                            _r_q = 0.0
                            _r_q_dev = ""
                            _h_sugg = float("inf")
                            if (len(_lte_hist) >= 3
                                    and piece_dt > min_piece_dt
                                    and _rejects < 8):
                                _r_v = self._refine_lte_ratio(
                                    _lte_hist, t_k, _v_vec)
                                if _r_v > 0.0:
                                    _h_sugg = piece_dt * _r_v ** (-1.0 / 3.0)
                                # V7.5.3 — per-device charge-state LTE:
                                # the node-voltage test alone accepts step
                                # patterns that stride the fast charge
                                # transitions of switching devices (the
                                # charge pump's 10 ps reversal spike).
                                _factor = (0.5 if _in_guard
                                           else self._CKTTERR_FACTOR[
                                               self._integration_method])
                                for _comp, _q_new, _i_new in _cand_q:
                                    _dh = _q_hist.get(id(_comp))
                                    if _dh is not None and len(_dh) >= 3:
                                        _rq1 = \
                                            self._refine_charge_lte_ratio(
                                                _dh, t_k, _q_new, _i_new,
                                                _factor)
                                        if _rq1 > _r_q:
                                            _r_q = _rq1
                                            _r_q_dev = _comp.name
                                if _r_q > 0.0:
                                    _h_sugg = min(
                                        _h_sugg,
                                        piece_dt * _r_q ** (-1.0 / 2.0))
                                _r = max(_r_v, _r_q)
                                _reject = (_r > 1.0 if _in_guard
                                           else _h_sugg <= 0.9 * piece_dt)
                                if _reject:
                                    # Reject: un-commit the piece and
                                    # re-march it smaller (guard: legacy
                                    # shallow cut; open water: NGSPICE
                                    # re-walks with newdelta; _rejects
                                    # caps a pathological reject loop).
                                    self._restore_tran_state(_pre_commit)
                                    _rejects += 1
                                    if _trace is not None:
                                        _trace.append((
                                            t_k, piece_dt, _r_v, _r_q,
                                            getattr(self,
                                                    "_last_nr_iterations",
                                                    0), 1, _r_q_dev))
                                    if _in_guard:
                                        dt_try = max(
                                            piece_dt * max(
                                                0.25,
                                                0.9 * _r ** (-1.0 / 3.0)),
                                            min_piece_dt)
                                    else:
                                        dt_try = max(_h_sugg, min_piece_dt)
                                    continue
                            _rejects = 0
                            if _trace is not None:
                                _trace.append((
                                    t_k, piece_dt, _r_v, _r_q,
                                    getattr(self, "_last_nr_iterations", 0),
                                    0, _r_q_dev))
                            _lte_hist.append((t_k, _v_vec))
                            if len(_lte_hist) > 4:
                                _lte_hist.pop(0)
                            for _comp, _q_new, _i_new in _cand_q:
                                _dh = _q_hist.setdefault(id(_comp), [])
                                _dh.append((t_k, _q_new, _i_new))
                                if len(_dh) > 3:
                                    _dh.pop(0)
                            _dense_t.append(float(t_k))
                            _dense_v.append(_v_vec)
                            _tail = self._last_solution_tail
                            _dense_i.append(None if _tail is None
                                            else np.asarray(_tail).copy())

                        # Advance the march; leave when the interval is done.
                        self._previous_dt = piece_dt
                        current_voltages = timestep_voltages
                        t_now = t_k
                        pieces_done += 1
                        if refine:
                            _force_be_piece = False
                            if _on_bp:
                                # Restart scale after a corner: the LOCAL
                                # breakpoint spacing (a PULSE edge is two
                                # corners tr/tf apart), NOT the stride —
                                # sub_dt/64 at a coarse stride gave a
                                # first BE piece spanning a third of the
                                # charge pump's 10 ps reversal spike and
                                # clipped its peak to -3.47 of -4.03 uA.
                                _gap = sub_dt
                                if _bp_idx > 0:
                                    _gap = min(_gap, _bps[_bp_idx]
                                               - _bps[_bp_idx - 1])
                                if _bp_idx + 1 < len(_bps):
                                    _gap = min(_gap, _bps[_bp_idx + 1]
                                               - _bps[_bp_idx])
                                _bp_idx += 1
                                _force_be_piece = True
                                dt_try = max(min(sub_dt * _RESTART_FRAC,
                                                 _gap / 8.0),
                                             min_piece_dt)
                                # V7.5.5 corner guard: for 2 local corner
                                # gaps past a breakpoint the march keeps
                                # the LEGACY (V7.5.3) controller flavor —
                                # see the guard branch in the LTE section.
                                _bp_guard_until = t_now + 2.0 * _gap
                                _bp_guard_cap = max(_gap / 8.0,
                                                    min_piece_dt)
                            elif t_now < _bp_guard_until:
                                # Corner guard: legacy dead-zone growth —
                                # its frozen-dt behavior is exactly what
                                # a corner window wants — capped at the
                                # restart scale.
                                _grow = 2.0
                                if _r_v > 0.0 or _r_q > 0.0:
                                    _grow = min(2.0, max(
                                        1.0, 0.9 * max(_r_v, _r_q)
                                        ** (-1.0 / 3.0)))
                                dt_try = max(min(piece_dt * _grow, sub_dt,
                                                 _bp_guard_cap),
                                             min_piece_dt)
                            else:
                                # NGSPICE dctran.c: the accepted piece's
                                # LTE suggestion becomes the next dt
                                # exactly, capped at 2× (CKTtrunc) and at
                                # the tmax rule (min(sub_dt, native-tstep
                                # cap)). A suggestion in (0.9h, h) shrinks
                                # dt while accepting — that is NGSPICE's
                                # behavior too, and it is what removes the
                                # frozen-dt dead zone.
                                dt_try = min(2.0 * piece_dt, _h_sugg,
                                             sub_dt, _refine_cap)
                            _refine_dt_carry = dt_try
                        if t_k >= sub_time:
                            break
                        if pieces_done >= _MAX_PIECES:
                            raise SimStepLimit(
                                f"Timestep at t={sub_time:.2e}s needed more "
                                f"than {_MAX_PIECES} sub-pieces")
                        if not refine:
                            # Recover the piece size after success.
                            dt_try = piece_dt * 2.0
                            if dt_try > sub_dt:
                                dt_try = sub_dt

                    except RuntimeError as e:
                        halvings += 1
                        dt_try = piece_dt * 0.5
                        if dt_try < min_piece_dt:
                            raise RuntimeError(
                                f"Failed to converge at t={sub_time:.2e}s even with minimum dt. "
                                f"Original error: {e}"
                            ) from e
                        # V5 Phase A — A3: log every dt-halve event so
                        # verification scripts can flag cells that needed
                        # >1 halving (escalates as a model-fit issue).
                        # V7.5.0: sim_time is the local march position, and
                        # dt_after the piece the march will retry with.
                        self._dt_halve_events.append({
                            "step": step,
                            "sub_idx": sub_idx,
                            "sim_time": float(t_now),
                            "halve_num": halvings,
                            "dt_before": float(piece_dt),
                            "dt_after": float(dt_try),
                            "is_nn_circuit": bool(is_nn_circuit),
                            "error_msg": str(e),
                        })
                        if self.debug:
                            print(f"  WARNING: Convergence failed at t={t_now + piece_dt:.2e}s, "
                                  f"retrying from t={t_now:.2e}s with dt={dt_try:.2e}s")

            # Store at output point
            for node in nodes:
                voltages_over_time[node][step] = current_voltages[node]
            # C6a — commit this step's branch currents. An accepted solve with
            # no solution vector remains NaN rather than looking like zero.
            tail = self._last_solution_tail
            if tail is not None:
                for vs_idx, comp in enumerate(vsources):
                    if vs_idx < len(tail):
                        self.source_currents[comp.name][step] = float(tail[vs_idx])
            # V5 Phase A — A3.2: track committed step for partial-recovery.
            self._last_committed_step = step

            # Stiffness detection: if NR took > 20 iterations, switch to BDF-2
            # (only under 'auto'; 'gear2' is already pinned to BDF-2 and
            # 'trap' is pinned by request).
            if (not _stiff_switched and has_non_linear and step > 2
                    and self.integration_method == 'auto'
                    and getattr(self, '_last_nr_iterations', 0) > 20):
                _stiff_switched = True
                if self.debug:
                    print(f"  Stiffness detected at step {step} (NR iters={self._last_nr_iterations}) -> switching to BDF-2")

            # LTE estimation for adaptive sub-stepping (need >= 3 output points)
            if step >= 2:
                max_lte_ratio = 0.0
                for node in nodes:
                    v_np1 = voltages_over_time[node][step]
                    v_n = voltages_over_time[node][step - 1]
                    v_nm1 = voltages_over_time[node][step - 2]
                    d2v = abs(v_np1 - 2.0 * v_n + v_nm1)
                    lte = d2v / 12.0  # Trapezoidal LTE coefficient
                    threshold = self.vntol + self.reltol * max(abs(v_np1), abs(v_n))
                    if threshold > 0:
                        max_lte_ratio = max(max_lte_ratio, lte / threshold)

                # Account for current sub-stepping: effective error ~ raw / n^2
                # (Trapezoidal order 2: global error is O(h^2), h = dt/n)
                effective_lte = max_lte_ratio / (adaptive_substeps ** 2)

                # Compute optimal sub-steps: n = ceil(sqrt(raw_lte / threshold))
                if effective_lte > lte_safety_factor:
                    optimal_n = int(np.ceil(np.sqrt(max_lte_ratio / lte_safety_factor)))
                    adaptive_substeps = min(max(optimal_n, adaptive_substeps), max_substeps)
                    if self.debug:
                        print(f"  LTE={max_lte_ratio:.1f} eff={effective_lte:.2f} at t={current_time:.2e}s -> substeps={adaptive_substeps}")
                elif effective_lte < lte_safety_factor / 8 and adaptive_substeps > 1:
                    adaptive_substeps = max(adaptive_substeps // 2, 1)
                    if self.debug:
                        print(f"  LTE={max_lte_ratio:.1f} eff={effective_lte:.2f} at t={current_time:.2e}s -> substeps={adaptive_substeps}")

        # Prepare results dictionary
        if refine:
            if _trace is not None:
                import json as _json
                with open(self._refine_trace_path, "w") as _fh:
                    for _row in _trace:
                        _fh.write(_json.dumps(_row) + "\n")
            # V7.5.2 — emit every committed piece (non-uniform time axis;
            # the fixed grid points all remain present exactly). Branch
            # currents follow the same axis; index 0 keeps the
            # pre-transient value, exactly like the fixed-grid path.
            dense_time = np.asarray(_dense_t)
            dense_mat = np.vstack(_dense_v)
            results = {"time": dense_time}
            for j, node in enumerate(nodes):
                results[node] = dense_mat[:, j]
            n_dense = len(_dense_t)
            sc = {c.name: np.full(n_dense, np.nan) for c in vsources}
            for c in vsources:
                sc[c.name][0] = c.calculate_current({})
            for k in range(1, n_dense):
                tail_k = _dense_i[k]
                if tail_k is None:
                    continue
                for vs_idx, comp in enumerate(vsources):
                    if vs_idx < len(tail_k):
                        sc[comp.name][k] = float(tail_k[vs_idx])
            self.source_currents = sc
            return results

        results = {"time": time}
        for node in nodes:
            results[node] = voltages_over_time[node]

        return results

    def _stamp_voltage_sources(
        self,
        mna_matrix: np.ndarray,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        num_nodes: int,
        time: float = 0.0,
        voltages: Dict[str, float] = None,
    ) -> None:
        """
        Stamp voltage source equations to MNA matrix.

        For each voltage source, we add:
        - B matrix column: connection to node voltages
        - C matrix row: voltage constraint equation
        - RHS entry: voltage source value (for linear) or mismatch (for Newton-Raphson)

        The voltage source equation is: V_pos - V_neg = V_source
        For Newton-Raphson: delta_V_pos - delta_V_neg = V_source - (V_pos_old - V_neg_old)

        Args:
            mna_matrix: MNA matrix to modify (in-place)
            rhs: RHS vector to modify (in-place)
            node_map: Mapping from node names to matrix indices
            num_nodes: Number of non-ground nodes
            time: Current simulation time (for time-varying sources)
            voltages: Current voltage estimate (for Newton-Raphson mismatch computation)
        """
        from pycircuitsim.models.passive import PulseVoltageSource

        voltage_source_index = 0

        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                # Get voltage source nodes
                pos_node = component.nodes[0]  # Positive terminal
                neg_node = component.nodes[1]  # Negative terminal

                # Get voltage value (support time-varying sources)
                if isinstance(component, PulseVoltageSource):
                    voltage_target = component.get_voltage_at_time(time)
                else:
                    voltage_target = component.voltage

                # The row index for this voltage source's equation
                vs_row = num_nodes + voltage_source_index

                # Stamp B matrix (voltage source current flows into nodes)
                if pos_node != "0" and pos_node in node_map:
                    pos_idx = node_map[pos_node]
                    mna_matrix[vs_row, pos_idx] += 1.0
                    mna_matrix[pos_idx, vs_row] += 1.0

                if neg_node != "0" and neg_node in node_map:
                    neg_idx = node_map[neg_node]
                    mna_matrix[vs_row, neg_idx] -= 1.0
                    mna_matrix[neg_idx, vs_row] -= 1.0

                # Stamp voltage source value to RHS
                # Use direct voltage value for companion model consistency.
                # The companion model for MOSFETs solves for V directly,
                # so voltage sources should also use direct form.
                # NOTE: Previous implementation used voltage_target - (v_pos - v_neg)
                # which caused oscillation in Newton-Raphson. The correct formulation
                # (matching DC solver) is to use the direct voltage value.
                rhs[vs_row] = voltage_target

                # Move to next voltage source
                voltage_source_index += 1

    def _stamp_component_rhs(
        self,
        component,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        time: float,
    ) -> None:
        """Stamp a non-voltage-source component's RHS at the current time.

        Identical to ``component.stamp_rhs`` except that a PULSE current
        source is evaluated AT ``time`` — symmetric to the PulseVoltageSource
        special case in ``_stamp_voltage_sources``. Every other component
        (resistor, capacitor companion, DC current source) is time-less, so
        this is a pure pass-through for them.

        Args:
            component: Component to stamp
            rhs: RHS vector to modify (in-place)
            node_map: Mapping from node names to matrix indices
            time: Current simulation time in seconds
        """
        from pycircuitsim.models.passive import PulseCurrentSource

        if isinstance(component, PulseCurrentSource):
            component.stamp_rhs_at_time(rhs, node_map, time)
        else:
            component.stamp_rhs(rhs, node_map)

    def __repr__(self) -> str:
        """String representation of the solver."""
        return (
            f"TransientSolver(circuit={self.circuit}, "
            f"t_stop={self.t_stop}, "
            f"dt={self.dt})"
        )


class ACSolver:
    """
    AC (small-signal frequency domain) Solver for linear and linearized circuits.

    The ACSolver performs small-signal AC analysis by:
    1. Computing DC operating point using DCSolver
    2. Linearizing the circuit around the operating point
    3. Building complex MNA matrix (with capacitances and transconductances)
    4. Sweeping frequency and computing complex node voltages

    Algorithm:
    1. DC analysis to find operating point (all AC sources = 0)
    2. For each frequency:
       a. Build complex admittance matrix Y = G + jwC
       b. Stamp MOSFET small-signal parameters (gm, gds, Cgs, Cgd)
       c. Stamp AC sources to RHS
       d. Solve Y * V = I for complex voltages
       e. Store magnitude and phase

    Attributes:
        circuit: Circuit object containing components and topology
        dc_solution: DC operating point voltages (computed once)
    """

    def __init__(self, circuit: Circuit, dc_solution: Optional[Dict[str, float]] = None):
        """
        Initialize the AC Solver.

        Args:
            circuit: Circuit object to analyze
            dc_solution: Optional pre-computed DC operating point (if None, will compute)
        """
        self.circuit = circuit
        self.dc_solution = dc_solution
        # V7.0.1 — the small-signal stamp reads the full transcapacitance
        # block, so the NN devices need their charge Jacobians (see
        # TransientSolver.__init__).
        _require_nn_caps(circuit)

    def solve(self, frequencies: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Perform AC analysis over a range of frequencies.

        This method:
        1. Computes DC operating point (if not provided)
        2. For each frequency, solves the small-signal circuit
        3. Returns complex voltages at each node for each frequency

        Args:
            frequencies: Array of frequencies in Hz

        Returns:
            Dictionary containing:
                - "frequency": numpy array of frequencies (Hz)
                - node names: numpy arrays of complex voltages at each frequency

        Raises:
            np.linalg.LinAlgError: If the circuit matrix is singular
            RuntimeError: If DC operating point fails to converge
        """
        # Step 1: Compute DC operating point if not provided
        if self.dc_solution is None:
            from pycircuitsim.solver import DCSolver
            dc_solver = DCSolver(self.circuit)
            with dc_solver:
                self.dc_solution = dc_solver.solve()
            if not dc_solver._last_solve_converged:
                raise RuntimeError(
                    "AC analysis requires a converged DC operating point"
                )

        # Get circuit topology
        nodes = self.circuit.get_nodes()
        node_map = self.circuit.get_node_map()
        num_nodes = len(nodes)
        num_voltage_sources = self.circuit.count_voltage_sources()

        # Matrix size: num_nodes + num_voltage_sources
        matrix_size = num_nodes + num_voltage_sources

        # Initialize storage arrays for results
        num_freqs = len(frequencies)
        voltages_over_freq = {node: np.zeros(num_freqs, dtype=complex) for node in nodes}
        voltages_over_freq["frequency"] = frequencies
        voltage_sources = [
            component for component in self.circuit.components
            if isinstance(component, VoltageSource)
        ]
        for source in voltage_sources:
            voltages_over_freq[f"i({source.name})"] = np.zeros(
                num_freqs, dtype=complex,
            )

        # Precompute the full current/charge Jacobians once at the DC operating
        # point. They are linearizations about the fixed point and do not depend on
        # frequency. Evaluating the torch-backed NN or OSDI-backed LEVEL=72
        # compact model once per device, instead of
        # once per (device, frequency), keeps the sweep cheap.
        mosfet_ss = self._precompute_mosfet_small_signal()

        # Step 2: Frequency sweep
        for freq_idx, freq in enumerate(frequencies):
            omega = 2 * np.pi * freq

            # Build complex MNA matrix: Y = G + jwC
            mna_matrix = np.zeros((matrix_size, matrix_size), dtype=complex)
            rhs = np.zeros(matrix_size, dtype=complex)

            # Stamp linear components (resistors, capacitors)
            for component in self.circuit.components:
                if not _is_mosfet(component):
                    self._stamp_component_ac(component, mna_matrix, rhs, node_map, omega)

            # Stamp MOSFETs (small-signal model: gm, gds, gmb + transcapacitances)
            for component in self.circuit.components:
                if _is_mosfet(component):
                    self._stamp_mosfet_ac(
                        component, mna_matrix, node_map, omega,
                        mosfet_ss[id(component)])

            # Stamp voltage sources (DC sources become short circuits, AC sources become AC stimulus)
            self._stamp_voltage_sources_ac(mna_matrix, rhs, node_map, num_nodes, omega)

            # Solve the complex linear system
            try:
                solution = np.linalg.solve(mna_matrix, rhs)
            except np.linalg.LinAlgError as e:
                raise np.linalg.LinAlgError(
                    f"Circuit matrix is singular at f={freq:.3e} Hz. "
                    f"Check circuit topology or AC sources."
                ) from e

            # Extract complex node voltages from solution
            for idx, node in enumerate(nodes):
                voltages_over_freq[node][freq_idx] = complex(solution[idx])
            for source_idx, source in enumerate(voltage_sources):
                voltages_over_freq[f"i({source.name})"][freq_idx] = complex(
                    solution[num_nodes + source_idx]
                )

        return voltages_over_freq

    def _stamp_component_ac(
        self,
        component,
        mna_matrix: np.ndarray,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        omega: float
    ) -> None:
        """
        Stamp a passive component for AC analysis.

        For AC analysis:
        - Resistors: stamp conductance G (same as DC)
        - Capacitors: stamp admittance jwC (frequency-dependent)
        - Voltage sources: handled separately
        - Current sources: stamp to RHS (AC current sources not yet supported)

        Args:
            component: Component to stamp
            mna_matrix: Complex MNA matrix to modify (in-place)
            rhs: Complex RHS vector to modify (in-place)
            node_map: Mapping from node names to matrix indices
            omega: Angular frequency (2*pi*f) in rad/s
        """
        from pycircuitsim.models.passive import Resistor, Capacitor, CurrentSource

        if isinstance(component, Resistor):
            # Resistor: stamp conductance (real, frequency-independent)
            node_i, node_j = component.nodes[0], component.nodes[1]
            g = component.conductance

            # Stamp exactly as in DC analysis
            if node_i != "0" and node_i in node_map:
                idx_i = node_map[node_i]
                mna_matrix[idx_i, idx_i] += g

                if node_j != "0" and node_j in node_map:
                    idx_j = node_map[node_j]
                    mna_matrix[idx_i, idx_j] -= g
                    mna_matrix[idx_j, idx_i] -= g

            if node_j != "0" and node_j in node_map:
                idx_j = node_map[node_j]
                mna_matrix[idx_j, idx_j] += g

        elif isinstance(component, Capacitor):
            # Capacitor: stamp admittance Y_C = jwC (imaginary, frequency-dependent)
            node_i, node_j = component.nodes[0], component.nodes[1]
            y_c = 1j * omega * component.capacitance

            # Stamp same pattern as resistor, but with complex admittance
            if node_i != "0" and node_i in node_map:
                idx_i = node_map[node_i]
                mna_matrix[idx_i, idx_i] += y_c

                if node_j != "0" and node_j in node_map:
                    idx_j = node_map[node_j]
                    mna_matrix[idx_i, idx_j] -= y_c
                    mna_matrix[idx_j, idx_i] -= y_c

            if node_j != "0" and node_j in node_map:
                idx_j = node_map[node_j]
                mna_matrix[idx_j, idx_j] += y_c

        elif isinstance(component, CurrentSource):
            # AC current source: stamp the complex phasor I = mag * e^{j*phase}
            # to the RHS. The DC bias current is set to zero in small-signal
            # AC analysis (independent DC sources are suppressed), so only the
            # ac_magnitude contributes. Sign convention matches the DC
            # CurrentSource.stamp_rhs (NGSPICE): the current is DRAWN out of
            # node_i (the + terminal) and pushed into node_j.
            ac_mag = getattr(component, "ac_magnitude", 0.0)
            if ac_mag != 0.0:
                ac_phase_rad = np.deg2rad(getattr(component, "ac_phase", 0.0))
                i_ac = ac_mag * np.exp(1j * ac_phase_rad)
                node_i, node_j = component.nodes[0], component.nodes[1]
                if node_i != "0" and node_i in node_map:
                    rhs[node_map[node_i]] -= i_ac
                if node_j != "0" and node_j in node_map:
                    rhs[node_map[node_j]] += i_ac

        # VoltageSource handled separately in _stamp_voltage_sources_ac

    def _precompute_mosfet_small_signal(self) -> Dict[int, tuple]:
        """Evaluate every MOSFET's full ``(G4, C4)`` block once at the OP."""
        ss: Dict[int, tuple] = {}
        for component in self.circuit.components:
            if not _is_mosfet(component):
                continue
            full_current = _full_current_stamp(component)
            full_charge = _full_charge_stamp(component)
            if full_current is None or full_charge is None:
                raise RuntimeError(
                    f"{component.name} must expose full current and charge "
                    "stamps for AC analysis"
                )
            _, g4 = full_current(self.dc_solution)
            _, c4 = full_charge(self.dc_solution)
            # No external AC GMIN: it is a Newton aid, not part of the
            # small-signal problem NGSPICE solves.
            ss[id(component)] = (g4, c4)
        return ss

    def _stamp_mosfet_ac(
        self,
        mosfet,
        mna_matrix: np.ndarray,
        node_map: Dict[str, int],
        omega: float,
        ss: tuple,
    ) -> None:
        """Stamp the full four-terminal small-signal block ``G + jωC``."""
        g4, c4 = ss
        jw = 1j * omega
        idx = [node_map.get(node) if node not in ("0", "GND") else None
               for node in mosfet.nodes]
        for terminal in range(4):
            row = idx[terminal]
            if row is None:
                continue
            for column_index in range(4):
                column = idx[column_index]
                if column is not None:
                    mna_matrix[row, column] += (
                        g4[terminal, column_index]
                        + jw * c4[terminal, column_index]
                    )

    def _stamp_voltage_sources_ac(
        self,
        mna_matrix: np.ndarray,
        rhs: np.ndarray,
        node_map: Dict[str, int],
        num_nodes: int,
        omega: float = 0.0
    ) -> None:
        """
        Stamp voltage sources for AC analysis.

        For AC analysis:
        - DC voltage sources become SHORT CIRCUITS (V_ac = 0)
        - AC voltage sources provide AC stimulus (V_ac = magnitude * e^(j*phase))

        The voltage source stamping adds:
        - B/C matrix blocks (same as DC)
        - RHS: AC magnitude with phase for AC sources, 0 for DC-only sources

        An Inductor is a 0 V source (DC short) that additionally carries its
        reactance on its OWN branch row, turning that row into
        ``V_pos - V_neg - jwL*I_L = 0`` — an open circuit at high frequency.

        Args:
            mna_matrix: Complex MNA matrix to modify (in-place)
            rhs: Complex RHS vector to modify (in-place)
            node_map: Mapping from node names to matrix indices
            num_nodes: Number of non-ground nodes
            omega: Angular frequency (2*pi*f) in rad/s — only used by Inductor
        """
        from pycircuitsim.models.passive import Inductor

        voltage_source_index = 0

        for component in self.circuit.components:
            if isinstance(component, VoltageSource):
                # Get voltage source nodes
                pos_node = component.nodes[0]
                neg_node = component.nodes[1]

                # The row index for this voltage source's equation
                vs_row = num_nodes + voltage_source_index

                # Stamp B/C matrix (same as DC analysis)
                if pos_node != "0" and pos_node in node_map:
                    pos_idx = node_map[pos_node]
                    mna_matrix[vs_row, pos_idx] += 1.0
                    mna_matrix[pos_idx, vs_row] += 1.0

                if neg_node != "0" and neg_node in node_map:
                    neg_idx = node_map[neg_node]
                    mna_matrix[vs_row, neg_idx] -= 1.0
                    mna_matrix[neg_idx, vs_row] -= 1.0

                # Stamp AC stimulus to RHS
                # Convert AC magnitude and phase to complex phasor
                ac_mag = component.ac_magnitude
                ac_phase_deg = component.ac_phase
                ac_phase_rad = np.deg2rad(ac_phase_deg)

                # Complex phasor: V = magnitude * e^(j*phase)
                v_ac = ac_mag * np.exp(1j * ac_phase_rad)

                rhs[vs_row] = v_ac

                # Inductor: add the branch reactance to its own diagonal, so
                # the branch row reads V_pos - V_neg - jwL*I_L = 0. (The
                # branch current I_L is oriented pos -> neg through the
                # device by the B/C incidence rows above.)
                if isinstance(component, Inductor):
                    mna_matrix[vs_row, vs_row] -= 1j * omega * component.inductance

                # Move to next voltage source
                voltage_source_index += 1

    def __repr__(self) -> str:
        """String representation of the solver."""
        return f"ACSolver(circuit={self.circuit})"
