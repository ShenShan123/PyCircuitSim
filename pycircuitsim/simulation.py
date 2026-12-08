"""
Main entry point for PyCircuitSim simulations.

This module provides the high-level simulation orchestration, connecting
parsing, circuit solving, and visualization.
"""

import logging
from pathlib import Path
from typing import Optional, Dict, List
import numpy as np

from pycircuitsim.parser import Parser
from pycircuitsim.circuit import Circuit
from pycircuitsim.solver import nn_limiter_note
from pycircuitsim.visualizer import Visualizer

_NGSPICE_DEFAULT_FREQUENCY_RELTOL = 1e-3

#: Capacitor attributes a transient march mutates and a DC stamp reads
#: (directly, or through the next transient's first companion).
_CAPACITOR_STATE = (
    "v_prev", "v_prev2", "_i_prev", "_g_eq", "_i_eq",
    "_use_trapezoidal", "_method",
)


def _circuit_has_nn(circuit: Circuit) -> bool:
    """Return True if the circuit contains a full-terminal NN device.

    Used by the DC orchestration to *retry* with GMIN stepping when a
    fast-path NN solve fails. BSIM-CMG (LEVEL=72) circuits never enter
    the retry path so their verification suites stay byte-identical.

    Both LEVEL=75 DirectNet-Full and LEVEL=76 BSIM-AR-Full inherit from the
    same architecture-neutral runtime base.
    """
    # Local import to avoid a top-level circular import via models.
    from pycircuitsim.models.mosfet_directnet_full import _FullTerminalNNBase
    for comp in circuit.components:
        if isinstance(comp, _FullTerminalNNBase):
            return True
    return False


def _pseudo_transient_dc(circuit: Circuit):
    """Pseudo-transient DC continuation fallback (V6.4 Phase 6c).

    Last-resort DC fallback for circuits with no reachable DC
    equilibrium under Newton-Raphson — ring oscillators, hard-startup
    latches. Runs a short transient with `TransientSolver`'s
    pseudo-transient initialization (artificial node capacitors,
    `solver._add_pseudo_capacitors`) so the integrator walks the
    circuit to a self-consistent state, then takes the final settled
    timestep as the DC operating point.

    The pseudo-caps damp the trajectory; for a circuit with a true DC
    equilibrium the transient relaxes onto it, for an oscillator it
    lands on a consistent point of the limit cycle — either is a valid,
    physically-grounded operating point and far better than the garbage
    vector a diverged Newton solve returns.

    The settled voltages are then handed to a fresh `DCSolver` (with
    GMIN stepping) as `initial_guess` for one polishing solve. Whether
    or not that final solve converges, the returned solver carries the
    best available voltages and an honest `_last_solve_converged` flag.

    The artificial `_pseudo_*` capacitors that `TransientSolver` injects
    into ``circuit.components`` are stripped unconditionally before the
    function returns — a leaked pseudo-cap would corrupt every later DC
    sweep point and the result CSV.

    The real capacitors' companion and integration state is restored the
    same way (V7.7.6). `Capacitor.stamp_conductance`/`stamp_rhs` stamp
    `_g_eq`/`_i_eq` unconditionally, so state left by the transient stage
    made the polishing solve and every later DC solve on this circuit see
    each capacitor as a 2C/dt conductance plus a current source: Newton
    converged honestly on a different circuit (V7.7.5 round 3, BSIM-AR
    medium TSMC16 buffer: `out` held at 11 mV instead of 0.8 V).

    Args:
        circuit: the circuit to solve.

    Returns:
        ``(DCSolver, solution)`` — same contract as `solve_fn`.
    """
    from pycircuitsim.models.passive import Capacitor
    from pycircuitsim.solver import DCSolver, TransientSolver

    def _strip_pseudo_caps() -> None:
        """Remove any leaked `_pseudo_*` components from the circuit."""
        circuit.components[:] = [
            c for c in circuit.components
            if not getattr(c, "name", "").startswith("_pseudo_")
        ]
        circuit.invalidate_topology()

    cap_state = [
        (cap, {attr: getattr(cap, attr) for attr in _CAPACITOR_STATE})
        for cap in circuit.components if isinstance(cap, Capacitor)
    ]

    def _restore_capacitors() -> None:
        """Return every real capacitor to its pre-fallback state."""
        for cap, state in cap_state:
            for attr, value in state.items():
                setattr(cap, attr, value)

    # Settling window: a few RC constants of the pseudo-caps against a
    # ~kΩ-scale node resistance. dt small enough for NR stability; the
    # window is short — this is a convergence aid, not an analysis.
    pt_cap = 1e-12
    dt = 1e-12
    t_stop = 200 * dt  # 200 settling steps

    settled: dict = {}
    try:
        tran = TransientSolver(
            circuit, t_stop=t_stop, dt=dt,
            initial_guess=circuit.initial_conditions or None,
            use_gmin_stepping=True,
            use_pseudo_transient=True,
            pseudo_transient_steps=max(2, int(0.5 * t_stop / dt)),
            pseudo_transient_cap=pt_cap,
            debug=False,
            device_bypass=False,
        )
        results = tran.solve()
        # Final committed timestep = settled operating point.
        last = getattr(tran, "_last_committed_step", None)
        for node, series in results.items():
            if node == "time":
                continue
            arr = np.asarray(series)
            if arr.size == 0:
                continue
            idx = last if (last is not None and 0 <= last < arr.size) else arr.size - 1
            settled[node] = float(arr[idx])
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        logger.info("Pseudo-transient DC continuation transient stage failed: %s", exc)
    finally:
        # Guarantee no pseudo-cap and no transient companion state
        # survives the transient stage — either would otherwise pollute
        # the polishing solve and every later DC sweep point sharing this
        # circuit object.
        _strip_pseudo_caps()
        _restore_capacitors()

    settled.setdefault("0", 0.0)
    settled.setdefault("GND", 0.0)

    # Polishing DC solve seeded with the settled voltages.
    polish = DCSolver(
        circuit,
        initial_guess=settled or None,
        use_source_stepping=True,
        use_gmin_stepping=True,
    )
    try:
        sol = polish.solve(skip_header=True)
        return polish, sol
    except (np.linalg.LinAlgError, RuntimeError) as exc:
        logger.info("Pseudo-transient polishing DC solve failed: %s", exc)
        # No DC fixed point reachable (e.g. a true oscillator). Return
        # the settled voltages as the operating point — a valid
        # transient seed. Flag honestly so callers do not over-trust it.
        polish._last_solve_converged = False
        if settled:
            return polish, {k: v for k, v in settled.items()}
        raise


def _solve_dc_with_retry(
    circuit: Circuit,
    has_nn: bool,
    solve_fn,
    *,
    skip_header: bool = False,
):
    """Run a DC solve with NN-aware GMIN-stepping retry.

    V5 Phase A retry-design (2026-05-07). The fast path runs the
    DCSolver with `use_gmin_stepping=False`. If that path either raises
    (LinAlgError / RuntimeError) or completes with the solver's
    `_last_solve_converged` flag False (NR exhausted, garbage voltages
    >1e10, NaN/Inf), and the circuit contains an NN compact-model
    device, the orchestrator retries the same DC point with
    `use_gmin_stepping=True` (2-level homotopy [1e-8, gmin]).

    V6.4 Phase 6c — if the GMIN retry also fails, a final
    pseudo-transient DC continuation fallback (`_pseudo_transient_dc`)
    walks the circuit to a settled state via an artificial-capacitor
    transient. This recovers DC points for circuits with no
    Newton-reachable equilibrium (ring oscillators, hard-startup
    latches). It fires ONLY after fast-path + GMIN-retry both fail.

    BSIM-CMG-only circuits never retry — `has_nn=False` propagates the
    fast-path failure as-is, preserving byte-identical behaviour for
    `verify_bsimcmg_*`.

    `solve_fn` is a callable that takes one keyword arg `use_gmin` (bool)
    and returns ``(solver, solution)``. The orchestrator constructs a
    fresh DCSolver inside `solve_fn` so retry uses the same
    initial_guess / source-stepping / logger configuration as the fast
    path. Returning the solver object lets the caller inspect it (e.g.
    for the dt-halve event log on the transient OP solver, or for
    voltage-source current bookkeeping).
    """
    try:
        solver, solution = solve_fn(use_gmin=False)
    except (np.linalg.LinAlgError, RuntimeError):
        if not has_nn:
            raise
        # NN path: retry with GMIN homotopy.
        logger.info("DC fast-path raised; retrying with GMIN stepping (NN circuit).")
        try:
            solver, solution = solve_fn(use_gmin=True)
        except (np.linalg.LinAlgError, RuntimeError):
            logger.info("GMIN retry raised; falling back to pseudo-transient DC continuation.")
            return _pseudo_transient_dc(circuit)
        if getattr(solver, "_last_solve_converged", True):
            return solver, solution
        logger.info("GMIN retry did not converge; falling back to pseudo-transient DC continuation.")
        return _pseudo_transient_dc(circuit)

    # Fast path returned without raising — check convergence flag.
    converged = getattr(solver, "_last_solve_converged", True)
    if converged or not has_nn:
        return solver, solution
    logger.info("DC fast-path did not converge; retrying with GMIN stepping (NN circuit).")
    try:
        solver, solution = solve_fn(use_gmin=True)
    except (np.linalg.LinAlgError, RuntimeError):
        logger.info("GMIN retry raised; falling back to pseudo-transient DC continuation.")
        return _pseudo_transient_dc(circuit)
    if getattr(solver, "_last_solve_converged", True):
        return solver, solution
    logger.info("GMIN retry did not converge; falling back to pseudo-transient DC continuation.")
    return _pseudo_transient_dc(circuit)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _sweep_point_count(results: Dict[str, List[float]]) -> int:
    """
    Number of sweep/time points in a trace-keyed results dict.

    `run_dc_sweep` and `run_transient` both return {trace_name: [values]},
    so `len(results)` counts TRACES, not points — taking it as a point count
    reports the node count instead (a 3-node inverter looked like "3 time
    points" after integrating 502 steps). Every trace is sampled on the same
    grid, so the length of any one of them is the point count.

    Args:
        results: Mapping of trace name -> per-point values.

    Returns:
        Number of points per trace, or 0 if there are no traces.
    """
    if not results:
        return 0
    return len(next(iter(results.values())))


def run_simulation(
    netlist_path: str,
    output_dir: Optional[str] = None,
    verbose: bool = False
) -> None:
    """
    Run a complete circuit simulation from a netlist file.

    This function orchestrates the entire simulation workflow:
    1. Parse the netlist
    2. Build the circuit
    3. Run appropriate analyses (DC sweep, transient)
    4. Generate and save plots

    Args:
        netlist_path: Path to the HSPICE-format netlist file
        output_dir: Directory where results and plots will be saved
                   (default: 'results' in current directory)
        verbose: Enable verbose logging output

    Raises:
        FileNotFoundError: If netlist file doesn't exist
        ValueError: If netlist contains invalid syntax
    """
    # Set logging level
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Validate netlist file exists
    netlist_file = Path(netlist_path)
    if not netlist_file.exists():
        raise FileNotFoundError(f"Netlist file not found: {netlist_path}")

    logger.info(f"Loading netlist: {netlist_path}")

    # Parse netlist first to determine analysis type
    parser = Parser()
    try:
        parser.parse_file(str(netlist_file))
        circuit = parser.circuit
        logger.info(f"Parsed {len(circuit.components)} components")
    except Exception as e:
        raise ValueError(f"Failed to parse netlist: {e}")

    # Set output directory with analysis type subdirectory
    # Extract circuit name from netlist filename (e.g., "inverter" from "inverter.sp")
    circuit_name = netlist_file.stem  # Gets filename without extension
    if output_dir is None:
        output_dir = "results"

    # Create analysis type subdirectory
    if parser.analysis_type == "dc":
        analysis_subdir = "dc"
    elif parser.analysis_type == "tran":
        analysis_subdir = "tran"
    elif parser.analysis_type == "ac":
        analysis_subdir = "ac"
    else:
        analysis_subdir = "dc_op"  # Single DC operating point

    output_path = Path(output_dir) / circuit_name / analysis_subdir
    output_path.mkdir(parents=True, exist_ok=True)

    # Initialize visualizer
    visualizer = Visualizer()

    # Run DC sweep analysis if present
    if parser.analysis_type == "dc":
        logger.info("Running DC sweep analysis...")
        dc_results = run_dc_sweep(circuit, parser.analysis_params, visualizer, output_path, circuit_name)
        logger.info(f"DC sweep complete: {_sweep_point_count(dc_results)} points computed "
                    f"({len(dc_results)} traces)")

    # Run transient analysis if present
    elif parser.analysis_type == "tran":
        logger.info("Running transient analysis...")
        tran_results = run_transient(circuit, parser.analysis_params, visualizer, output_path, circuit_name)
        logger.info(f"Transient analysis complete: {_sweep_point_count(tran_results)} time points "
                    f"({len(tran_results)} traces)")

    # Run AC analysis if present
    elif parser.analysis_type == "ac":
        logger.info("Running AC analysis...")
        ac_results = run_ac_sweep(circuit, parser.analysis_params, visualizer, output_path, circuit_name)
        logger.info(f"AC analysis complete: {len(ac_results['frequency'])} frequency points")

    # If no analysis specified, run a single DC operating point
    if parser.analysis_type is None:
        logger.info("No analysis specified. Running single DC operating point.")
        run_dc_op_point(circuit, output_path, circuit_name)

    logger.info(f"Simulation complete. Results saved to: {output_path}")


def run_dc_sweep(
    circuit: Circuit,
    analysis_params: Dict,
    visualizer: Visualizer,
    output_path: Path,
    circuit_name: str,
    require_convergence: bool = False,
) -> Dict[str, List[float]]:
    """
    Run DC sweep analysis and generate plots.

    Uses two-stage analysis:
    1. Stage 1: Compute DC operating point at initial conditions
    2. Stage 2: Perform DC sweep using OP solution as initial guess

    Args:
        circuit: Circuit object
        analysis_params: DC sweep parameters (source, start, stop, step)
        visualizer: Visualizer instance for plotting
        output_path: Directory to save plots
        circuit_name: Name of the circuit (for file naming)
        require_convergence: Raise instead of returning an unconverged OP or
            sweep point. Scientific accuracy gates must enable this.

    Returns:
        Dictionary mapping node names to their value lists
    """
    from pycircuitsim.solver import DCSolver

    source_name = analysis_params['source']
    start = analysis_params['start']
    stop = analysis_params['stop']
    step = analysis_params['step']

    # Find the source component to modify
    source_component = None
    for comp in circuit.components:
        if comp.name == source_name:
            source_component = comp
            break

    if source_component is None:
        raise ValueError(f"Source {source_name} not found in circuit")

    # Store original value
    original_value = source_component.value

    # Setup output file for logging
    output_file = output_path / f"{circuit_name}_simulation.lis"

    # STAGE 1: Run single DC operating point first
    logger.info("Stage 1: Computing DC operating point...")
    # Use .ic initial conditions if provided, otherwise None (solver will use 0V guess)
    initial_guess = circuit.initial_conditions if circuit.initial_conditions else None
    # V5 Phase A retry-design: NN circuits use the GMIN-on solver as a
    # *fallback* on fast-path failure, not by default. BSIM-CMG circuits
    # never enter the retry branch.
    has_nn = _circuit_has_nn(circuit)

    def _op_solve(use_gmin: bool):
        s = DCSolver(circuit, output_file=output_file, initial_guess=initial_guess,
                     use_source_stepping=True, use_gmin_stepping=use_gmin)
        with s:
            sol = s.solve()
        return s, sol

    op_solver, op_solution = _solve_dc_with_retry(circuit, has_nn, _op_solve)
    if (require_convergence
            and not getattr(op_solver, "_last_solve_converged", True)):
        source_component.value = original_value
        raise RuntimeError(
            f"DC operating point did not converge{nn_limiter_note(circuit)}")
    logger.info(f"DC operating point computed: {len(op_solution)} nodes")

    # STAGE 2: Use OP solution as initial guess for sweep
    logger.info("Stage 2: Running DC sweep with OP initial guess...")

    # Generate sweep values
    # Handle both increasing (step > 0) and decreasing (step < 0) sweeps
    if step == 0:
        raise ValueError(f"DC sweep step cannot be zero: {step}")
    # Repeated addition can move a mathematically exact endpoint just beyond
    # stop (e.g. 0.8 becomes 0.8000000000000006 on a 5 mV grid). Bound the
    # accumulated roundoff, capped well below a full step so an off-grid stop
    # does not create a new sample. Preserve the existing interior trajectory.
    endpoint_tolerance = min(
        abs(step) * 1e-3,
        4 * np.finfo(float).eps * max(abs(start), abs(stop), abs(step))
        * max(1.0, abs((stop - start) / step)),
    )
    sweep_values = []
    if step > 0:
        # Increasing sweep: start < stop
        current_value = start
        while current_value <= stop + endpoint_tolerance:
            sweep_values.append(
                stop if abs(current_value - stop) <= endpoint_tolerance else current_value)
            current_value += step
    elif step < 0:
        # Decreasing sweep: start > stop
        current_value = start
        while current_value >= stop - endpoint_tolerance:
            sweep_values.append(
                stop if abs(current_value - stop) <= endpoint_tolerance else current_value)
            current_value += step
    else:
        raise ValueError(f"DC sweep step cannot be zero: {step}")

    # Run sweep with logging
    all_results = {}

    # Use context manager to enable logging for sweep
    # Disable source stepping during sweep (use continuation method instead)
    # The outer solver only owns the logger; per-point solves go through
    # `_solve_dc_with_retry` so GMIN is engaged only on fast-path failure
    # for NN circuits.
    with DCSolver(circuit, output_file=output_file, use_source_stepping=False) as solver:
        # Log header with sweep parameters
        if solver.logger:
            solver.logger.log_header("DC Sweep Analysis", analysis_params)
            num_nodes = len(circuit.get_nodes())
            num_vsources = circuit.count_voltage_sources()
            solver.logger.log_circuit_summary(
                component_count=len(circuit.components),
                node_count=num_nodes,
                vsource_count=num_vsources
            )

        # Initialize previous solution tracker
        prev_solution = op_solution.copy()

        for point_num, current_value in enumerate(sweep_values):
            # Update source value
            source_component.value = current_value

            # Log sweep point start
            if solver.logger:
                solver.logger.log_sweep_point_start(point_num=point_num, sweep_value=current_value)

            # Create solver with appropriate initial guess
            # Use reduced source stepping (5 steps) for faster convergence during sweep
            # This balances performance (fewer steps than Stage 1's 20) with convergence stability
            guess = op_solution if point_num == 0 else prev_solution

            # S2 (V6.4.8) — continuation-first sweep solve for NN circuits.
            # For warm-started points (point>0) the fast path solves DIRECTLY
            # from the neighbouring DC point with source-stepping DISABLED (all
            # sources held at their full value, NR seeded from the warm start),
            # preserving the continuation branch. The legacy per-point homotopy
            # re-ramps every source 0->full over 5 steps even when a warm start
            # is supplied (solver.py source-stepping loop), which re-traces an
            # ambiguous path and can knock a MULTISTABLE opamp (tsmc16) onto a
            # spurious gain basin (gain 0 / 383 vs the correct ~197). The GMIN
            # retry inside `_solve_dc_with_retry` re-enables the original 5-step
            # source-stepping homotopy as the robust fallback, so this only
            # affects the *path*, never the converged value of a MONOSTABLE cell
            # (inverter VTC, tsmc5/7/12 opamp, single-device sweeps): a unique
            # fixed point is found by either route. Gated on `has_nn` so the
            # BSIM-CMG (LEVEL=72) DC-sweep path stays byte-identical.
            warm = point_num > 0 and has_nn

            def _point_solve(use_gmin: bool, _guess=guess, _warm=warm):
                # Continuation-first: warm point + first attempt (use_gmin=False)
                # => skip source-stepping. Any retry (use_gmin=True) restores it.
                use_ss = (not _warm) or use_gmin
                s = DCSolver(circuit, initial_guess=_guess, logger=solver.logger,
                             use_source_stepping=use_ss, source_stepping_steps=5,
                             use_gmin_stepping=use_gmin)
                sol = s.solve(skip_header=True)
                return s, sol

            point_solver, solution = _solve_dc_with_retry(
                circuit, has_nn, _point_solve, skip_header=True,
            )
            if (require_convergence
                    and not getattr(
                        point_solver, "_last_solve_converged", True)):
                source_component.value = original_value
                raise RuntimeError(
                    f"DC sweep point {point_num} at {current_value:g} "
                    f"did not converge{nn_limiter_note(circuit)}"
                )

            # Store this solution for next point's initial guess
            prev_solution = solution.copy()

            # Store node voltages
            for node, node_value in solution.items():
                if node not in all_results:
                    all_results[node] = []
                all_results[node].append(node_value)

            # Calculate and store device currents
            for comp in circuit.components:
                try:
                    current = comp.calculate_current(solution)
                    # Use format: i(comp_name) for currents
                    current_key = f"i({comp.name})"
                    if current_key not in all_results:
                        all_results[current_key] = []
                    all_results[current_key].append(current)
                except (NotImplementedError, AttributeError):
                    # Skip components that don't support current calculation
                    pass

        # Log final results
        if solver.logger:
            solver.logger.log_final_results(all_results, title="DC Sweep Final Results")

    # Restore original value
    source_component.value = original_value

    # Generate plot
    plot_path = output_path / f"{circuit_name}_dc_sweep.png"
    visualizer.plot_dc_sweep(
        sweep_values=sweep_values,
        results=all_results,
        sweep_variable=f"{source_name} (V)" if source_name.startswith('V') else f"{source_name} (A)",
        output_path=str(plot_path)
    )

    # Save waveform data to CSV
    import csv
    csv_path = output_path / f"{circuit_name}_dc_sweep.csv"
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)

        # Write header
        header = [f"{source_name} (V)"] + list(all_results.keys())
        writer.writerow(header)

        # Write data
        for i, sweep_val in enumerate(sweep_values):
            row = [f"{sweep_val:.6f}"]
            for key in all_results.keys():
                row.append(f"{all_results[key][i]:.6e}")
            writer.writerow(row)

    logger.info(f"Waveform data saved to: {csv_path}")

    return all_results


def run_transient(
    circuit: Circuit,
    analysis_params: Dict,
    visualizer: Visualizer,
    output_path: Path,
    circuit_name: str
) -> Dict[str, List[float]]:
    """
    Run transient analysis, then write the plot, CSV, and .lis log.

    Uses two-stage analysis:
    1. Stage 1: Compute DC operating point for initial conditions
    2. Stage 2: Perform transient analysis using OP solution as initial guess

    Writes `<circuit_name>_transient.{png,csv}` and
    `<circuit_name>_simulation.lis` into `output_path`.

    Args:
        circuit: Circuit object
        analysis_params: Transient parameters (tstep, tstop)
        visualizer: Visualizer instance for plotting
        output_path: Directory to save plots
        circuit_name: Name of the circuit (for file naming)

    Returns:
        Dictionary mapping node names to their value lists over time
    """
    from pycircuitsim.solver import DCSolver, TransientSolver

    time_step = analysis_params['tstep']
    final_time = analysis_params['tstop']

    # STAGE 1: Run DC operating point first for initial guess
    logger.info("Stage 1: Computing DC operating point for transient initialization...")
    # Use .ic initial conditions if provided, otherwise None (solver will use 0V guess)
    initial_guess = circuit.initial_conditions if circuit.initial_conditions else None
    # V5 Phase A retry-design: GMIN stepping is a retry fallback, not
    # default-on. NN circuits engage it only when the fast path fails.
    has_nn = _circuit_has_nn(circuit)

    def _tran_op_solve(use_gmin: bool):
        s = DCSolver(circuit, initial_guess=initial_guess, use_source_stepping=True,
                     use_gmin_stepping=use_gmin)
        sol = s.solve()
        return s, sol

    # `.tran ... uic`: pin the `.ic` nodes with temporary ideal sources during
    # the OP so the transient starts from the `.ic` state — NGSPICE's uic. A
    # high-impedance node (a switched-cap hold node, a sampled gate) otherwise
    # seeds at its off-device leakage equilibrium (~supply) rather than `.ic`,
    # so PyCircuitSim and NGSPICE would integrate from different initial states.
    # Default-off: only engaged when the netlist requests `uic`, so non-uic
    # decks are byte-identical. Mirrors the test harness's uic pinning
    # (tests/common/circuit_benchmarks.py run_directnet_transient).
    from pycircuitsim.models.passive import VoltageSource
    _uic_temps = []
    if analysis_params.get("uic") and circuit.initial_conditions:
        _vs_constrained = set()
        for comp in circuit.components:
            if isinstance(comp, VoltageSource):
                if comp.nodes[1] in ("0", "GND"):
                    _vs_constrained.add(comp.nodes[0])
                elif comp.nodes[0] in ("0", "GND"):
                    _vs_constrained.add(comp.nodes[1])
        _nm = circuit.get_node_map()
        for _node, _val in circuit.initial_conditions.items():
            if (_node not in ("0", "GND") and _node not in _vs_constrained
                    and _node in _nm):
                _vs = VoltageSource(f"_V_uic_{_node}", [_node, "0"], _val)
                circuit.components.append(_vs)
                _uic_temps.append(_vs)
        if _uic_temps:
            circuit.invalidate_topology()
    try:
        op_solver, op_solution = _solve_dc_with_retry(circuit, has_nn, _tran_op_solve)
    finally:
        for _vs in _uic_temps:
            circuit.components.remove(_vs)
        if _uic_temps:
            circuit.invalidate_topology()
    logger.info(f"DC operating point computed: {len(op_solution)} nodes")

    # STAGE 2: Use OP solution as initial guess for transient
    logger.info("Stage 2: Running transient analysis with Gmin stepping and pseudo-transient initialization...")
    solver = TransientSolver(circuit, t_stop=final_time, dt=time_step,
                            initial_guess=op_solution,
                            use_gmin_stepping=True,
                            gmin_initial=1e-8,
                            gmin_final=1e-12,
                            gmin_steps=10,
                            use_pseudo_transient=True,
                            pseudo_transient_steps=10,
                            pseudo_transient_cap=1e-12,
                            debug=False)
    results = solver.solve()

    # Convert numpy arrays to lists for plotting
    time_points = results['time'].tolist()
    all_results = {}
    for node, voltages in results.items():
        if node == 'time':
            continue
        all_results[node] = voltages.tolist()

    # Generate plot
    plot_path = output_path / f"{circuit_name}_transient.png"
    visualizer.plot_transient(
        time_points=time_points,
        results=all_results,
        output_path=str(plot_path)
    )

    # Save waveform data to CSV (stdlib csv — mirrors run_dc_sweep, no pandas).
    # Without this the CLI transient path emitted only a .png, so a `.tran`
    # run produced no numerical data at all.
    import csv
    csv_path = output_path / f"{circuit_name}_transient.csv"
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Time (s)"] + list(all_results.keys()))
        for i, t in enumerate(time_points):
            row = [f"{t:.6e}"]
            for key in all_results.keys():
                row.append(f"{all_results[key][i]:.6e}")
            writer.writerow(row)
    logger.info(f"Waveform data saved to: {csv_path}")

    # Write the .lis log. TransientSolver takes no `output_file` (unlike
    # DCSolver), so rather than thread a logger through its per-timestep hot
    # loop we record the run summary here: header, circuit summary, and final
    # state. Iteration-level detail stays available via `debug=True`.
    from pycircuitsim.logger import Logger
    lis_path = output_path / f"{circuit_name}_simulation.lis"
    netlist_name = getattr(circuit, 'netlist', circuit_name)
    with Logger(netlist_name, str(lis_path)) as lis:
        lis.log_header("Transient Analysis", analysis_params)
        lis.log_circuit_summary(
            component_count=len(circuit.components),
            node_count=len(circuit.get_nodes()),
            vsource_count=circuit.count_voltage_sources(),
        )
        lis.log_final_results(
            all_results,
            title="Transient Final Results",
            sweep_label="Transient",
            point_label="time points",
            final_label=f"t = {time_points[-1]:.6e} s" if time_points else "final step",
        )
    logger.info(f"Simulation log saved to: {lis_path}")

    return all_results


def run_dc_op_point(
    circuit: Circuit,
    output_path: Path,
    circuit_name: str
) -> None:
    """
    Run a single DC operating point analysis.

    Args:
        circuit: Circuit object to analyze
        output_path: Directory to save results
        circuit_name: Name of the circuit (for file naming)
    """
    from pycircuitsim.solver import DCSolver

    # Use .ic initial conditions if provided, otherwise None (solver will use 0V guess)
    initial_guess = circuit.initial_conditions if circuit.initial_conditions else None
    # V5 Phase A retry-design: GMIN stepping is a fallback, not default-on.
    has_nn = _circuit_has_nn(circuit)

    def _op_only_solve(use_gmin: bool):
        s = DCSolver(circuit, initial_guess=initial_guess, use_gmin_stepping=use_gmin)
        sol = s.solve()
        return s, sol

    solver, solution = _solve_dc_with_retry(circuit, has_nn, _op_only_solve)

    # Save results to text file
    result_file = output_path / f"{circuit_name}_dc_op_point.txt"
    with open(result_file, 'w') as f:
        f.write("DC Operating Point Results\n")
        f.write("=" * 40 + "\n")
        for node, value in solution.items():
            f.write(f"{node}: {value:.6f}\n")

    logger.info(f"DC operating point saved to: {result_file}")


def build_ac_frequencies(params: Dict) -> np.ndarray:
    """Build NGSPICE-compatible DEC, OCT, or LIN frequency points.

    NGSPICE treats fractional DEC spans shorter than one decade specially:
    those and all OCT spans advance by the native points-per-band ratio. The
    next point is retained when it is within NGSPICE's default frequency
    tolerance above ``fstop``. DEC spans of at least one decade distribute
    ``floor(points * decades) + 1`` values across both bounds.
    """
    sweep_type = str(params["sweep_type"]).lower()
    num_points = int(params["num_points"])
    fstart = float(params["fstart"])
    fstop = float(params["fstop"])
    if num_points < 1:
        raise ValueError("AC point count must be positive")
    if not np.isfinite(fstart) or not np.isfinite(fstop) \
            or fstart <= 0.0 or fstop < fstart:
        raise ValueError(
            f"AC frequencies must satisfy 0 < fstart <= fstop; "
            f"got {fstart:g}, {fstop:g}"
        )
    if sweep_type == "dec":
        frequency_ratio = 10.0 ** (1.0 / num_points)
        if fstop < 10.0 * fstart:
            tolerated_stop = fstop * (
                1.0 + frequency_ratio * _NGSPICE_DEFAULT_FREQUENCY_RELTOL
            )
            span = num_points * np.log10(tolerated_stop / fstart)
            intervals = int(np.floor(span + 1e-12 * max(1.0, span)))
            frequencies = fstart * np.power(
                10.0, np.arange(intervals + 1, dtype=float) / num_points,
            )
        else:
            span = num_points * np.log10(fstop / fstart)
            intervals = int(np.floor(span + 1e-12 * max(1.0, span)))
            frequencies = np.logspace(
                np.log10(fstart), np.log10(fstop), intervals + 1,
            )
    elif sweep_type == "oct":
        frequency_ratio = 2.0 ** (1.0 / num_points)
        tolerated_stop = fstop * (
            1.0 + frequency_ratio * _NGSPICE_DEFAULT_FREQUENCY_RELTOL
        )
        span = num_points * np.log2(tolerated_stop / fstart)
        intervals = int(np.floor(span + 1e-12 * max(1.0, span)))
        frequencies = fstart * np.power(
            2.0, np.arange(intervals + 1, dtype=float) / num_points,
        )
    elif sweep_type == "lin":
        frequencies = np.linspace(fstart, fstop, num_points)
    else:
        raise ValueError(f"unsupported AC sweep type {sweep_type!r}")
    return np.asarray(frequencies, dtype=float)


def run_ac_sweep(
    circuit: Circuit,
    params: Dict,
    visualizer: Visualizer,
    output_path: Path,
    circuit_name: str
) -> Dict[str, np.ndarray]:
    """
    Run AC (small-signal frequency domain) analysis.

    This function:
    1. Computes DC operating point
    2. Generates frequency sweep array based on sweep type
    3. Solves small-signal circuit at each frequency
    4. Saves results and generates Bode plots

    Args:
        circuit: Circuit object to analyze
        params: Dictionary with 'sweep_type', 'num_points', 'fstart', 'fstop'
        visualizer: Visualizer object for plotting
        output_path: Path where results should be saved
        circuit_name: Base name for output files

    Returns:
        Dictionary with frequency array and complex voltages for each node
    """
    from pycircuitsim.solver import ACSolver
    import csv
    import numpy as np

    logger.info("Computing DC operating point for AC analysis...")

    # Step 1: Compute DC operating point
    # For AC analysis, all AC sources are set to 0 during DC solve
    from pycircuitsim.solver import DCSolver
    from pycircuitsim.logger import Logger

    # Create logger for DC operating point
    dc_log_file = output_path / f"{circuit_name}_dc_op_simulation.lis"
    dc_logger = Logger(circuit_name, dc_log_file)

    with dc_logger:
        # V5 Phase A retry-design: GMIN stepping is a retry fallback.
        has_nn = _circuit_has_nn(circuit)

        def _ac_op_solve(use_gmin: bool):
            s = DCSolver(circuit, logger=dc_logger, use_gmin_stepping=use_gmin)
            with s:
                sol = s.solve()
            return s, sol

        dc_solver, dc_solution = _solve_dc_with_retry(circuit, has_nn, _ac_op_solve)

    if not getattr(dc_solver, "_last_solve_converged", True):
        raise RuntimeError(
            "AC analysis requires a converged DC operating point"
            f"{nn_limiter_note(circuit)}"
        )

    logger.info("DC operating point computed")
    for node, voltage in dc_solution.items():
        if node not in ["0", "GND"]:
            logger.info(f"  V({node}) = {voltage:.6f} V")

    # Step 2: Generate the complete SPICE frequency array.
    sweep_type = params["sweep_type"]
    fstart = params["fstart"]
    fstop = params["fstop"]
    frequencies = build_ac_frequencies(params)

    logger.info(f"AC sweep: {sweep_type.upper()} {len(frequencies)} points from {fstart:.3e} Hz to {fstop:.3e} Hz")

    # Step 3: Solve AC circuit at each frequency
    ac_solver = ACSolver(circuit, dc_solution=dc_solution)
    ac_results = ac_solver.solve(frequencies)

    logger.info(f"AC analysis complete: {len(frequencies)} frequency points")

    # Step 4: Save results to CSV (stdlib csv — mirrors run_dc_sweep, no pandas)
    csv_file = output_path / f"{circuit_name}_ac_sweep.csv"

    # Convert complex node voltages to magnitude + phase columns.
    ac_nodes = [n for n in circuit.get_nodes() if n not in ("0", "GND")]
    columns = {}
    for node in ac_nodes:
        v_complex = ac_results[node]
        columns[f"V({node})_mag"] = np.abs(v_complex)
        columns[f"V({node})_phase"] = np.rad2deg(np.angle(v_complex))

    header = ["frequency"] + list(columns.keys())
    with open(csv_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        for i, freq in enumerate(frequencies):
            row = [f"{freq:.6e}"]
            for key in columns:
                row.append(f"{columns[key][i]:.6e}")
            writer.writerow(row)
    logger.info(f"AC results saved to: {csv_file}")

    # Step 5: Generate Bode plots
    png_file = output_path / f"{circuit_name}_ac_bode.png"
    visualizer.plot_bode(ac_results, circuit.get_nodes(), str(png_file))
    logger.info(f"Bode plot saved to: {png_file}")

    return ac_results
