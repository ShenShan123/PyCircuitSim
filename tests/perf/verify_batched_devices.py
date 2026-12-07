#!/usr/bin/env python3
"""Verification suite for opt-in batched NN device evaluation (V7.7.9 P4).

``PYCIRCUITSIM_NN_BATCHED_DEVICES=1`` lets the solver hand every NN device's
bias to ``prefetch_batched`` before it stamps; devices sharing a checkpoint
then run one forward and one set of backward passes together, and each
device's stamp reads its row from its own evaluation cache. Unlike the
batched VJP (P2), a batch row differs from a batch-1 evaluation in float32
rounding for the values too, so a converged operating point moves, AC
included. A swapped row would stamp one device with another's companion and
still converge, so this file is the guard.

Three levels, no NGSPICE (candidate decks are rendered by the harness and
run by PyCircuitSim only):
  Level 0: the shipped default is OFF; on real bundles of both families,
    batches of devices with different geometry, multiplier and bias stay
    as close to a float64 evaluation of the same network as the shipped
    batch-1 float32 path does (RMS within ``FLOOR_FACTOR`` of it),
    every batched Jacobian is closest to its own device, and a singleton
    group never leaves the batch-1 path.
  Level 1: catalog cells with several devices per checkpoint (DirectNet
    small, TSMC5) agree with the flag-off run on the same axis: node
    voltages within ``VTOL`` for DC, OP and transient analyses, and AC
    responses within ``AC_RTOL`` of their peak. A batched value depends on
    which devices share the batch, so the quiescent SRAM hold, alone and
    with the lagged Jacobian on in both arms, is the spurious charge-current
    probe.
  Level 2: the lever pays, measured as network forward calls, which host
    load cannot perturb.

Usage:
    conda run -n pycircuitsim python tests/perf/verify_batched_devices.py
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "external_compact_models"))

from tests.common.base import parse_no_options  # noqa: E402
from tests.common.circuit_benchmarks import BENCH  # noqa: E402
from tests.common.simple_circuit_catalog import SIMPLE_V2, cases  # noqa: E402
from tests.common.simple_circuit_harness import (  # noqa: E402
    CORNERS, _resolved_analysis, apply_corner, get_case_baked_modelcard,
    render_case_decks, run_candidate_trace,
)
from neural_network.config import CHECKPOINT_DIR  # noqa: E402
import pycircuitsim.models.mosfet_directnet_full as runtime  # noqa: E402
from pycircuitsim.models.mosfet_bsimar_full import NMOS_TFF, PMOS_TFF  # noqa: E402
from pycircuitsim.models.mosfet_directnet_full import (  # noqa: E402
    BATCHED_DEVICES_ENV, NMOS_DNF, PMOS_DNF, prefetch_batched,
)

STEMS = ["tsmc5_dnf_small_nmos", "tsmc5_dnf_xl_pmos",
         "tsmc5_tff_small_nmos", "tsmc12_tff_small_pmos"]
#: Catalog cells with several devices per checkpoint (DirectNet small).
#: ``+lag`` runs both arms with the lagged Jacobian (P5) on, where a refresh
#: batch of some devices follows a commit batch of all of them.
CELLS = ["sram6t_modes:hold", "sram6t_modes:hold+lag", "sram6t_modes:write",
         "nand2:transient", "bias_tree_fanout_17t:operating_point",
         "opamp_rejection:differential_ac"]
LAGGED_ENV = "PYCIRCUITSIM_NN_LAGGED_JACOBIAN"
#: Batches of 4 per (bundle, mode): 16 rows sample the float32 envelope.
BATCHES = 4
#: Over the same biases, the RMS distance of batch rows from a float64
#: evaluation of the same network may be at most this many times that of
#: the shipped batch-1 rows (each row relative to its array's largest
#: entry). The RMS is used because a maximum over 16 rows is dominated by
#: single rows. Measured: batch rows sit up to 2.5x further from float64
#: than batch-1 rows (DirectNet small currents, 1.3e-5 against 5.8e-6), a
#: float32 effect of the batched GEMM. A swapped or mis-seeded row is off
#: by O(1); the own-row check catches it.
FLOOR_FACTOR = 4.0
#: 10 uV: inside the solver's own voltage tolerance at these rails
#: (VNTOL + RELTOL*0.65 V = 65 uV), as for the lagged Jacobian.
VTOL = 1e-5
#: AC response deviation relative to the response's peak magnitude.
AC_RTOL = 1e-3
Result = Tuple[str, bool, str]
_KINDS = ("i", "dI/dV", "q", "dQ/dV")


def _device(stem: str, name: str, nfin: float, multiplier: float,
            caps: bool, nodes: Optional[List[str]] = None) -> Any:
    family, polarity = stem.split("_")[1], stem.split("_")[-1]
    cls = {("dnf", "nmos"): NMOS_DNF, ("dnf", "pmos"): PMOS_DNF,
           ("tff", "nmos"): NMOS_TFF, ("tff", "pmos"): PMOS_TFF}[
               (family, polarity)]
    device = cls(name, nodes or ["d", "g", "s", "b"],
                 str(CHECKPOINT_DIR / f"{stem}_best.pt"),
                 L=16e-9 if stem.startswith("tsmc5_") else 18e-9,
                 NFIN=nfin, multiplier=multiplier)
    if caps:
        device.require_capacitance_jacobians()
    return device


def _rel(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0 if a is None and b is None else float("inf")
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def _float64_eval(device: Any, voltages: Dict[str, float]) -> Tuple:
    """The device's own ``_eval`` with the network and input in float64."""
    reference = copy.copy(device)
    reference._nn_model = copy.deepcopy(device._nn_model).double()
    reference._normalized_input = lambda raw: (
        (raw - np.asarray(device._norm_stats.input_mean, dtype=np.float64))
        / device._input_std)
    reference._eval_cache = reference._cache_voltages = None
    return reference._eval(voltages)


def _one_batch(stem: str, caps: bool, rng: np.random.Generator,
               rows: Dict[str, List[List[float]]]) -> Tuple[bool, bool]:
    """Prefetch one batch of 4; append row deviations from float64 to ``rows``.

    Returns (exactly one forward filled every cache, every batched Jacobian
    is closest to its own device's batch-1 Jacobian).
    """
    sign = 1.0 if stem.endswith("nmos") else -1.0
    batched, single, biases = [], [], []
    for index, (nfin, multiplier) in enumerate(
            ((2.0, 1.0), (4.0, 2.0), (8.0, 1.0), (4.0, 1.0))):
        vds, vgs = rng.uniform(0.02, 0.7, size=2)
        vs = 0.0 if index % 2 == 0 else float(rng.uniform(-0.2, 0.2))
        biases.append({"d": vs + sign * vds, "g": vs + sign * vgs, "s": vs,
                       "b": vs + sign * float(rng.uniform(-0.2, 0.0))})
        # Own node names, so one voltage map biases each device.
        device = _device(stem, f"M{index}", nfin, multiplier, caps,
                         [f"M{index}_{t}" for t in "dgsb"])
        device._batch_devices = True
        batched.append(device)
        single.append(_device(stem, f"R{index}", nfin, multiplier, caps))
    voltages = {f"{device.name}_{t}": bias[t]
                for device, bias in zip(batched, biases) for t in "dgsb"}
    forwards = prefetch_batched([(device, voltages) for device in batched])
    filled = forwards == 1 and all(
        device._cache_answers(device._cache_key(voltages), True)
        for device in batched)
    batch_1 = [device._eval(bias) for device, bias in zip(single, biases)]
    own_rows = True
    for index, device in enumerate(batched):
        got = device._eval(voltages)
        exact = _float64_eval(single[index], biases[index])
        for k in range(4):
            if exact[k] is None:
                continue
            rows["batched"][k].append(_rel(got[k], exact[k]))
            rows["batch-1"][k].append(_rel(batch_1[index][k], exact[k]))
        own = _rel(got[1], batch_1[index][1])
        own_rows &= all(own < _rel(got[1], other[1])
                        for j, other in enumerate(batch_1) if j != index)
    return filled, own_rows


def level0() -> List[Result]:
    """Default off; batch rows are as accurate as batch-1 rows."""
    saved = os.environ.pop(BATCHED_DEVICES_ENV, None)
    try:
        default_on = _device(STEMS[0], "M0", 2.0, 1.0, False)._batch_devices
    finally:
        if saved is not None:
            os.environ[BATCHED_DEVICES_ENV] = saved
    results: List[Result] = [(
        f"shipped default {BATCHED_DEVICES_ENV} is OFF", not default_on,
        "ON BY DEFAULT" if default_on else "device default = False")]
    rng = np.random.default_rng(7794)
    for stem in STEMS:
        for caps in (False, True):
            rows: Dict[str, List[List[float]]] = {
                "batched": [[] for _ in range(4)],
                "batch-1": [[] for _ in range(4)]}
            filled = own_rows = True
            for _ in range(BATCHES):
                batch_filled, batch_own = _one_batch(stem, caps, rng, rows)
                filled &= batch_filled
                own_rows &= batch_own
            rms = {arm: [float(np.sqrt(np.mean(np.square(values))))
                         if values else 0.0 for values in kinds]
                   for arm, kinds in rows.items()}
            within = all(rms["batched"][k] <= FLOOR_FACTOR * rms["batch-1"][k]
                         for k in range(4))
            detail = ", ".join(
                f"{kind} {rms['batched'][k]:.1e}/{rms['batch-1'][k]:.1e}"
                for k, kind in enumerate(_KINDS) if rms["batch-1"][k])
            results.append((
                f"{stem} {'transient' if caps else 'dc'} {BATCHES}x4 rows",
                filled and own_rows and within,
                f"one forward/batch {filled}; own rows {own_rows}; "
                f"RMS vs float64 batched/batch-1: {detail}"))
    # A singleton group stays on the batch-1 path: nothing is prefetched.
    lone = _device(STEMS[0], "M9", 2.0, 1.0, False)
    lone._batch_devices = True
    bias = {"d": 0.3, "g": 0.4, "s": 0.0, "b": 0.0}
    untouched = (prefetch_batched([(lone, bias)]) == 0
                 and lone._eval_cache is None)
    results.append((
        "singleton group is not batched", untouched,
        "batch-1 path" if untouched else "PREFETCHED A SINGLETON"))
    return results


def _cell(case_id: str, name: str, batched: bool, work: Path,
          lagged: bool = False) -> Tuple[Any, Dict[str, int]]:
    """Run one catalog analysis; count network forward calls."""
    case = {c.case_id: c for c in cases(score_version=SIMPLE_V2)}[case_id]
    analysis = next(a for a in case.analyses if a.name == name)
    corner = CORNERS["nominal"]
    bt = apply_corner(BENCH["TSMC5"], corner)
    resolved = _resolved_analysis(case, analysis, bt, corner)
    deck, _ = render_case_decks(
        case, resolved, BENCH["TSMC5"], corner,
        baked_lib=get_case_baked_modelcard(case, bt, work), model_level=75)
    counts = {"forwards": 0, "rows": 0}
    forward = runtime._FullTerminalNNBase._forward_model

    def counting(self: Any, x: torch.Tensor,
                 tech_codes: Optional[torch.Tensor] = None) -> torch.Tensor:
        counts["forwards"] += 1
        counts["rows"] += int(x.shape[0])
        return forward(self, x, tech_codes)

    os.environ[BATCHED_DEVICES_ENV] = "1" if batched else "0"
    os.environ[LAGGED_ENV] = "1" if lagged else "0"
    runtime._FullTerminalNNBase._forward_model = counting
    try:
        trace, _ = run_candidate_trace(
            deck, resolved, work, f"{name}_{int(batched)}")
    finally:
        runtime._FullTerminalNNBase._forward_model = forward
        os.environ.pop(BATCHED_DEVICES_ENV, None)
        os.environ.pop(LAGGED_ENV, None)
    return trace, counts


_RUNS: Dict[str, Dict[bool, Tuple[Any, Dict[str, int]]]] = {}


def _cells() -> None:
    os.environ["PYCIRCUITSIM_NN_FORCE_LEVEL"] = "75"
    for polarity in ("NMOS", "PMOS"):
        os.environ[f"PYCIRCUITSIM_NN_CHECKPOINT_DNF_{polarity}"] = (
            f"tsmc5_dnf_small_{polarity.lower()}")
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
            dir=PROJECT_ROOT / "results", prefix="verify_batched_dev_") as tmp:
        for spec in CELLS:
            case_id, name = spec.split(":")
            name, _, extra = name.partition("+")
            work = Path(tmp) / case_id / (name + extra)
            work.mkdir(parents=True)
            _RUNS[spec] = {flag: _cell(case_id, name, flag, work,
                                       lagged=extra == "lag")
                           for flag in (False, True)}


def level1() -> List[Result]:
    """Flag-on runs match flag-off on the same axis within tolerance."""
    _cells()
    results: List[Result] = []
    for spec, arms in _RUNS.items():
        (off, off_counts), (on, _) = arms[False], arms[True]
        same_axis = (np.shape(off.axis) == np.shape(on.axis)
                     and np.array_equal(off.axis, on.axis))
        ac = spec.endswith("_ac")
        worst = 0.0
        for signal in off.signals:
            if not ac and not signal.startswith("v("):
                continue
            a = np.asarray(off.signals[signal])
            b = np.asarray(on.signals[signal])
            if not same_axis or a.shape != b.shape:
                worst = float("inf")
                break
            deviation = float(np.max(np.abs(a - b)))
            if ac:
                deviation /= max(float(np.max(np.abs(a))), 1e-300)
            worst = max(worst, deviation)
        tolerance = AC_RTOL if ac else VTOL
        unbatched_off = off_counts["rows"] == off_counts["forwards"]
        results.append((
            f"{spec} batched == stock", worst <= tolerance and unbatched_off,
            f"max {'relative |dH|' if ac else '|dV|'} {worst:.2e} "
            f"(tol {tolerance:.0e}); same axis {same_axis}; flag-off "
            f"batch-1 only {unbatched_off}"))
    return results


def level2() -> List[Result]:
    """Network forward calls fall by at least a third."""
    results: List[Result] = []
    for spec, arms in _RUNS.items():
        off, on = arms[False][1], arms[True][1]
        ratio = on["forwards"] / max(off["forwards"], 1)
        results.append((
            f"{spec} forward calls", ratio <= 2.0 / 3.0,
            f"{off['forwards']} -> {on['forwards']} ({ratio:.2f}x), "
            f"{on['rows'] / max(on['forwards'], 1):.1f} rows per call"))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parse_no_options(__doc__ or "", argv)
    torch.set_num_threads(1)
    print("=" * 72)
    print("Batched NN devices (PYCIRCUITSIM_NN_BATCHED_DEVICES) verification")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("=" * 72)

    all_results: List[Result] = []
    for name, fn in [("Level 0 (default off, rows match batch-1)", level0),
                     ("Level 1 (catalog cells within tolerance)", level1),
                     ("Level 2 (the lever pays)", level2)]:
        print(f"\n--- {name} ---")
        try:
            batch = fn()
        except Exception as exc:  # fail loud, keep going
            import traceback
            traceback.print_exc()
            batch = [(name, False, f"EXCEPTION: {exc}")]
        for label, ok, detail in batch:
            print(f"  [{'PASS' if ok else 'FAIL'}] {label:48s} {detail}")
        all_results.extend(batch)

    n_pass = sum(1 for _, ok, _ in all_results if ok)
    print("\n" + "=" * 72)
    print(f"RESULT: {n_pass}/{len(all_results)} PASS")
    print("=" * 72)
    return 0 if n_pass == len(all_results) else 1


if __name__ == "__main__":
    sys.exit(main())
