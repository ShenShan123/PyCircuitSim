#!/usr/bin/env python3
"""Verification suite for the opt-in lagged NN Jacobian (V7.7.9 P5).

``PYCIRCUITSIM_NN_LAGGED_JACOBIAN=1`` makes the transient commit evaluate NN
devices value-only (one grad-enabled forward, no backward pass) and lets the
next step's first Newton iteration stamp those exact values with the
device's last computed Jacobian. That iteration is accepted only when the
stamped linearization predicts every lagged device's currents and charges at
the candidate solution within the current a voltage-tolerance perturbation
would drive (``lagged_prediction_holds``). The values are exact; only the
Newton path moves. A broken value-only path would corrupt charge history
silently, and a broken acceptance test would accept stale linearizations, so
this file is the guard.

Three levels, no NGSPICE (candidate decks are rendered by the harness and
run by PyCircuitSim only):
  Level 0: the shipped default is OFF; the value-only forward reproduces the
    stamp path's currents and charges bit for bit on real bundles of both
    families; with the flag off no stamp is ever lagged.
  Level 1: catalog transients agree with the flag-off march on the same
    time grid, within ``VTOL`` on every node voltage.
  Level 2: the lever pays, measured as full NN evaluations (forward plus
    backward), which host load cannot perturb.

Usage:
    conda run -n pycircuitsim python tests/perf/verify_lagged_jacobian.py
"""
from __future__ import annotations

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
import pycircuitsim.models.mosfet_directnet as runtime  # noqa: E402
from pycircuitsim.models.mosfet_bsimar import NMOS_TFF, PMOS_TFF  # noqa: E402
from pycircuitsim.models.mosfet_directnet import (  # noqa: E402
    LAGGED_JACOBIAN_ENV, NMOS_DNF, PMOS_DNF,
)

STEMS = ["tsmc5_dnf_small_nmos", "tsmc5_dnf_xl_pmos",
         "tsmc5_tff_small_nmos", "tsmc12_tff_small_pmos"]
#: DirectNet-small catalog transients (TSMC5, nominal); BSIM-AR timings for
#: the same lever are campaign evidence, not a gate, at ~7 min per march.
TRANSIENTS = ["inverter_energy:switching", "nand2:transient",
              "sram6t_modes:write"]
#: 10 uV: well inside the solver's own voltage tolerance at these rails
#: (VNTOL + RELTOL*0.65 V = 65 uV); V7.7.9 measured at most 9.1e-8 V on
#: these cells. Not gated: nor2 v(pint), a node held only by two off PMOS,
#: moves 8.5 uV, and the batched VJP alone moves it 6.8 uV.
VTOL = 1e-5
Result = Tuple[str, bool, str]


def _device(stem: str):
    family, polarity = stem.split("_")[1], stem.split("_")[-1]
    cls = {("dnf", "nmos"): NMOS_DNF, ("dnf", "pmos"): PMOS_DNF,
           ("tff", "nmos"): NMOS_TFF, ("tff", "pmos"): PMOS_TFF}[
               (family, polarity)]
    device = cls("M1", ["d", "g", "s", "b"],
                 str(CHECKPOINT_DIR / f"{stem}_best.pt"),
                 L=16e-9 if stem.startswith("tsmc5_") else 18e-9, NFIN=4.0,
                 vt_code=0)
    device.require_capacitance_jacobians()
    return device


def level0() -> List[Result]:
    """Default off; the value-only forward is the stamp path's forward."""
    saved = os.environ.pop(LAGGED_JACOBIAN_ENV, None)
    try:
        default_off = _device(STEMS[0])._lag_jacobian is False
    finally:
        if saved is not None:
            os.environ[LAGGED_JACOBIAN_ENV] = saved
    results: List[Result] = [(
        f"shipped default {LAGGED_JACOBIAN_ENV} is OFF", default_off,
        "device default = False" if default_off else "ON BY DEFAULT")]
    rng = np.random.default_rng(779)
    for stem in STEMS:
        sign = 1.0 if stem.endswith("nmos") else -1.0
        full, lagged = _device(stem), _device(stem)
        lagged._lag_jacobian = True
        same = True
        for _ in range(8):
            vds, vgs = rng.uniform(0.02, 0.7, size=2)
            voltages = {"d": sign * vds, "g": sign * vgs, "s": 0.0,
                        "b": sign * float(rng.uniform(-0.2, 0.0))}
            values = lagged._values(voltages)
            reference = full._eval(voltages)
            same &= values[1] is None and values[3] is None
            same &= (np.array_equal(values[0], reference[0])
                     and np.array_equal(values[2], reference[2]))
        results.append((
            f"{stem} value-only == stamp values", bool(same),
            "byte-identical, no Jacobian" if same else "DIVERGED"))
    return results


def _march(case_id: str, name: str, lagged: bool, work: Path
           ) -> Tuple[Any, Dict[str, int]]:
    """Run one catalog transient; count full and lagged NN evaluations."""
    case = {c.case_id: c for c in cases(score_version=SIMPLE_V2)}[case_id]
    analysis = next(a for a in case.analyses if a.name == name)
    corner = CORNERS["nominal"]
    bt = apply_corner(BENCH["TSMC5"], corner)
    resolved = _resolved_analysis(case, analysis, bt, corner)
    deck, _ = render_case_decks(
        case, resolved, BENCH["TSMC5"], corner,
        baked_lib=get_case_baked_modelcard(case, bt, work), model_level=75)
    counts = {"full": 0, "lagged": 0}
    evaluate = runtime._FullTerminalNNBase._eval

    def counting(self: Any, voltages: Dict[str, float],
                 jacobian: bool = True) -> Any:
        before = self._eval_cache
        result = evaluate(self, voltages, jacobian)
        if self._eval_cache is not before and result[1] is not None:
            stamp = self._lagged_stamp
            lag = stamp is not None and result[1] is stamp[1]
            counts["lagged" if lag else "full"] += 1
        return result

    os.environ[LAGGED_JACOBIAN_ENV] = "1" if lagged else "0"
    runtime._FullTerminalNNBase._eval = counting
    try:
        trace, _ = run_candidate_trace(
            deck, resolved, work, f"{name}_{int(lagged)}")
    finally:
        runtime._FullTerminalNNBase._eval = evaluate
        os.environ.pop(LAGGED_JACOBIAN_ENV, None)
    return trace, counts


def _marches() -> Dict[str, Dict[bool, Tuple[Any, Dict[str, int]]]]:
    os.environ["PYCIRCUITSIM_NN_FORCE_LEVEL"] = "75"
    for polarity in ("NMOS", "PMOS"):
        os.environ[f"PYCIRCUITSIM_NN_CHECKPOINT_DNF_{polarity}"] = (
            f"tsmc5_dnf_small_{polarity.lower()}")
    runs: Dict[str, Dict[bool, Tuple[Any, Dict[str, int]]]] = {}
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
            dir=PROJECT_ROOT / "results", prefix="verify_lagged_") as tmp:
        for spec in TRANSIENTS:
            case_id, name = spec.split(":")
            work = Path(tmp) / case_id / name
            work.mkdir(parents=True)
            runs[spec] = {flag: _march(case_id, name, flag, work)
                          for flag in (False, True)}
    return runs


_RUNS: Dict[str, Dict[bool, Tuple[Any, Dict[str, int]]]] = {}


def level1() -> List[Result]:
    """Flag-on marches match flag-off on the same grid within VTOL."""
    _RUNS.update(_marches())
    results: List[Result] = []
    for spec, arms in _RUNS.items():
        (off, off_counts), (on, _on_counts) = arms[False], arms[True]
        same_grid = np.array_equal(off.axis, on.axis)
        voltages = [s for s in off.signals if s.startswith("v(")]
        worst = max(float(np.max(np.abs(
            np.asarray(off.signals[s]) - np.asarray(on.signals[s]))))
            for s in voltages) if same_grid else float("inf")
        never_lagged_off = off_counts["lagged"] == 0
        results.append((
            f"{spec} lagged == stock", same_grid and worst <= VTOL
            and never_lagged_off,
            f"max |dV| {worst:.2e} V (tol {VTOL:.0e}); same grid "
            f"{same_grid}; flag-off lagged stamps {off_counts['lagged']}"))
    return results


def level2() -> List[Result]:
    """Full (forward + backward) evaluations fall by at least half."""
    results: List[Result] = []
    for spec, arms in _RUNS.items():
        off, on = arms[False][1]["full"], arms[True][1]["full"]
        ratio = on / max(off, 1)
        results.append((
            f"{spec} full evaluations", ratio <= 0.5,
            f"{off} -> {on} ({ratio:.2f}x), lagged stamps "
            f"{arms[True][1]['lagged']}"))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parse_no_options(__doc__ or "", argv)
    torch.set_num_threads(1)
    print("=" * 72)
    print("Lagged NN Jacobian (PYCIRCUITSIM_NN_LAGGED_JACOBIAN) verification")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("=" * 72)

    all_results: List[Result] = []
    for name, fn in [("Level 0 (default off, values exact)", level0),
                     ("Level 1 (march within voltage tolerance)", level1),
                     ("Level 2 (the lever still pays)", level2)]:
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
