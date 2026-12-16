#!/usr/bin/env python3
"""Verification suite for the opt-in NN device bypass (V7.7.9, plan P5).

``PYCIRCUITSIM_NN_DEVICE_BYPASS=1`` lets the transient solver permit SPICE
device bypass for one march: a device whose source-relative inputs all lie
within ``RELTOL*max(|x|,|x0|) + VNTOL`` of its last full evaluation, and
whose predicted current change passes SPICE's current test, answers with
that evaluation's tangent plane instead of a forward pass. The answer
replaces model values inside the window, so the march moves; a bypass that
leaked outside a transient march would change DC and AC results silently,
and a broken window would accept a stale linearization. This file is the
guard.

Four levels, no NGSPICE (candidate decks are rendered by the harness and
run by PyCircuitSim only):
  Level 0: the shipped default is OFF; on real bundles of both families an
    in-window bias is answered with the exact tangent plane and no forward
    pass, an out-of-window bias is evaluated, and without the transient
    permission the knob changes nothing.
  Level 1: catalog transients agree with the flag-off march on the same
    time grid within ``VTOL`` on every node voltage, and bypass really ran.
  Level 2: DC and AC analyses are byte-identical with the flag on.
  Level 3: the lever pays, measured as network forward calls, which host
    load cannot perturb.

Usage:
    conda run -n pycircuitsim python tests/perf/verify_device_bypass.py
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
    DEVICE_BYPASS_ENV, NMOS_DNF, PMOS_DNF,
)

STEMS = ["tsmc5_dnf_small_nmos", "tsmc5_dnf_xl_pmos",
         "tsmc5_tff_small_nmos", "tsmc12_tff_small_pmos"]
#: The transient solver's (RELTOL, VNTOL, ABSTOL) permission.
TOLERANCES = (1e-4, 1e-7, 1e-12)
#: DirectNet-small catalog transients (TSMC5, nominal); BSIM-AR timings for
#: the same lever are campaign evidence, not a gate, at ~10 min per march.
TRANSIENTS = ["inverter_energy:switching", "nand2:transient",
              "sram6t_modes:write", "sram6t_modes:hold"]
#: DC and AC analyses of the same family: bypass must not reach them.
STATIC = ["inverter_energy:vtc", "unity_gain_buffer:closed_loop_ac"]
#: 10 uV: well inside the solver's own voltage tolerance at these rails
#: (VNTOL + RELTOL*0.65 V = 65 uV); V7.7.9 measured at most 9.3e-8 V on
#: these cells. Not gated: nor2 v(pint), a node held only by two off PMOS,
#: moves 5.0 uV, and the batched VJP alone moves it 6.8 uV.
VTOL = 1e-5
#: Forward calls with bypass on over off; V7.7.9 measured 0.14-0.48x here.
FORWARD_RATIO = 0.6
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
    """Default off; exact tangent plane in the window; inert unpermitted."""
    saved = os.environ.pop(DEVICE_BYPASS_ENV, None)
    try:
        default_off = _device(STEMS[0])._bypass is False
        off_devices = {stem: _device(stem) for stem in STEMS}
        os.environ[DEVICE_BYPASS_ENV] = "1"
        on_devices = {stem: _device(stem) for stem in STEMS}
    finally:
        os.environ.pop(DEVICE_BYPASS_ENV, None)
        if saved is not None:
            os.environ[DEVICE_BYPASS_ENV] = saved
    results: List[Result] = [(
        f"shipped default {DEVICE_BYPASS_ENV} is OFF", default_off,
        "device default = False" if default_off else "ON BY DEFAULT")]
    rng = np.random.default_rng(779)
    for stem in STEMS:
        sign = 1.0 if stem.endswith("nmos") else -1.0
        device, reference = on_devices[stem], off_devices[stem]
        calls: List[int] = []
        forward = device._forward_model

        def counted(x: torch.Tensor, *args: Any) -> torch.Tensor:
            calls.append(1)
            return forward(x, *args)

        device._forward_model = counted
        inert = exact = refused = True
        for _ in range(4):
            vds, vgs = rng.uniform(0.2, 0.7, size=2)
            anchor_v = {"d": sign * vds, "g": sign * vgs, "s": 0.0,
                        "b": sign * float(rng.uniform(-0.2, 0.0))}
            inside = {**anchor_v, "d": anchor_v["d"] + sign * 2e-6}
            outside = {**anchor_v, "d": anchor_v["d"] + sign * 1e-3}
            # Unpermitted, the knob is byte-identical to the shipped path.
            for voltages in (anchor_v, inside):
                got, want = device._eval(voltages), reference._eval(voltages)
                inert &= all(np.array_equal(g, w) for g, w in zip(got, want))
            device._eval(anchor_v)
            anchor = device._eval_cache
            device.permit_bypass(TOLERANCES)
            before = len(calls)
            got = device._eval(inside)
            delta = (np.asarray(device._cache_key(inside))
                     - np.asarray(device._cache_key(anchor_v)))
            exact &= (len(calls) == before
                      and device._bypass_key is not None
                      and np.array_equal(got[0], anchor[0] + anchor[1] @ delta)
                      and np.array_equal(got[2], anchor[2] + anchor[3] @ delta)
                      and got[1] is anchor[1] and got[3] is anchor[3])
            device.permit_bypass(None)  # ends the march: drop the surrogate
            exact &= device._eval_cache is None
            device._eval(anchor_v)
            device.permit_bypass(TOLERANCES)
            before = len(calls)
            got = device._eval(outside)
            refused &= (len(calls) == before + 1 and all(
                np.array_equal(g, w)
                for g, w in zip(got, reference._eval(outside))))
            device.permit_bypass(None)
        results.append((
            f"{stem} unpermitted == stock", bool(inert),
            "byte-identical" if inert else "DIVERGED"))
        results.append((
            f"{stem} window answers exactly", bool(exact and refused),
            "tangent plane, no forward; outside evaluated; dropped on exit"
            if exact and refused else
            f"exact {bool(exact)}, outside evaluated {bool(refused)}"))
    return results


def _render(spec: str, work: Path) -> Tuple[str, Any]:
    case_id, name = spec.split(":")
    case = {c.case_id: c for c in cases(score_version=SIMPLE_V2)}[case_id]
    analysis = next(a for a in case.analyses if a.name == name)
    corner = CORNERS["nominal"]
    bt = apply_corner(BENCH["TSMC5"], corner)
    resolved = _resolved_analysis(case, analysis, bt, corner)
    deck, _ = render_case_decks(
        case, resolved, BENCH["TSMC5"], corner,
        baked_lib=get_case_baked_modelcard(case, bt, work), model_level=75)
    return deck, resolved


def _run(spec: str, bypass: bool, work: Path
         ) -> Tuple[Any, Dict[str, int]]:
    """Run one catalog analysis; count forward calls and bypass answers."""
    deck, resolved = _render(spec, work)
    counts = {"forward": 0, "bypass": 0}
    base = runtime._FullTerminalNNBase
    forward, answer = base._forward_model, base._bypass_answer

    def counted_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        counts["forward"] += 1
        return forward(self, *args, **kwargs)

    def counted_answer(self: Any, key: Any) -> Any:
        result = answer(self, key)
        counts["bypass"] += result is not None
        return result

    os.environ[DEVICE_BYPASS_ENV] = "1" if bypass else "0"
    base._forward_model = counted_forward
    base._bypass_answer = counted_answer
    try:
        trace, _ = run_candidate_trace(
            deck, resolved, work, f"{spec.split(':')[1]}_{int(bypass)}")
    finally:
        base._forward_model = forward
        base._bypass_answer = answer
        os.environ.pop(DEVICE_BYPASS_ENV, None)
    return trace, counts


Runs = Dict[str, Dict[bool, Tuple[Any, Dict[str, int]]]]
_RUNS: Runs = {}


def _marches(specs: List[str]) -> Runs:
    os.environ["PYCIRCUITSIM_NN_FORCE_LEVEL"] = "75"
    for polarity in ("NMOS", "PMOS"):
        os.environ[f"PYCIRCUITSIM_NN_CHECKPOINT_DNF_{polarity}"] = (
            f"tsmc5_dnf_small_{polarity.lower()}")
    runs: Runs = {}
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
            dir=PROJECT_ROOT / "results", prefix="verify_bypass_") as tmp:
        for spec in specs:
            work = Path(tmp) / spec.replace(":", "_")
            work.mkdir(parents=True)
            runs[spec] = {flag: _run(spec, flag, work)
                          for flag in (False, True)}
    return runs


def level1() -> List[Result]:
    """Flag-on marches match flag-off on the same grid within VTOL."""
    _RUNS.update(_marches(TRANSIENTS))
    results: List[Result] = []
    for spec in TRANSIENTS:
        (off, off_counts), (on, on_counts) = _RUNS[spec][False], _RUNS[spec][True]
        same_grid = np.array_equal(off.axis, on.axis)
        voltages = [s for s in off.signals if s.startswith("v(")]
        worst = max(float(np.max(np.abs(
            np.asarray(off.signals[s]) - np.asarray(on.signals[s]))))
            for s in voltages) if same_grid else float("inf")
        engaged = off_counts["bypass"] == 0 and on_counts["bypass"] > 0
        results.append((
            f"{spec} bypass == stock", same_grid and worst <= VTOL and engaged,
            f"max |dV| {worst:.2e} V (tol {VTOL:.0e}); same grid "
            f"{same_grid}; bypass answers off/on {off_counts['bypass']}/"
            f"{on_counts['bypass']}"))
    return results


def level2() -> List[Result]:
    """DC and AC analyses never see a bypass answer: byte-identical."""
    runs = _marches(STATIC)
    results: List[Result] = []
    for spec in STATIC:
        (off, _), (on, on_counts) = runs[spec][False], runs[spec][True]
        same = (np.array_equal(off.axis, on.axis)
                and set(off.signals) == set(on.signals)
                and all(np.array_equal(np.asarray(off.signals[s]),
                                       np.asarray(on.signals[s]))
                        for s in off.signals))
        results.append((
            f"{spec} unchanged by the flag", same and on_counts["bypass"] == 0,
            f"byte-identical {same}; bypass answers {on_counts['bypass']}"))
    return results


def level3() -> List[Result]:
    """Network forward calls fall to at most FORWARD_RATIO."""
    results: List[Result] = []
    for spec in TRANSIENTS:
        off = _RUNS[spec][False][1]["forward"]
        on = _RUNS[spec][True][1]["forward"]
        ratio = on / max(off, 1)
        results.append((
            f"{spec} forward calls", ratio <= FORWARD_RATIO,
            f"{off} -> {on} ({ratio:.2f}x, limit {FORWARD_RATIO})"))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parse_no_options(__doc__ or "", argv)
    torch.set_num_threads(1)
    print("=" * 72)
    print("NN device bypass (PYCIRCUITSIM_NN_DEVICE_BYPASS) verification")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("=" * 72)

    all_results: List[Result] = []
    for name, fn in [("Level 0 (default off, exact window)", level0),
                     ("Level 1 (march within voltage tolerance)", level1),
                     ("Level 2 (DC and AC untouched)", level2),
                     ("Level 3 (the lever still pays)", level3)]:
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
