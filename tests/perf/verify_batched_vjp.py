#!/usr/bin/env python3
"""Verification suite for the opt-in batched NN Jacobian (V7.7.9 P2).

``PYCIRCUITSIM_NN_BATCHED_VJP=1`` replaces the three (DC/OP) or six
(transient/AC) sequential ``torch.autograd.grad`` calls in
``_FullTerminalNNBase._eval`` with one ``is_grads_batched`` backward pass
over one-hot cotangents. The forward pass is untouched, so stamped currents
and charges must stay bit-identical; only the Jacobian may change, by float32
summation order. A seeding error would swap or zero whole Jacobian rows,
which converged values cannot reveal, so this file is the guard.

Three levels, no NGSPICE (the reference is the sequential path):
  Level 0: the shipped default is OFF, and with the flag on every stamped
    value (currents, charges) is bit-identical to the flag-off path.
  Level 1: Jacobians agree to float32 tolerance across both families,
    both polarities, DC and transient modes, and the AR cache off and on.
  Level 2: the lever is faster on the shipped transient configuration,
    timed interleaved so host load affects both paths alike.

Tolerance: 1e-4 of the largest entry of each 4x4 Jacobian, as in
``verify_ar_cache.py``. Measured on the gate's stems (V7.7.9), the two paths
differ by at most 2.9e-5 of that scale, while the shipped sequential float32
path itself departs from a float64 evaluation of the same network by up to
4e-5; the batched path's float64 error is the same order. A cotangent
seeding error moves whole rows by O(1).

Usage:
    conda run -n pycircuitsim python tests/perf/verify_batched_vjp.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "external_compact_models"))

from tests.common.base import parse_no_options  # noqa: E402
import neural_network.models.transformer as transformer_mod  # noqa: E402
from neural_network.config import CHECKPOINT_DIR  # noqa: E402
from pycircuitsim.models.mosfet_bsimar import NMOS_TFF, PMOS_TFF  # noqa: E402
from pycircuitsim.models.mosfet_directnet import (  # noqa: E402
    BATCHED_VJP_ENV, NMOS_DNF, PMOS_DNF,
)

# Both families, both polarities, two technologies, small and large sizes.
STEMS = [
    "tsmc5_dnf_small_nmos",
    "tsmc5_dnf_xl_pmos",
    "tsmc12_dnf_medium_nmos",
    "tsmc5_tff_small_nmos",
    "tsmc5_tff_small_pmos",
    "tsmc12_tff_small_pmos",
]
RTOL = 1e-4
Result = Tuple[str, bool, str]
Evaluation = Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]


def _device(stem: str, batched: bool, caps: bool):
    family, polarity = stem.split("_")[1], stem.split("_")[-1]
    cls = {("dnf", "nmos"): NMOS_DNF, ("dnf", "pmos"): PMOS_DNF,
           ("tff", "nmos"): NMOS_TFF, ("tff", "pmos"): PMOS_TFF}[
               (family, polarity)]
    device = cls(
        "M1", ["d", "g", "s", "b"], str(CHECKPOINT_DIR / f"{stem}_best.pt"),
        L=16e-9 if stem.startswith("tsmc5_") else 18e-9, NFIN=4.0,
        temperature=300.15,
        vt_code=0,
    )
    device._batched_vjp = batched
    if caps:
        device.require_capacitance_jacobians()
    return device


def _biases(polarity: str, count: int, seed: int) -> List[Dict[str, float]]:
    """Operating biases (|Vds|, |Vgs| to 0.7 V, reverse body) with a
    lifted source on half of them; PMOS mirrors the signs."""
    sign = 1.0 if polarity == "nmos" else -1.0
    rng = np.random.default_rng(seed)
    biases = []
    for index in range(count):
        v_s = 0.0 if index % 2 == 0 else float(rng.uniform(-0.2, 0.2))
        vds, vgs = rng.uniform(0.02, 0.7, size=2)
        vbs = rng.uniform(-0.2, 0.0)
        biases.append({"d": v_s + sign * vds, "g": v_s + sign * vgs,
                       "s": v_s, "b": v_s + sign * vbs})
    return biases


def _pair(stem: str, caps: bool, count: int = 16
          ) -> List[Tuple[Evaluation, Evaluation]]:
    sequential = _device(stem, False, caps)
    batched = _device(stem, True, caps)
    return [(sequential._eval(v), batched._eval(v))
            for v in _biases(stem.split("_")[-1], count, seed=len(stem))]


def level0() -> List[Result]:
    """Default off; with the flag on, stamped values stay bit-identical."""
    results: List[Result] = []
    env = {key: value for key, value in os.environ.items()
           if key != BATCHED_VJP_ENV}
    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path[:0] = [%r, %r];"
         "from pycircuitsim.models.mosfet_directnet import NMOS_DNF;"
         "from neural_network.config import CHECKPOINT_DIR;"
         "d = NMOS_DNF('M', list('dgsb'), str(CHECKPOINT_DIR / %r),"
         " L=1.6e-8, NFIN=2.0, vt_code=0); print(d._batched_vjp)"
         % (str(PROJECT_ROOT), str(PROJECT_ROOT / "external_compact_models"),
            f"{STEMS[0]}_best.pt")],
        capture_output=True, text=True, env=env)
    default_off = probe.stdout.strip() == "False"
    results.append((
        f"shipped default {BATCHED_VJP_ENV} is OFF", default_off,
        f"device default = {probe.stdout.strip() or probe.stderr.strip()[-80:]}"))

    for stem in STEMS:
        same = all(
            np.array_equal(seq[i], bat[i])
            for caps in (False, True)
            for seq, bat in _pair(stem, caps)
            for i in (0, 2))
        results.append((
            f"{stem} values bit-identical", same,
            "currents and charges byte-identical" if same else "DIVERGED"))
    return results


def level1() -> List[Result]:
    """Jacobians agree to float32 tolerance, AR cache off and on."""
    results: List[Result] = []
    saved = transformer_mod._AR_CACHE
    try:
        for ar_cache in (False, True):
            transformer_mod._AR_CACHE = ar_cache
            for stem in STEMS:
                if ar_cache and "_tff_" not in stem:
                    continue
                worst = 0.0
                for caps in (False, True):
                    for seq, bat in _pair(stem, caps):
                        for index in (1, 3) if caps else (1,):
                            scale = max(float(np.abs(seq[index]).max()), 1e-30)
                            worst = max(worst, float(
                                np.abs(seq[index] - bat[index]).max()) / scale)
                label = f"{stem}{' +AR cache' if ar_cache else ''} jacobian"
                results.append((
                    label, worst <= RTOL,
                    f"max |dJ|/max|J| {worst:.2e} (tol {RTOL:.0e})"))
    finally:
        transformer_mod._AR_CACHE = saved
    return results


def level2() -> List[Result]:
    """The batched Jacobian is faster on the shipped transient path."""
    torch.set_num_threads(1)
    results: List[Result] = []
    for stem, calls in (("tsmc5_dnf_small_nmos", 400),
                        ("tsmc5_tff_small_nmos", 30)):
        devices = {flag: _device(stem, flag, True) for flag in (False, True)}
        timings: Dict[bool, List[float]] = {False: [], True: []}
        for call in range(calls + 4):
            for flag in (False, True):
                v = {"d": 0.4 + 1e-5 * call, "g": 0.5, "s": 0.0, "b": 0.0}
                t0 = time.perf_counter()
                devices[flag]._eval(v)
                if call >= 4:
                    timings[flag].append(time.perf_counter() - t0)
        off, on = (float(np.median(timings[flag])) for flag in (False, True))
        results.append((
            f"{stem} transient eval faster", off / on > 1.2,
            f"{off * 1e3:.2f} ms -> {on * 1e3:.2f} ms ({off / on:.2f}x)"))
    return results


def main(argv: Optional[List[str]] = None) -> int:
    parse_no_options(__doc__ or "", argv)
    print("=" * 72)
    print("Batched NN Jacobian (PYCIRCUITSIM_NN_BATCHED_VJP) verification")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("=" * 72)

    all_results: List[Result] = []
    for name, fn in [("Level 0 (default off, values exact)", level0),
                     ("Level 1 (jacobian within float32 noise)", level1),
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
