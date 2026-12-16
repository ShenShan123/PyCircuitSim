#!/usr/bin/env python3
"""Amplifier-band output-conductance screen (diagnostic, not a gate).

Open-loop amplifier AC misses come from NN saturation gds error at sub-µA to
µA bias (docs/accuracy/2026-12-04-amplifier-ac-attribution.md). Matched input
pairs cancel common current error; what survives is the drain-current error
*difference* across the pair's Vds mismatch, divided by gm — an input-referred
offset. This screen measures that directly, on a dense grid at the circuit
bench geometry, so candidate bundles can be ranked without a circuit solve.

For each technology and polarity, at the bench L/NFIN/VT/temperature:
  * gate biases are chosen from the label Id-Vgs curve so the drain current per
    fin hits each value of ``CURRENT_DENSITIES_A_PER_FIN``;
  * Vds runs from ``VDS_START_V`` to VDD in ``VDS_STEP_V`` steps at each body
    bias in ``VBS_V``; only saturated points (label gm/gds >= ``MIN_GAIN``)
    are scored;
  * labels come from the dataset generator's PyCMG path (identical to the
    runtime LEVEL=72 reference), derivatives by central differences;
  * the candidate is the runtime NN device class, so its gm/gds are exactly
    what the circuit solver stamps.

Reported per device: relative Id, gm and gds error (median, p90), and the
pair offset ``|e(Vds + PAIR_STEP_V) - e(Vds)| / gm_label`` in µV, where
``e = Id_nn - Id_label``. Exit codes: 0 completed, 2 invalid invocation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[_var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_compact_models"))

TECHS: Tuple[str, ...] = ("TSMC5", "TSMC6", "TSMC7", "TSMC12", "TSMC16")
DEVICES: Tuple[str, ...] = ("nmos", "pmos")
FAMILY_TAG = {75: "dnf", 76: "tff"}
SIZES: Tuple[str, ...] = ("small", "medium", "large", "xl")

CURRENT_DENSITIES_A_PER_FIN: Tuple[float, ...] = (
    0.05e-6, 0.1e-6, 0.2e-6, 0.5e-6, 1e-6, 2e-6, 5e-6, 10e-6)
VBS_V: Tuple[float, ...] = (0.0, -0.1)   # NMOS-frame reverse body bias
VDS_START_V = 0.15
VDS_STEP_V = 0.005
PAIR_STEP_V = 0.03                         # Miller pairs differ by 23-50 mV
FD_STEP_V = 1e-3
MIN_GAIN = 5.0                             # label gm/gds: saturation filter
VGS_SEARCH_STEP_V = 0.002
SEARCH_VDS_FRACTION = 0.5


def _quantiles(values: np.ndarray) -> Dict[str, float]:
    """Median and p90 of finite values; NaN when none."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"median": float("nan"), "p90": float("nan"), "n": 0}
    return {"median": float(np.median(finite)),
            "p90": float(np.percentile(finite, 90)), "n": int(finite.size)}


def band_metrics(
    vds: np.ndarray,
    id_nn: np.ndarray,
    id_label: np.ndarray,
    gm_nn: np.ndarray,
    gm_label: np.ndarray,
    gds_nn: np.ndarray,
    gds_label: np.ndarray,
    *,
    pair_step: float = PAIR_STEP_V,
    step: float = VDS_STEP_V,
) -> Dict[str, object]:
    """Score one Id-Vds curve (single gate and body bias, ascending |Vds|).

    The pair offset pairs every point with the one ``pair_step`` further along
    the curve: ``|e(v + pair_step) - e(v)| / gm_label(v)``. Arrays must share
    the uniform ``step`` spacing so the pairing is an index shift.
    """
    arrays = (vds, id_nn, id_label, gm_nn, gm_label, gds_nn, gds_label)
    if len({a.shape for a in arrays}) != 1 or vds.ndim != 1:
        raise ValueError("band_metrics needs aligned 1-D arrays")
    shift = int(round(pair_step / step))
    if shift < 1 or not math.isclose(shift * step, pair_step, rel_tol=1e-6):
        raise ValueError("pair_step must be a positive multiple of step")
    err = id_nn - id_label
    pair = np.full(vds.shape, np.nan)
    if vds.size > shift:
        pair[:-shift] = np.abs(err[shift:] - err[:-shift]) / np.abs(gm_label[:-shift])
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_id = np.abs(err / id_label)
        rel_gm = np.abs((gm_nn - gm_label) / gm_label)
        rel_gds = (gds_nn - gds_label) / gds_label
    return {
        "rel_id": rel_id, "rel_gm": rel_gm, "rel_gds": rel_gds,
        "pair_offset_v": pair,
    }


def summarize(curves: Sequence[Dict[str, np.ndarray]]) -> Dict[str, object]:
    """Pool per-curve arrays into the reported device summary."""
    pool = {key: np.concatenate([c[key] for c in curves]) if curves else np.array([])
            for key in ("rel_id", "rel_gm", "rel_gds", "pair_offset_v")}
    return {
        "id_rel_err": _quantiles(pool["rel_id"]),
        "gm_rel_err": _quantiles(pool["rel_gm"]),
        "gds_rel_err_abs": _quantiles(np.abs(pool["rel_gds"])),
        "gds_rel_err_signed_median": _quantiles(pool["rel_gds"])["median"],
        "pair_offset_uv": {k: (v * 1e6 if k != "n" else v)
                           for k, v in _quantiles(pool["pair_offset_v"]).items()},
    }


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------
class _Label:
    """Dataset-generator PyCMG path at one geometry (source-relative frame)."""

    def __init__(self, tech: str, device: str, vt: str, L: float, nfin: float,
                 temperature_k: float) -> None:
        sys.path.append(str(ROOT / "external_compact_models" / "bsim_cmg"))
        from pycmg import nn_generate as gen
        from pycmg.nn_config import TECH_CONFIGS
        built = gen._create_model_and_instance(
            TECH_CONFIGS[tech.lower()], device, vt, L, nfin, temperature_k)
        if built is None:
            raise RuntimeError(f"label bin unavailable: {tech} {device} {vt}")
        self._gen = gen
        self._inst = built[1]

    def id(self, vgs: float, vds: float, vbs: float) -> float:
        r = self._gen.eval_single_point(self._inst, vds, vgs, 0.0, vbs, _silent=True)
        return float("nan") if r is None else float(r["i_d"])


class _Candidate:
    """Runtime NN device, evaluated exactly as the circuit solver stamps it."""

    def __init__(self, level: int, device: str, model_path: Path, tech: str, vt: str,
                 L: float, nfin: float, temperature_k: float) -> None:
        from neural_network.config import LOCAL_VARIANT_CODES, local_variant_code
        if level == 75:
            from pycircuitsim.models.mosfet_directnet import NMOS_DNF as N, PMOS_DNF as P
        else:
            from pycircuitsim.models.mosfet_bsimar import NMOS_TFF as N, PMOS_TFF as P
        scope = next((s for s in LOCAL_VARIANT_CODES
                      if model_path.name.startswith((f"{s}_dnf_", f"{s}_tff_"))), None)
        if scope is None:
            raise ValueError(f"{model_path.name} does not name its technology")
        cls = N if device == "nmos" else P
        self._dev = cls(name="Mdut", nodes=["d", "g", "s", "b"], model_path=str(model_path),
                        L=L, NFIN=nfin, temperature=temperature_k,
                        tech_code=local_variant_code(scope, tech.lower(), vt))

    def stamp(self, vgs: float, vds: float, vbs: float) -> Tuple[float, float, float]:
        """Return (Id, gm, gds) with Id the drain current leaving the node."""
        i, g4 = self._dev.get_terminal_stamp({"d": vds, "g": vgs, "s": 0.0, "b": vbs})
        return float(i[0]), float(g4[0, 1]), float(g4[0, 0])


def _gate_biases(label: _Label, sign: float, vdd: float, nfin: float,
                 vbs: float) -> List[Tuple[float, float]]:
    """(density, Vgs) pairs where label |Id|/NFIN crosses each target density."""
    vgs = np.arange(0.0, vdd + 1e-12, VGS_SEARCH_STEP_V) * sign
    ids = np.array([abs(label.id(v, sign * SEARCH_VDS_FRACTION * vdd, vbs)) for v in vgs])
    out = []
    for density in CURRENT_DENSITIES_A_PER_FIN:
        target = density * nfin
        above = np.flatnonzero(ids >= target)
        if above.size == 0 or above[0] == 0:
            continue
        k = int(above[0])
        lo, hi = math.log(max(ids[k - 1], 1e-30)), math.log(ids[k])
        frac = (math.log(target) - lo) / (hi - lo) if hi > lo else 0.0
        out.append((density, float(vgs[k - 1] + frac * (vgs[k] - vgs[k - 1]))))
    return out


def screen_device(level: int, model_path: Path, tech: str, device: str) -> Dict[str, object]:
    """Score one bundle polarity on the amplifier band at its bench geometry."""
    from tests.common.circuit_benchmarks import BENCH
    bt = BENCH[tech]
    sign = 1.0 if device == "nmos" else -1.0
    vt = bt.nmos_vt if device == "nmos" else bt.pmos_vt
    L = bt.l_nmos if device == "nmos" else bt.l_pmos
    nfin = float(bt.nfin if device == "nmos" else bt.effective_nfin_p)
    temperature_k = 273.15 + bt.temperature_c
    label = _Label(tech, device, vt, L, nfin, temperature_k)
    cand = _Candidate(level, device, model_path, tech, vt, L, nfin, temperature_k)
    vds_axis = np.arange(VDS_START_V, bt.vdd + 1e-12, VDS_STEP_V)
    curves = []
    rejected = 0
    for vbs_mag in VBS_V:
        vbs = sign * vbs_mag
        for density, vgs in _gate_biases(label, sign, bt.vdd, nfin, vbs):
            rows = []
            for vds_mag in vds_axis:
                vds = sign * vds_mag
                try:
                    i_n, gm_n, gds_n = cand.stamp(vgs, vds, vbs)
                except ValueError:  # outside certified support
                    rejected += 1
                    rows.append((vds_mag,) + (float("nan"),) * 6)
                    continue
                i_l = label.id(vgs, vds, vbs)
                gds_l = (label.id(vgs, vds + FD_STEP_V, vbs)
                         - label.id(vgs, vds - FD_STEP_V, vbs)) / (2 * FD_STEP_V)
                gm_l = (label.id(vgs + FD_STEP_V, vds, vbs)
                        - label.id(vgs - FD_STEP_V, vds, vbs)) / (2 * FD_STEP_V)
                rows.append((vds_mag, i_n, i_l, gm_n, gm_l, gds_n, gds_l))
            a = np.array(rows, dtype=float).T
            saturated = np.abs(a[4]) >= MIN_GAIN * np.abs(a[6])
            m = band_metrics(*a)
            curves.append({k: v[saturated] for k, v in m.items()})
    return {"tech": tech, "device": device, "vt": vt, "L": L, "nfin": nfin,
            "model": str(model_path), "support_rejected_points": rejected,
            **summarize(curves)}


def _parse_csv(parser: argparse.ArgumentParser, raw: str, choices: Sequence[str],
               flag: str, normalize=str) -> List[str]:
    items = [normalize(x.strip()) for x in raw.split(",") if x.strip()]
    if not items or len(set(items)) != len(items) or any(x not in choices for x in items):
        parser.error(f"{flag} must be a non-empty, duplicate-free subset of {list(choices)}")
    return items


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", type=int, choices=sorted(FAMILY_TAG), required=True)
    parser.add_argument("--size", choices=SIZES, required=True)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path(os.environ.get("BSIMAR_CHECKPOINT_DIR",
                                                    ROOT / "released_checkpoints" / "v772_r2")))
    parser.add_argument("--tech", default=",".join(TECHS))
    parser.add_argument("--device", default=",".join(DEVICES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    techs = _parse_csv(parser, args.tech, TECHS, "--tech", str.upper)
    devices = _parse_csv(parser, args.device, DEVICES, "--device", str.lower)
    out = args.output.resolve()
    if (ROOT / "results").resolve() not in out.parents:
        parser.error("--output must be under results/")
    paths = {}
    for tech in techs:
        for device in devices:
            path = args.checkpoint_dir / f"{tech.lower()}_{FAMILY_TAG[args.level]}_{args.size}_{device}_best.pt"
            if not path.exists():
                parser.error(f"missing checkpoint {path}")
            paths[(tech, device)] = path

    print(f"Amplifier-band screen — LEVEL={args.level} {args.size} "
          f"({args.checkpoint_dir})", flush=True)
    rows = []
    for (tech, device), path in paths.items():
        r = screen_device(args.level, path, tech, device)
        rows.append(r)
        print(f"  {tech:6s} {device}: gds |err| med {100 * r['gds_rel_err_abs']['median']:.1f}% "
              f"p90 {100 * r['gds_rel_err_abs']['p90']:.1f}% | pair offset med "
              f"{r['pair_offset_uv']['median']:.1f} µV p90 {r['pair_offset_uv']['p90']:.1f} µV | "
              f"Id med {100 * r['id_rel_err']['median']:.2f}% gm med "
              f"{100 * r['gm_rel_err']['median']:.2f}% | n {r['pair_offset_uv']['n']}"
              f"{' | support-rejected ' + str(r['support_rejected_points']) if r['support_rejected_points'] else ''}",
              flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"level": args.level, "size": args.size,
                               "checkpoint_dir": str(args.checkpoint_dir),
                               "band": {"densities_a_per_fin": CURRENT_DENSITIES_A_PER_FIN,
                                        "vbs_v": VBS_V, "vds_start_v": VDS_START_V,
                                        "vds_step_v": VDS_STEP_V, "pair_step_v": PAIR_STEP_V,
                                        "min_gain": MIN_GAIN},
                               "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
