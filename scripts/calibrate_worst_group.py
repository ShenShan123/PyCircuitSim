#!/usr/bin/env python3
"""Audit native NGSPICE/OSDI value readbacks before registering W loss floors.

This diagnostic reports observed disagreement, output representation spacing,
and solver-tolerance sensitivity. None alone establishes a reference-resolution
floor across the training domain. The report therefore cannot authorize W
training and never turns identical repeats into a zero uncertainty estimate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.config import TECH_CONFIGS
from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER
from pycmg import Instance, Model
from pycmg.parser import _find_length_variant
from pycmg.tech import _resolve_path

# PyCMG configuration adds its own tests path; select the root harness.
sys.path.insert(0, str(ROOT))
from tests.common.base import (
    DEVICE_DECKS, NGSPICE_BIN, OSDI_PATH, bake_inst_params, render_template,
)
from tests.common.circuit_benchmarks import run_ngspice_wrdata


DEFAULT_VARIANTS = {"tsmc5": "lvt", "tsmc6": "ulvt", "tsmc7": "ulvt",
                    "tsmc12": "svt", "tsmc16": "svt"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def native_reference(
    modelcard: Path, model_name: str, voltage: np.ndarray,
    temperature: float, output: Path, *, tight: bool,
) -> np.ndarray:
    """Read source currents and native OSDI charge opvars at 17 digits."""
    biases = {name: f"V{terminal} {terminal} 0 {value:.17g}"
              for name, terminal, value in zip(
                  ("DRAIN_BIAS", "GATE_BIAS", "SOURCE_BIAS", "BULK_BIAS"),
                  ("d", "g", "s", "b"), voltage)}
    values = {
        "MODEL_SETUP": f'.include "{modelcard}"',
        "TEMP": f"{temperature - 273.15:.17g}",
        **biases, "DEVICE_NAME": "Ncal", "DRAIN_NODE": "d",
        "GATE_NODE": "g", "SOURCE_NODE": "s", "BULK_NODE": "b",
        "DEVICE": model_name, "EXTRA_DEVICES": "", "LOAD": "",
        "ANALYSIS": ".options reltol=1e-10 abstol=1e-18 vntol=1e-12" if tight else "",
    }
    body = render_template(DEVICE_DECKS / "mosfet.spice.tmpl", values, body_only=True)
    rows = run_ngspice_wrdata(
        body, "i(Vd) i(Vg) i(Vb) @ncal[qd] @ncal[qg] @ncal[qb]",
        output, "tight" if tight else "default", "set numdgt=17\nop",
    )
    if rows.shape != (1, 12):
        raise ValueError(f"native six-surface readback has unexpected shape {rows.shape}")
    result = rows[0, 1::2].copy()
    result[:3] *= -1  # Voltage-source branch currents have the opposite sign.
    return result


def pycmg_values(model: Model, parameters: dict[str, float], voltage: np.ndarray,
                 temperature: float) -> np.ndarray:
    """Read the exact generator surfaces, rejecting absent charge opvars."""
    instance = Instance(model=model, params=parameters, temperature=temperature)
    result = instance.eval_dc(dict(zip(("d", "g", "s", "e"), voltage)))
    for name, alternate in (("qd", "qdrain"), ("qg", "qgate"), ("qb", "qbulk")):
        value = instance._read_opvar(name, alternate)
        if name == "qb" and value is None:
            value = instance._read_opvar("qe", "qe")
        if value is None or not np.isfinite(value):
            raise ValueError(f"missing or nonfinite charge opvar {name}")
    values = np.asarray([-result["id"], -result["ig"], -result["ie"],
                         result["qd"], result["qg"], result["qb"]], dtype=np.float64)
    if not np.isfinite(values).all() or np.any(np.abs(values[:3]) > 1):
        raise ValueError("invalid PyCMG current/charge readback")
    return values


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe observed differences without calling them calibrated floors."""
    good = [row for row in rows if row["status"] == "ok"]
    summary: dict[str, Any] = {}
    for index, column in enumerate(FULL_TERMINAL_OUTPUT_COLUMN_ORDER):
        if not good:
            summary[column] = None
            continue
        discrepancy = np.array([abs(row["pycmg"][index] - row["ngspice_default"][index]) for row in good])
        sensitivity = np.array([abs(row["ngspice_default"][index] - row["ngspice_tight"][index]) for row in good])
        spacing = np.array([abs(np.spacing(row["ngspice_default"][index])) for row in good])
        summary[column] = {
            "unit": "A" if index < 3 else "C",
            "max_cross_engine_absolute_difference": float(discrepancy.max()),
            "p95_cross_engine_absolute_difference": float(np.quantile(discrepancy, .95)),
            "max_ngspice_tolerance_sensitivity": float(sensitivity.max()),
            "identical_tolerance_repeat_count": int(np.count_nonzero(sensitivity == 0)),
            "max_output_float64_spacing": float(spacing.max()),
            "measured_resolution_floor": None,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tech", nargs="+", choices=list(DEFAULT_VARIANTS), default=["tsmc5", "tsmc12"])
    parser.add_argument("--device", nargs="+", choices=["nmos", "pmos"], default=["nmos", "pmos"])
    parser.add_argument("--temperatures", nargs="+", type=float, default=[248.15, 300.15, 398.15])
    parser.add_argument("--nfin", nargs="+", type=int, default=[2, 10])
    parser.add_argument("--variant", help="override the declared pilot VT for every selected technology")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (not np.isfinite(args.temperatures).all() or min(args.temperatures) <= 0
            or min(args.nfin) < 2):
        parser.error("finite positive Kelvin temperatures and NFIN >= 2 are required")
    for name in ("tech", "device", "temperatures", "nfin"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            parser.error(f"duplicate {name} selections")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        parser.error("calibration artifacts must be written under results/")
    for tech in args.tech:
        variant = args.variant or DEFAULT_VARIANTS[tech]
        if variant not in TECH_CONFIGS[tech].variant_names:
            parser.error(f"unknown variant {variant!r} for {tech}")
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, Any]] = []
    modelcards: dict[str, str] = {}
    source_pdks: dict[str, str] = {}
    for tech in args.tech:
        config = TECH_CONFIGS[tech]
        variant = args.variant or DEFAULT_VARIANTS[tech]
        source = _resolve_path(config.pycmg_tech.pdk_path)
        source_pdks[str(source)] = sha256(source)
        for device in args.device:
            length = 16e-9 if device == "nmos" else 20e-9
            polarity = 1 if device == "nmos" else -1
            pdk_device = config.pycmg_tech.get_device(f"{device}_{variant}").pdk_device
            for nfin in args.nfin:
                card = Path(config.resolve_modelcard(device, variant, length, nfin))
                model_name = config.get_model_name(device, variant)
                modelcards[str(card)] = sha256(card)
                bin_id = _find_length_variant(str(source), pdk_device, length, nfin)
                params = {"L": length, "NFIN": float(nfin), "TFIN": config.tfin,
                          "DEVTYPE": 1. if device == "nmos" else 0.}
                model = Model(str(OSDI_PATH), str(card), model_name)
                work = output / f"{tech}_{device}_{variant}_nf{nfin}"
                work.mkdir(parents=True, exist_ok=True)
                baked = work / "reference.lib"
                bake_inst_params(card, baked, model_name, params)
                modelcards[str(baked)] = sha256(baked)
                biases = {
                    "zero": (0., config.vdd * .8),
                    "origin_negative": (-1e-5, config.vdd * .8),
                    "origin_positive": (1e-5, config.vdd * .8),
                    "reverse": (-config.vdd * .2, config.vdd * .8),
                    "off": (config.vdd, 0.),
                    "on": (config.vdd * .5, config.vdd * .8),
                }
                for temperature in args.temperatures:
                    for regime, (vd, vg) in biases.items():
                        voltage = polarity * np.array([vd, vg, 0., 0.])
                        row: dict[str, Any] = {
                            "tech": tech, "device": device, "variant": variant,
                            "temperature_k": temperature, "nfin": nfin, "length_m": length,
                            "pdk_bin": f"{pdk_device}.{bin_id}", "regime": regime,
                            "voltage_dgsb": voltage.tolist(),
                        }
                        try:
                            native_dir = work / f"{temperature:g}_{regime}"
                            row["pycmg"] = pycmg_values(model, params, voltage, temperature).tolist()
                            row["ngspice_default"] = native_reference(baked, model_name, voltage, temperature, native_dir, tight=False).tolist()
                            row["ngspice_tight"] = native_reference(baked, model_name, voltage, temperature, native_dir, tight=True).tolist()
                            row["status"] = "ok"
                        except (OSError, RuntimeError, ValueError) as exc:
                            row.update(status="error", error=str(exc))
                        rows.append(row)
    report = {
        "schema": "worst-group-reference-audit-v1",
        "role": "diagnostic-only",
        "eligible_for_w_training": False,
        "floors": None,
        "unresolved": [
            "Sampled engine disagreement and tolerance sensitivity are not a universal reference-resolution bound.",
            "Identical repeats do not establish zero uncertainty.",
            "Unsampled VT, length, bin, body-bias and intermediate-temperature groups need calibration.",
            "Charge opvar agreement does not independently validate charge derivatives against terminal AC.",
        ],
        "output_columns": list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True).strip()),
        "osdi_sha256": sha256(OSDI_PATH), "ngspice_binary": NGSPICE_BIN,
        "ngspice_binary_sha256": sha256(Path(NGSPICE_BIN)),
        "modelcard_sha256": modelcards, "source_pdk_sha256": source_pdks,
        "rows": rows, "summary": summarize(rows),
        "requested": len(rows), "errors": sum(row["status"] != "ok" for row in rows),
    }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"{path}: {len(rows)} rows, {report['errors']} errors; diagnostic only, W floors uncalibrated")
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
