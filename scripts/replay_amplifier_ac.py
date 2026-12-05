#!/usr/bin/env python3
"""Forced-operating-point replay of amplifier AC cells (diagnostic, not a gate).

Every cell is evaluated at the NGSPICE operating point V* of its reference
deck, so the NN's own operating-point search cannot hide or add error:

* **forced-OP AC** — the NN and PyCircuitSim LEVEL=72 circuits are both
  linearized at V*; their response ratio isolates small-signal (gm/gds) error.
* **predicted shift** — one Newton step of the NN circuit from V*,
  ``dV = -J(V*)^-1 F(V*)``, is the first-order move of its own operating point
  caused by device-current error at an exact bias. A predicted |dV(out)| above
  the supply marks first order invalid. For the open-loop cells the shift over
  the forced-OP gain is an input-referred offset.

Cells: the Miller open loop at the refined NGSPICE peak-gain bias (as the gate
linearizes it), ``opamp_rejection``, ``ldo_regulator`` (AC rows) and
``diffpair_active_load`` (AC rows). The LEVEL=72 control columns are sanity
checks: its forced-OP AC must match NGSPICE and its predicted shift must be ~0.
Exit codes: 0 completed (cells may still be ``ERROR``), 2 invalid invocation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import replace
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
FAMILY = {75: "dnf", 76: "tff"}
MILLER = ("opamp", "open_loop")
CATALOG_CELLS: Tuple[Tuple[str, str], ...] = (
    ("opamp_rejection", "differential_ac"), ("opamp_rejection", "common_mode_ac"),
    ("opamp_rejection", "supply_ac"), ("ldo_regulator", "supply_ac"),
    ("ldo_regulator", "output_impedance_ac"), ("diffpair_active_load", "nmos_ac"),
    ("diffpair_active_load", "pmos_ac"),
)
CELLS: Tuple[Tuple[str, str], ...] = (MILLER,) + CATALOG_CELLS
#: Cells whose stimulus is a differential input, so dV(out)/gain is an offset.
OPEN_LOOP = {MILLER, ("opamp_rejection", "differential_ac"),
             ("diffpair_active_load", "nmos_ac"), ("diffpair_active_load", "pmos_ac")}


def newton_shift(circuit: object, voltages: Dict[str, float]) -> Dict[str, float]:
    """One unlimited Newton step of ``circuit`` from ``voltages``, minus ``voltages``.

    Uses the DC solver's own stamps (linear elements, MOSFET companions at
    ``voltages`` with NR limiting off, ideal voltage sources). For a linear
    circuit the step lands on the exact solution.
    """
    from pycircuitsim.solver import DCSolver, _create_mna_matrix, _is_mosfet, _solve_mna

    solver = DCSolver(circuit)
    nodes = circuit.get_nodes()
    node_map = circuit.get_node_map()
    count = len(nodes)
    size = count + circuit.count_voltage_sources()
    matrix, rhs = _create_mna_matrix(size), np.zeros(size)
    for component in circuit.components:
        if not _is_mosfet(component):
            component.stamp_conductance(matrix, node_map)
            component.stamp_rhs(rhs, node_map)
    for component in circuit.components:
        if _is_mosfet(component):
            solver._stamp_mosfet(component, matrix, rhs, node_map, voltages, limit=False)
    solver._stamp_voltage_sources(matrix, rhs, node_map, count, voltages=voltages)
    solution = _solve_mna(matrix, rhs)
    return {node: float(solution[node_map[node]] - voltages[node]) for node in nodes}


def first_order_valid(shift: float, supply: float) -> bool:
    """A predicted output move beyond the supply cannot be a first-order effect."""
    return bool(np.isfinite(shift) and abs(shift) <= supply)


def forced_ac(circuit: object, voltages: Dict[str, float], frequencies: np.ndarray,
              signal: str) -> np.ndarray:
    """Small-signal response of ``signal`` linearized at the given operating point."""
    from pycircuitsim.solver import ACSolver
    from tests.common.simple_circuit_harness import _lookup_signal

    return _lookup_signal(ACSolver(circuit, dc_solution=dict(voltages)).solve(frequencies), signal)


def _parse(deck: str, path: Path, modelcard: Optional[Path]) -> object:
    from pycircuitsim.parser import Parser

    path.write_text(deck)
    parser = Parser(modelcard_path=str(modelcard)) if modelcard else Parser()
    parser.parse_file(str(path))
    return parser


def _ngspice_op(body: str, nodes: Sequence[str], work: Path, tag: str) -> Dict[str, float]:
    """All node voltages of the reference deck at its DC operating point."""
    from tests.common.circuit_benchmarks import run_ngspice_wrdata

    raw = run_ngspice_wrdata(body, " ".join(f"v({n})" for n in nodes), work, tag, "op")
    if raw.shape[0] != 1 or raw.shape[1] != 2 * len(nodes):
        raise RuntimeError(f"NGSPICE op returned shape {raw.shape} for {len(nodes)} nodes")
    op = {node: float(raw[0, 2 * i + 1]) for i, node in enumerate(nodes)}
    op["0"] = 0.0
    return op


def _db(value: complex) -> float:
    return 20.0 * math.log10(abs(value)) if abs(value) > 0 else float("-inf")


def replay(nn_deck: str, control_deck: str, reference_body: str, baked: Path,
           signal: str, supply: float, open_loop: bool, work: Path, tag: str) -> Dict[str, object]:
    """Compare the NN and LEVEL=72 circuits at the reference operating point."""
    from pycircuitsim.simulation import build_ac_frequencies
    from pycircuitsim.solver import _is_mosfet

    nn = _parse(nn_deck, work / f"{tag}_nn.sp", None)
    control = _parse(control_deck, work / f"{tag}_control.sp", baked)
    nn_devices = {c.name.lower(): list(c.nodes) for c in nn.circuit.components if _is_mosfet(c)}
    control_devices = {c.name.lower(): list(c.nodes) for c in control.circuit.components if _is_mosfet(c)}
    if nn_devices != control_devices or nn.circuit.get_nodes() != control.circuit.get_nodes():
        raise RuntimeError("NN and LEVEL=72 decks differ in devices, terminals or nodes")
    op = _ngspice_op(reference_body, nn.circuit.get_nodes(), work, f"{tag}_op")
    frequencies = np.asarray(build_ac_frequencies(nn.analysis_params), dtype=float)
    h_nn = forced_ac(nn.circuit, op, frequencies, signal)
    h_control = forced_ac(control.circuit, op, frequencies, signal)
    output = signal[2:-1]
    shift = newton_shift(nn.circuit, op)[output]
    control_shift = newton_shift(control.circuit, op)[output]
    errors_db = [_db(a) - _db(b) for a, b in zip(h_nn, h_control)]
    result: Dict[str, object] = {
        "status": "OK", "signal": signal, "frequency_hz": float(frequencies[0]),
        "reference_v_out": op[output],
        "control_forced_db": _db(h_control[0]), "nn_forced_db": _db(h_nn[0]),
        "forced_lowfreq_error_db": errors_db[0],
        "forced_max_abs_error_db": float(np.max(np.abs(errors_db))),
        "predicted_dvout_mv": 1e3 * shift, "control_dvout_mv": 1e3 * control_shift,
        "first_order_valid": first_order_valid(shift, supply),
    }
    if open_loop:
        result["predicted_input_offset_uv"] = float(1e6 * shift / abs(h_nn[0]))
    return result


def replay_cell(tech: str, cell: Tuple[str, str], level: int, work: Path) -> Dict[str, object]:
    """Render one cell's NN, LEVEL=72 and NGSPICE decks and replay it."""
    from tests.common.circuit_benchmarks import BENCH
    from tests.common.simple_circuit_catalog import get_case
    from tests.common.simple_circuit_harness import (
        CORNERS, _body_only, _resolved_analysis, get_case_baked_modelcard,
        render_case_control_deck, render_case_decks,
    )

    bt = BENCH[tech]
    tag = f"{tech}_{cell[0]}_{cell[1]}"
    if cell == MILLER:
        nn_deck, control_deck, body, baked = _miller_decks(bt, work)
    else:
        case = get_case(cell[0])
        corner = CORNERS["nominal"]
        analysis = next(a for a in case.analyses if a.name == cell[1])
        resolved = _resolved_analysis(case, analysis, bt, corner)
        baked = get_case_baked_modelcard(case, bt, work)
        nn_deck, reference = render_case_decks(case, resolved, bt, corner, baked_lib=baked,
                                               model_level=level)
        control_deck = render_case_control_deck(case, resolved, bt, corner, baked_lib=baked)
        body = _body_only(reference)
    return replay(nn_deck, control_deck, body, baked, "v(vout)" if cell == MILLER else
                  _signal(cell), bt.vdd, cell in OPEN_LOOP, work, tag)


def _signal(cell: Tuple[str, str]) -> str:
    from tests.common.simple_circuit_catalog import get_case

    analysis = next(a for a in get_case(cell[0]).analyses if a.name == cell[1])
    return analysis.signals[0]


def _miller_decks(bt: object, work: Path) -> Tuple[str, str, str, Path]:
    """Decks at the refined NGSPICE peak-gain bias, exactly as the Miller gate builds them."""
    sys.path.insert(0, str(ROOT / "tests" / "simple_circuits"))
    import verify_circuit_opamp_ac as gate
    from tests.common.circuit_ac import ac_freq_grid
    from tests.common.circuit_benchmarks import (
        OpAmpParams, _cap, _f, directnet_opamp, get_baked_modelcard, ngspice_opamp,
        opamp_bias, run_ngspice_wrdata,
    )
    from tests.common.simple_circuit_catalog import get_case
    from tests.common.simple_circuit_harness import CORNERS, render_case_control_deck

    p = OpAmpParams()
    vcm, vbn, vbp = opamp_bias(bt, p)
    token = f"{vcm:g}"
    baked = get_baked_modelcard(bt, bt.nfin, work, nfin_p=bt.effective_nfin_p)
    _, ac_card = ac_freq_grid("opamp")
    ng = ngspice_opamp(bt, p, baked)
    coarse = run_ngspice_wrdata(ng["body"], ng["signals"], work, f"{bt.name}_miller_dc", ng["analysis"])

    def refine(lo: float, hi: float, step: float) -> Tuple[np.ndarray, np.ndarray]:
        data = run_ngspice_wrdata(ng["body"], ng["signals"], work, f"{bt.name}_miller_refine",
                                  f"dc Vinp {lo:g} {hi:g} {step:g}")
        return data[:, 0], data[:, 1]

    trip, _ = gate._refined_peak_gain_bias(coarse[:, 0], coarse[:, 1], refine)
    body = ng["body"].replace(f"Vinp inp 0 {token}", f"Vinp inp 0 {trip:g}")
    nn_deck = gate._to_ac_deck(directnet_opamp(bt, p), token, trip, ac_card)
    case = get_case("opamp")
    lo, hi = round(vcm - p.span, 3), round(vcm + p.span, 3)
    control_dc = render_case_control_deck(
        case, replace(case.analyses[0], card=f"dc Vinp {_f(lo)} {_f(hi)} {_f(p.step)}"),
        bt, CORNERS["nominal"], baked_lib=baked,
        substitutions={"VCM": _f(vcm), "VBN": _f(vbn), "VBP": _f(vbp), "CC": _cap(p.cc),
                       "CL": _cap(p.cl), "OPAMP_LO": _f(lo), "OPAMP_HI": _f(hi)})
    return nn_deck, gate._to_ac_deck(control_dc, token, trip, ac_card), body, baked


def _pin_checkpoints(level: int, size: str, checkpoint_dir: Path, tech: str) -> None:
    """Point the parser at one bundle pair before any deck is parsed."""
    tag = FAMILY[level]
    os.environ["BSIMAR_CHECKPOINT_DIR"] = str(checkpoint_dir)
    os.environ["PYCIRCUITSIM_NN_FORCE_LEVEL"] = str(level)
    for device in ("nmos", "pmos"):
        stem = f"{tech.lower()}_{tag}_{size}_{device}"
        if not (checkpoint_dir / f"{stem}_best.pt").exists():
            raise FileNotFoundError(f"missing checkpoint {checkpoint_dir / stem}_best.pt")
        os.environ[f"PYCIRCUITSIM_NN_CHECKPOINT_{tag.upper()}_{device.upper()}"] = stem


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", type=int, choices=sorted(FAMILY), required=True)
    parser.add_argument("--size", choices=("small", "medium", "large", "xl"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tech", choices=TECHS, required=True)
    parser.add_argument("--cells", default=",".join(f"{a}/{b}" for a, b in CELLS),
                        help="comma-separated case/analysis names")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    known = {f"{a}/{b}": (a, b) for a, b in CELLS}
    names = [name.strip() for name in args.cells.split(",") if name.strip()]
    if not names or any(name not in known for name in names) or len(set(names)) != len(names):
        parser.error(f"--cells must be a duplicate-free subset of {sorted(known)}")
    output = args.output.resolve()
    if (ROOT / "results").resolve() not in output.parents:
        parser.error("--output must be under results/")
    _pin_checkpoints(args.level, args.size, args.checkpoint_dir.resolve(), args.tech)
    work = output.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    for name in names:
        try:
            row = replay_cell(args.tech, known[name], args.level, work)
        except Exception as exc:  # a cell failure is an ERROR row, never a number
            row = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        rows.append({"cell": name, **row})
        shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        print(f"{args.tech} {name}: {shown}", flush=True)
    output.write_text(json.dumps({"level": args.level, "size": args.size, "tech": args.tech,
                                  "checkpoint_dir": str(args.checkpoint_dir.resolve()),
                                  "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
