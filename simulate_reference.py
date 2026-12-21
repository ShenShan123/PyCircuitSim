#!/usr/bin/env python3
"""Stage 1: simulate the test circuits with the ground-truth model.

Each catalog circuit is rendered from its ``circuit_templates/`` file and run
in NGSPICE on the BSIM-CMG OSDI model (LEVEL=72), the same reference deck the
NN evaluation in stage 4 compares against. Every analysis writes its deck,
trace CSV and plot under ``<run-dir>/reference/<tier>/<TECH>/<circuit>/<analysis>/``.

Examples:
  python simulate_reference.py --list
  python simulate_reference.py
  python simulate_reference.py --case ring_osc opamp --tech tsmc5 tsmc12
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "external_compact_models"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np  # noqa: E402

from tests.common.circuit_benchmarks import BENCH  # noqa: E402
from tests.common.simple_circuit_catalog import cases  # noqa: E402
from tests.common.simple_circuit_harness import (  # noqa: E402
    CORNERS, Trace, applicable_analyses, run_reference_analysis,
)

TECHS = ("tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    circuits = [case.case_id for case in cases()]
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--case", nargs="+", choices=circuits, metavar="NAME",
                        help="circuits to simulate (default: all; see --list)")
    parser.add_argument("--tech", nargs="+", type=str.lower, choices=TECHS,
                        help="technologies (required unless --list)")
    parser.add_argument("--run-dir", type=Path, default=Path("results/tutorial"),
                        help="output root under results/ (default: results/tutorial)")
    parser.add_argument("--list", action="store_true",
                        help="list the circuits and their analyses, then exit")
    args = parser.parse_args(argv)
    if not args.tech and not args.list:
        parser.error("--tech is required")
    for name in ("case", "tech"):
        values = getattr(args, name) or []
        if len(values) != len(set(values)):
            parser.error(f"--{name} must not contain duplicates")
    args.run_dir = (ROOT / args.run_dir).resolve()
    if not args.run_dir.is_relative_to(ROOT / "results"):
        parser.error("--run-dir must be under the repository results/ directory")
    return args


def write_trace(trace: Trace, directory: Path) -> None:
    """Write the accepted trace as CSV; AC signals keep real and imaginary parts."""
    columns: dict[str, np.ndarray] = {trace.axis_name: np.asarray(trace.axis)}
    for name, values in trace.signals.items():
        values = np.asarray(values)
        if np.iscomplexobj(values):
            columns[f"re({name})"] = values.real
            columns[f"im({name})"] = values.imag
        else:
            columns[name] = values
    with (directory / "trace.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*(column.tolist() for column in columns.values())))


def plot_trace(trace: Trace, kind: str, title: str, path: Path) -> None:
    """Plot magnitude in dB for AC and the raw signals otherwise."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4))
    for name, values in trace.signals.items():
        values = np.asarray(values)
        if kind == "ac":
            axis.semilogx(trace.axis, 20 * np.log10(np.abs(values) + 1e-30), label=name)
        else:
            axis.plot(trace.axis, values.real, label=name)
    unit = {"time": "time (s)", "frequency": "frequency (Hz)"}.get(trace.axis_name, "sweep")
    axis.set_xlabel(unit)
    axis.set_ylabel("magnitude (dB)" if kind == "ac" else "value (V or A)")
    axis.set_title(title)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected = [case for case in cases()
                if not args.case or case.case_id in args.case]
    if args.list:
        for case in selected:
            names = ",".join(analysis.name for analysis in case.analyses)
            print(f"{case.case_id:26s} {case.tier:14s} {case.role:13s} {names}")
        return 0
    corner = CORNERS["nominal"]
    root = args.run_dir / "reference"
    summary: list[dict[str, Any]] = []
    for tech in args.tech:
        bench = BENCH[tech.upper()]
        for case in selected:
            for analysis in applicable_analyses(case, bench, corner):
                directory = root / case.tier / bench.name / case.case_id / analysis.name
                directory.mkdir(parents=True, exist_ok=True)
                label = f"{bench.name} {case.case_id}/{analysis.name}"
                row: dict[str, Any] = {"tier": case.tier, "tech": bench.name,
                                       "circuit": case.case_id,
                                       "analysis": analysis.name, "kind": analysis.kind}
                try:
                    resolved, deck, trace = run_reference_analysis(
                        case, analysis, bench, corner, directory / "ngspice")
                    (directory / "reference.sp").write_text(
                        deck.rstrip() + f"\n* analysis: .{resolved.card}\n")
                    write_trace(trace, directory)
                    if trace.axis.size > 1:
                        plot_trace(trace, analysis.kind, label, directory / "trace.png")
                    row.update(status="ok", card=resolved.card, points=int(trace.axis.size))
                    print(f"OK    {label:50s} {trace.axis.size:6d} points", flush=True)
                except Exception as exc:  # report every failed analysis, keep going
                    row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                    print(f"ERROR {label:50s} {row['error']}", flush=True)
                summary.append(row)
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    errors = sum(row["status"] == "error" for row in summary)
    print(f"\n{len(summary) - errors}/{len(summary)} reference analyses completed; "
          f"summary: {root / 'summary.json'}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
