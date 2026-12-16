#!/usr/bin/env python3
"""Stage 4: evaluate trained NN models on the stage-1 test circuits.

Every gate renders the NN deck and the NGSPICE LEVEL=72 reference deck from
the same template, simulates both, and scores the difference. By default it
runs every catalog circuit from stage 1, the single-device suites, and the
source-frame canary for each selected model and size. Reports go to
``<run-dir>/evaluation/<pool>/REPORT.md`` and ``data.json``. This is a thin
front end to ``python main.py evaluate``; run
``python main.py evaluate --help`` for every option.

Examples:
  python evaluate_models.py --list
  python evaluate_models.py --tech tsmc5 --model direct --dry-run
  python evaluate_models.py --tech tsmc5 --model direct transformer --case ring_osc opamp
  python evaluate_models.py --tech tsmc5 --data-dir results/other_run/data \\
      --checkpoint-dir results/other_run/checkpoints --run-dir results/other_eval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import main as workflow


def main(argv: list[str] | None = None) -> int:
    inventory = workflow.evaluation_cases()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--model", nargs="+", choices=tuple(workflow.MODELS),
                        default=["direct"], help="model families (default: direct)")
    parser.add_argument("--size", nargs="+", choices=workflow.SIZES, default=["small"],
                        help="size presets (default: small)")
    parser.add_argument("--tech", nargs="+", type=str.lower, choices=workflow.TECHS,
                        help="technologies (required unless --list; every NN model is per-technology)")
    parser.add_argument("--case", nargs="+", choices=tuple(inventory), metavar="NAME",
                        help="circuits or device suites to run (default: all; see --list)")
    parser.add_argument("--parallel", type=workflow.positive, default=4,
                        help="concurrent single-thread CPU gate jobs (default: 4)")
    parser.add_argument("--run-dir", type=Path, default=Path("results/tutorial"),
                        help="run root under results/ (default: results/tutorial)")
    parser.add_argument("--data-dir", type=Path,
                        help="dataset directory (default: <run-dir>/data)")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="checkpoint directory (default: <run-dir>/checkpoints)")
    parser.add_argument("--list", action="store_true",
                        help="list case names, groups and pools, then exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running or writing anything")
    args = parser.parse_args(argv)
    if not args.tech and not args.list:
        parser.error("--tech is required: every NN model is trained for one technology")
    for name in ("model", "size", "tech", "case"):
        values = getattr(args, name) or []
        if len(values) != len(set(values)):
            parser.error(f"--{name} must not contain duplicates")
    command = ["evaluate", "--run-dir", str(args.run_dir), "--model", *args.model,
               "--size", *args.size, *(["--tech", *args.tech] if args.tech else []),
               "--parallel", str(args.parallel)]
    for option, path in (("--data-dir", args.data_dir),
                         ("--checkpoint-dir", args.checkpoint_dir)):
        if path:
            command += [option, str(path)]
    if args.case:
        for group, option in (("single_devices", "--device-suite"),
                              ("simple_circuits", "--circuit")):
            names = [name for name in args.case if inventory[name]["group"] == group]
            if names:
                command += [option, *names]
    else:
        command += ["--pools", "clean", "simple_v2", "canary"]
    if args.list:
        command.append("--list-cases")
    return workflow.main(command + (["--dry-run"] if args.dry_run else []))


if __name__ == "__main__":
    raise SystemExit(main())
