#!/usr/bin/env python3
"""Stage 2: generate the NN training datasets from the ground-truth model.

Sweeps BSIM-CMG (LEVEL=72, through PyCMG/OSDI) for NMOS and PMOS of each
technology and writes the canonical six-surface ``*_dnf_{nmos,pmos}.npz``
datasets, completion markers and label sidecars to ``<run-dir>/data``. Both NN
families train on the same files. This is a thin front end to
``python main.py data``; run ``python main.py data --help`` for every
generator option.

Examples:
  python generate_data.py --tech tsmc5 --dry-run
  python generate_data.py --tech tsmc5 --workers 8
  python generate_data.py --tech tsmc5 tsmc12 --workers 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import main as workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--tech", nargs="+", type=str.lower, choices=workflow.TECHS,
                        required=True, help="technologies; every NN model is per-technology")
    parser.add_argument("--workers", type=workflow.positive, default=4,
                        help="generator processes per dataset (default: 4)")
    parser.add_argument("--run-dir", type=Path, default=Path("results/tutorial"),
                        help="output root under results/ (default: results/tutorial)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running or writing anything")
    args = parser.parse_args(argv)
    if len(args.tech) != len(set(args.tech)):
        parser.error("--tech must not contain duplicates")
    command = ["data", "--run-dir", str(args.run_dir), "--tech", *args.tech,
               "--workers", str(args.workers)]
    return workflow.main(command + (["--dry-run"] if args.dry_run else []))


if __name__ == "__main__":
    raise SystemExit(main())
