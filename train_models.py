#!/usr/bin/env python3
"""Stage 3: train NN compact models on the stage-2 datasets.

Trains one NMOS and one PMOS bundle per technology, model and size into
``<run-dir>/checkpoints``:

  direct       DirectNet (LEVEL=75), an MLP; the default
  transformer  BSIM-AR (LEVEL=76), an autoregressive Transformer

Training uses the clean recipe (seed 42, EMA). This is a thin front end to
``python main.py train``; run ``python main.py train --help`` for recipes,
losses and every trainer option.

Examples:
  python train_models.py --tech tsmc5 --dry-run
  python train_models.py --tech tsmc5 --model direct --gpus 0
  python train_models.py --tech tsmc5 --model direct transformer --size small medium --gpus 0 2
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
    parser.add_argument("--model", nargs="+", choices=tuple(workflow.MODELS),
                        default=["direct"], help="model families (default: direct)")
    parser.add_argument("--size", nargs="+", choices=workflow.SIZES, default=["small"],
                        help="size presets (default: small)")
    parser.add_argument("--tech", nargs="+", type=str.lower, choices=workflow.TECHS,
                        required=True, help="technologies; every NN model is per-technology")
    parser.add_argument("--gpus", nargs="+", metavar="ID",
                        help="physical GPU IDs, one job per GPU (default: CPU)")
    parser.add_argument("--epochs", type=workflow.positive,
                        help="override the size preset's epoch budget, e.g. for a quick trial")
    parser.add_argument("--run-dir", type=Path, default=Path("results/tutorial"),
                        help="run root under results/ (default: results/tutorial)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running or writing anything")
    args = parser.parse_args(argv)
    for name in ("model", "size", "tech", "gpus"):
        values = getattr(args, name) or []
        if len(values) != len(set(values)):
            parser.error(f"--{name} must not contain duplicates")
    command = ["train", "--run-dir", str(args.run_dir), "--model", *args.model,
               "--size", *args.size, "--tech", *args.tech]
    if args.gpus:
        command += ["--gpus", *args.gpus]
    if args.epochs:
        command += ["--epochs", str(args.epochs)]
    return workflow.main(command + (["--dry-run"] if args.dry_run else []))


if __name__ == "__main__":
    raise SystemExit(main())
