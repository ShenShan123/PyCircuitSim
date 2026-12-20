#!/usr/bin/env python3
"""Pack released DirectNet models into self-contained LEVEL=75 ensembles."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.config import VALID_TECH_SCOPES, tech_scope_vocab_size
from neural_network.models.direct_net import DirectNetEnsemble
from pycircuitsim.models.mosfet_directnet import _load_artifacts, _sha256
from scripts.v710_regate_manifest import _dataset_provenance


def pack(source: Path, output: Path, tech: str) -> None:
    """Require identical data and coordinates within each polarity."""
    sizes = DirectNetEnsemble.SIZES
    provenance = _dataset_provenance(source, {("dnf", size, tech) for size in sizes})
    for device in ("nmos", "pmos"):
        states = []
        members = {}
        for size in sizes:
            path = source / f"{tech}_dnf_{size}_{device}_best.pt"
            net, _, codes, columns = _load_artifacts(path)
            marker = json.loads(Path(f"{path}.complete").read_text())
            if "ensemble" in marker or codes != tech_scope_vocab_size(tech):
                raise ValueError(f"Expected one {tech} DirectNet with local vocabulary: {path}")
            identity = {
                **provenance[path.name + ".complete"],
                "normalization_sha256": marker["normalization_sha256"],
            }
            if not states:
                shared = identity
                norm = source / marker["normalization"]
            elif identity != shared:
                raise ValueError(f"Ensemble dataset or normalization mismatch: {path}")
            states.append(net.state_dict())
            members[path.name] = marker["checkpoint_sha256"]

        stem = f"{tech}_dnf_ensemble_{device}"
        checkpoint = output / f"{stem}_best.pt"
        norm_path = output / f"{stem}_norm.npz"
        torch.save(states, checkpoint)
        shutil.copyfile(norm, norm_path)
        completion = {
            **shared, "family": "directnet-full", "output_columns": columns,
            "checkpoint": checkpoint.name, "checkpoint_sha256": _sha256(checkpoint),
            "normalization": norm_path.name, "ensemble": DirectNetEnsemble.METHOD,
            "members": members,
        }
        Path(f"{checkpoint}.complete").write_text(
            json.dumps(completion, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tech", nargs="+", required=True, choices=VALID_TECH_SCOPES)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.tech)) != len(args.tech):
        parser.error("duplicate --tech")
    output = (ROOT / args.output_dir).resolve()
    if (ROOT / "results").resolve() not in output.parents or output.exists():
        parser.error("--output-dir must be a new directory under results/")
    output.mkdir(parents=True)
    for tech in args.tech:
        pack(ROOT / "released_checkpoints/v772_r2", output, tech)


if __name__ == "__main__":
    main()
