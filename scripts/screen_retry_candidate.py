#!/usr/bin/env python3
"""Reject an earlier-family re-try (E1, E1b, E2-E5, E7) against its matched control.

The value, sign, off-current and full-Jacobian guards are the basis
screen's, unchanged. Only the provenance check differs: both bundles must be
clean drain-basis from-scratch runs on the same commit, GPU, data and update
count, and must differ in exactly the registered mechanism of the arm.
E6 is the J recipe and uses ``screen_current_jacobian_candidate.py``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYCIRCUITSIM_TORCH_THREADS"):
        os.environ[variable] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))
sys.path.insert(0, str(ROOT))

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER  # noqa: E402
from scripts.screen_current_basis_candidate import screen  # noqa: E402
from scripts.screen_current_jacobian_candidate import MATCHED_TRAINING_FIELDS  # noqa: E402

SUBTHRESHOLD = dict(floor=1e-12, off_floor=1e-10, ceiling_k=1.0, ceiling_w=1.0)
# Frozen registrations (docs/plans/2026-10-04-earlier-family-retry.md).
REGISTERED: dict[str, dict[str, Any]] = {
    "E1": {"current_jacobian": dict(coefficient=0.02, batch_size=2048, space="normalized-id",
                                    id_floor=1e-12, strong_floor=1e-6, strong_boost=4.0)},
    "E1b": {"current_jacobian": dict(coefficient=0.02, batch_size=2048, space="normalized-id",
                                     id_floor=1e-12, strong_floor=1e-6, strong_boost=4.0,
                                     exclude_abs_vds_at_most=0.005)},
    "E2": {"subthresh": dict(coefficient=0.002, s2=1e-9, upper=1e-6, **SUBTHRESHOLD)},
    "E3": {"subthresh": dict(coefficient=0.02, s2=1e-7, upper=3e-5, **SUBTHRESHOLD)},
    "E4": {"charge_jacobian": dict(coefficient=0.05, batch_size=2048, space="normalized", cap_floor=1e-19)},
    "E5": {"normalization_rule": "frozen-control-v1"},
    "E7": {"lds_mode": "density"},
}
MECHANISM_FIELDS = ("subthresh", "charge_jacobian", "lds_mode", "normalization_from",
                    "worst_group", "selection", "current_basis", "masked_targets")


def validate_retry_markers(control: dict[str, Any], candidate: dict[str, Any], dataset_sha: str,
                           tech: str, device: str, arm: str) -> None:
    """Require one clean recipe; only the arm's registered mechanism may differ."""
    for name, marker in (("control", control), ("candidate", candidate)):
        if marker.get("family") != "directnet-full" or marker.get("dataset_sha256") != dataset_sha:
            raise ValueError(f"{name} must be a DirectNet bundle on the screened dataset")
        if marker.get("output_columns") != list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER):
            raise ValueError(f"{name} must use the drain basis")
        if not str(marker.get("checkpoint", "")).endswith(f"_{device}_best.pt"):
            raise ValueError(f"{name} checkpoint polarity differs from the declared device")
        training = marker.get("training")
        if not isinstance(training, dict) or training.get("tech_scope") != tech:
            raise ValueError(f"{name} training technology differs from the declared scope")
        missing = [field for field in MATCHED_TRAINING_FIELDS if field not in training]
        if missing:
            raise ValueError(f"{name} lacks matched-training metadata: {missing}")
        if (training.get("training_dirty") is not False
                or not re.fullmatch(r"[0-9a-f]{40}", str(training["training_commit"]))
                or training["amp"] is not False or training["init_from"] is not None
                or training["split_mode"] != "combo" or training["id_asinh_scale"] is not None):
            raise ValueError(f"{name} is not a clean from-scratch comparison")
    base, trial = control["training"], candidate["training"]
    if any(base.get(field) for field in MECHANISM_FIELDS):
        raise ValueError("control must carry no experimental mechanism")
    if (base.get("current_jacobian") or {}).get("coefficient", 0) != 0:
        raise ValueError("control must not train on derivatives")
    registered = REGISTERED[arm]
    for field, expected in registered.items():
        actual = trial.get(field)
        if isinstance(expected, dict):
            if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in expected.items()):
                raise ValueError(f"candidate {field} differs from the {arm} registration")
        elif actual != expected:
            raise ValueError(f"candidate {field} differs from the {arm} registration")
    allowed = set(registered) | ({"normalization_from"} if arm == "E5" else set())
    if arm not in ("E1", "E1b") and (trial.get("current_jacobian") or {}).get("coefficient", 0) != 0:
        raise ValueError(f"{arm} must not train on current derivatives")
    for field in MECHANISM_FIELDS:
        if field not in allowed and trial.get(field):
            raise ValueError(f"candidate carries an unregistered mechanism: {field}")
    if arm == "E5" and not str(trial["normalization_from"].get("path", "")).endswith("_norm.npz"):
        raise ValueError("E5 must freeze a control bundle's normalization")
    if arm in ("E1", "E1b") and base.get("current_jacobian", {}).get("sha256") != trial["current_jacobian"].get("sha256"):
        raise ValueError("E1 and its control must name the same derivative sidecar")
    for field in ("dataset_source_commit", "dataset_completion_marker_sha256"):
        if not control.get(field) or control[field] != candidate.get(field):
            raise ValueError(f"matched bundle metadata differs: {field}")
    for field in MATCHED_TRAINING_FIELDS:
        if field == "normalization_rule" and arm == "E5":
            continue
        if base[field] != trial[field]:
            raise ValueError(f"matched training metadata differs: {field}")
    if arm != "E5" and control.get("normalization_sha256") != candidate.get("normalization_sha256"):
        raise ValueError("only E5 may change the fitted normalization")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "candidate", "data", "current_jacobian", "jacobian_data", "output"):
        parser.add_argument("--"+name.replace("_", "-"), dest=name, type=Path, required=True)
    parser.add_argument("--arm", choices=sorted(REGISTERED), required=True)
    parser.add_argument("--tech", choices=["tsmc5", "tsmc12"], required=True)
    parser.add_argument("--device", choices=["nmos", "pmos"], required=True)
    parser.add_argument("--value-rows", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (not args.output.is_relative_to(ROOT/"results") or args.output.suffix != ".json"
            or not 1 <= args.value_rows <= 50000 or args.batch_size < 1):
        parser.error("invalid output or screen settings")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError("use a fresh isolated rejection-screen output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.basis = "drain"
    try:
        report = screen(args, lambda *markers: validate_retry_markers(*markers, args.arm))
        report["arm"] = args.arm
    except Exception as exc:
        report = dict(status="ERROR", qualification_passed=False, tech=args.tech, device=args.device,
                      arm=args.arm, convergence="NOT_APPLICABLE: no circuit solve",
                      rejection_reasons=[str(exc)], error_type=type(exc).__name__)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps(dict(status=report["status"], report=str(args.output),
                          rejection_reasons=report["rejection_reasons"][:20])))
    return {"SCREEN_PASS": 0, "REJECTED": 1, "ERROR": 2, "INCOMPLETE": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
