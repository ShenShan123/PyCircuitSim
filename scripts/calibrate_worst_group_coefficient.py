#!/usr/bin/env python3
"""Freeze one W coefficient from paired scratch-model training gradients.

No optimizer steps, validation values, test values, or circuit scores enter
this diagnostic. The floor values are conservative objective hyperparameters
inherited from S's tail policy, not claimed reference-resolution measurements.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.config import TECH_CONFIGS, tech_scope_vocab_size
from neural_network.data.dataset import MOSFETDataset, load_and_split_bsimar, validate_canonical_dataset
from neural_network.data.worst_group import prepare_worst_group
from neural_network.losses.bni_mae import MAELoss, compute_lds_weights_per_target
from neural_network.losses.worst_group import WorstGroupLoss
from neural_network.models.direct_net import DirectNet
from neural_network.models.transformer import TransformerEncoderModel
from neural_network.data.contracts import BSIMAR_FULL_TERMINAL_COLUMN_ORDER
from neural_network.utils.seed import set_seed

OBJECTIVE_FLOORS = np.array([200 * 2.0 ** -42] * 3 + [1e-20] * 3)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_digest(model: nn.Module) -> str:
    """Fingerprint all initial weights, including the technology embedding."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def coefficient_from_norms(base_norms: np.ndarray, worst_norms: np.ndarray) -> float:
    """Apply the preregistered rule without per-bundle manual adjustments."""
    base = np.asarray(base_norms, dtype=np.float64)
    worst = np.asarray(worst_norms, dtype=np.float64)
    if (base.ndim != 1 or base.shape != worst.shape or not len(base)
            or not np.isfinite(base).all() or not np.isfinite(worst).all()
            or np.any(base <= 0) or np.any(worst <= 0)):
        raise ValueError("coefficient calibration requires finite positive paired gradient norms")
    ratios = base / worst
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("coefficient calibration gradient ratios must be finite and positive")
    coefficient = min(.01, .1 * float(np.median(ratios)))
    if not np.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("coefficient calibration produced an invalid coefficient")
    return coefficient


def gradient_norm(loss: torch.Tensor, parameters: tuple[nn.Parameter, ...], *,
                  retain_graph: bool) -> float:
    """Compute the full-parameter L2 norm without writing optimizer gradients."""
    if loss.ndim != 0 or not torch.isfinite(loss):
        raise ValueError("coefficient calibration loss must be finite and scalar")
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph)
    squared = sum(gradient.detach().double().square().sum() for gradient in gradients)
    value = float(torch.sqrt(squared).item())
    if not np.isfinite(value) or value <= 0:
        raise ValueError("coefficient calibration gradient norm must be finite and positive")
    return value


def calibrate_batches(
    model: nn.Module,
    dataset: MOSFETDataset,
    weights: np.ndarray,
    group_ids: np.ndarray,
    objective: WorstGroupLoss,
    batches: np.ndarray,
    device: torch.device,
    family: str = "direct",
) -> list[dict[str, float | int]]:
    """Pair both gradient calculations on one train-mode forward per batch."""
    if batches.ndim != 2 or batches.dtype.kind not in "iu" or not batches.size:
        raise ValueError("calibration batches must be a nonempty integer row matrix")
    if np.any(batches < 0) or np.any(batches >= len(dataset)):
        raise ValueError("calibration batches contain out-of-range training rows")
    if dataset.raw_outputs is None or dataset.row_ids is None:
        raise ValueError("calibration requires original raw labels and stable training row IDs")
    if weights.shape != tuple(dataset.outputs.shape) or group_ids.shape != weights.shape:
        raise ValueError("calibration weights and group IDs must align with training rows")
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("coefficient calibration requires trainable parameters")
    before = model_digest(model)
    model.train()
    criterion = MAELoss()
    records: list[dict[str, float | int]] = []
    for number, indices in enumerate(batches):
        x, y, codes = (dataset.inputs[indices].to(device), dataset.outputs[indices].to(device),
                       dataset.tech_codes[indices].to(device))
        prediction = model(x, y, tech_codes=codes) if family == 'transformer' else model(x, tech_codes=codes)
        base_loss = criterion(
            prediction.float(), dataset.outputs[indices].to(device),
            torch.as_tensor(weights[indices], dtype=torch.float32, device=device),
        )
        worst_loss = objective(
            prediction,
            torch.as_tensor(dataset.raw_outputs[indices], dtype=torch.float64, device=device),
            torch.as_tensor(group_ids[indices], dtype=torch.long, device=device),
        )
        base_norm = gradient_norm(base_loss, parameters, retain_graph=True)
        worst_norm = gradient_norm(worst_loss, parameters, retain_graph=False)
        records.append({
            "batch": number, "rows": len(indices),
            "base_loss": float(base_loss.detach()), "worst_loss": float(worst_loss.detach()),
            "base_gradient_norm": base_norm, "worst_gradient_norm": worst_norm,
            "gradient_norm_ratio": base_norm / worst_norm,
        })
    if model_digest(model) != before or any(parameter.grad is not None for parameter in parameters):
        raise RuntimeError("calibration mutated model weights or accumulated optimizer gradients")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["direct", "transformer"], default="direct")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tech", choices=["tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16"], required=True)
    parser.add_argument("--device", choices=["nmos", "pmos"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compute-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--bound-labels", action="store_true",
                        help="Calibrate the training-label-bounded W (W_bounded) objective")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        parser.error("coefficient calibration artifacts must be written under results/")
    if (output / "report.json").exists():
        parser.error("calibration report already exists; choose a fresh output directory")
    if args.compute_device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; no fallback is allowed")
    data_path = args.data.resolve()
    validate_canonical_dataset(data_path)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    set_seed(42)
    train, _, _, normalizer = load_and_split_bsimar(
        str(data_path), args.device, norm_mode="asinh", train_ratio=.8,
        val_ratio=.1, seed=42, exclude_techs=set(TECH_CONFIGS) - {args.tech},
        tech_scope=args.tech, split_mode="combo",
    )
    batch_size = 2048 if args.family == 'direct' else 1024
    rows_required = 32 * batch_size
    objective_stats = copy.deepcopy(normalizer.stats)
    if args.family == 'transformer':
        order = [objective_stats.output_columns.index(name) for name in BSIMAR_FULL_TERMINAL_COLUMN_ORDER]
        train.outputs = train.outputs[:, order]
        objective_stats.output_columns = list(BSIMAR_FULL_TERMINAL_COLUMN_ORDER)
        for field in ('output_mean', 'output_std', 'asinh_scale'):
            setattr(objective_stats, field, getattr(objective_stats, field)[order])
    if len(train) < rows_required:
        raise ValueError(f"registered calibration needs {rows_required} distinct training rows")
    spec, groups = prepare_worst_group(
        data_path, train.row_ids, args.device, floors=OBJECTIVE_FLOORS,
        min_count=64, scale_quantile=.9, label_bounds=args.bound_labels,
    )
    weights = compute_lds_weights_per_target(
        train.outputs.numpy(), n_bins=100, lds_kernel="gaussian", lds_ks=5, lds_sigma=.8,
    )
    means = weights.mean(axis=0, keepdims=True)
    means[means < 1e-12] = 1.
    weights = weights / means
    device = torch.device(args.compute_device)
    vocabulary_size = tech_scope_vocab_size(args.tech)
    if args.family == 'direct':
        model = DirectNet(input_dim=7, hidden_dim=256, n_layers=6, output_dim=6,
            num_tech_codes=vocabulary_size, tech_embed_dim=32,
            tech_embed_dropout=.1, unknown_code_id=vocabulary_size - 1).to(device)
        model_description = dict(family='directnet-full', size='medium', hidden=256,
                                 hidden_layers=6, tech_embed_dim=32)
    else:
        model = TransformerEncoderModel(input_dim=7, target_dim=6, d_model=192, nhead=6,
            num_layers=4, dim_feedforward=768, dropout=.15, num_tech_codes=vocabulary_size,
            tech_embed_dropout=.1, unknown_code_id=vocabulary_size - 1, ar_target_dim=6).to(device)
        model_description = dict(family='bsimar-full', size='medium', d_model=192, nhead=6,
                                 num_layers=4, dim_feedforward=768, dropout=.15, ar_target_dim=6)
    model_description.update(p_unknown=.1, num_tech_codes=vocabulary_size,
                             parameters=sum(p.numel() for p in model.parameters()))
    objective = WorstGroupLoss(objective_stats, spec, weight_cap=4.).to(device)
    batches = np.random.default_rng(20261003).permutation(len(train))[:rows_required].reshape(32, batch_size)
    selected_ids = np.asarray(train.row_ids[batches], dtype=np.int64)
    selection_path = output / "training_rows.npz"
    np.savez_compressed(selection_path, row_ids=selected_ids, training_indices=batches)
    norm_path = output / "normalization.npz"
    normalizer.stats.save(str(norm_path))
    groups_path = output / "groups.json"
    groups_path.write_text(json.dumps(spec.to_dict(), indent=2, sort_keys=True) + "\n")
    records = calibrate_batches(model, train, weights, groups, objective, batches, device, args.family)
    coefficient = coefficient_from_norms(
        np.array([record["base_gradient_norm"] for record in records]),
        np.array([record["worst_gradient_norm"] for record in records]),
    )
    source_paths = [
        Path(__file__).resolve(),
        ROOT / "external_compact_models/neural_network/data/worst_group.py",
        ROOT / "external_compact_models/neural_network/losses/worst_group.py",
        ROOT / "external_compact_models/neural_network/losses/bni_mae.py",
        ROOT / "external_compact_models/neural_network/data/dataset.py",
        ROOT / "external_compact_models/neural_network/data/normalize.py",
        ROOT / "external_compact_models/neural_network/data/sampling.py",
        ROOT / "external_compact_models/neural_network/models/direct_net.py",
        ROOT / "external_compact_models/neural_network/models/transformer.py",
        ROOT / "external_compact_models/neural_network/config.py",
        ROOT / "external_compact_models/neural_network/utils/seed.py",
    ]
    source = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
    metadata: dict[str, Any] = {
        "schema": "worst-group-gradient-calibration-v1", "role": "train-only-diagnostic",
        "tech": args.tech, "device": args.device, "coefficient": coefficient,
        "label_bounds": args.bound_labels,
        "rule": "min(0.01,0.1*median(base_gradient_norm/worst_gradient_norm))",
        "coefficient_frozen_across_future_seeds": True,
        "model": model_description,
        "initialization_seed": 42, "sampling_seed": 20261003,
        "initial_model_sha256": model_digest(model), "optimizer_steps": 0,
        "batch_size": batch_size, "batches": 32, "forward_mode": "train", "amp": False,
        "training_mode": "teacher-forced" if args.family == "transformer" else "direct",
        "base_objective": "existing mean-normalized LDS-weighted normalized six-surface MAE",
        "objective_floor_semantics": "S-policy regularization floors, not measured universal resolution",
        "objective_floors": OBJECTIVE_FLOORS.tolist(), "weight_cap": 4.,
        "dataset": str(data_path), "dataset_sha256": sha256(data_path),
        "dataset_completion_marker_sha256": sha256(data_path.with_suffix(".npz.complete")),
        "normalization": norm_path.name, "normalization_sha256": sha256(norm_path),
        "groups": groups_path.name, "groups_sha256": sha256(groups_path),
        "training_rows": selection_path.name, "training_rows_npz_sha256": sha256(selection_path),
        "selected_row_ids_sha256": hashlib.sha256(selected_ids.tobytes()).hexdigest(),
        "entire_training_split_row_ids_sha256": hashlib.sha256(np.asarray(train.row_ids, dtype=np.int64).tobytes()).hexdigest(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True).strip()),
        "source_files_sha256": source, "torch": torch.__version__, "numpy": np.__version__,
        "compute_device": str(device), "torch_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "cuda": torch.version.cuda, "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "records": records, "command": sys.argv,
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"{model_description['family']} {args.tech}/{args.device}: coefficient={coefficient:.17g}; {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
