"""Single full-terminal training loop for DirectNet and BSIM-AR.

Both architectures share the same data, normaliser, LDS-MAE loss, cosine
schedule, and early-stop pattern. The only differences:

* the Transformer's ``forward`` uses teacher forcing by default, with an
  opt-in deployed-rollout path for full-terminal fine-tuning, and runs
  autoregressively at eval time;
* the Transformer trains in its declared charge-first order and saves an
  architecture sidecar so the simulator can rebuild the model.

Both differences are gated on a single ``is_transformer`` flag inside
``_train_loop``. Public entry points: ``train_directnet`` and
``train_transformer``.
"""

from __future__ import annotations

import os
import time
import hashlib
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from neural_network.config import (
    DirectNetConfig, TransformerConfig,
    CHECKPOINT_DIR, RESULTS_DIR,
    CODE_TO_TECH_VARIANT,
    NUM_TSMC_CODES_WITH_UNKNOWN,
)
from neural_network.data.dataset import MOSFETDataset, load_and_split_bsimar
from neural_network.data.contracts import (
    BSIMAR_FULL_TERMINAL_COLUMN_ORDER,
    CURRENT_BASIS_COLUMN_ORDERS,
    FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
    FULL_TERMINAL_OUTPUT_CONTRACT,
)
from neural_network.data.normalize import (
    _NormalizerBase,
)
from neural_network.losses.bni_mae import MAELoss, compute_lds_weights_per_target

# V6 Tier 2 (2026-05-09): both DirectNet and the Transformer train with
# asinh + z-score outputs. Concentrates loss on the small-Id band that
# dominates inverter trip-point NRMSE.
_NORM_MODE = "asinh"
_NUM_WORKERS = 8


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _full_terminal_dataset_provenance(data_path: str) -> Dict[str, object]:
    """Return the immutable dataset identity embedded in a model bundle."""
    path = Path(data_path)
    marker_path = path.with_suffix(path.suffix + ".complete")
    if not marker_path.is_file():
        raise ValueError(
            f"full-terminal dataset completion marker is missing: {marker_path}"
        )
    try:
        marker = json.loads(marker_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"invalid full-terminal dataset marker: {marker_path}"
        ) from exc
    if not isinstance(marker, dict) or marker.get("dataset") != path.name:
        raise ValueError("full-terminal dataset marker names a different file")
    dataset_sha256 = _sha256_file(path)
    if marker.get("dataset_sha256") != dataset_sha256:
        raise ValueError("full-terminal dataset checksum does not match marker")
    source_commit = marker.get("source_commit")
    if not isinstance(source_commit, str) or len(source_commit) != 40:
        raise ValueError("full-terminal dataset source commit is invalid")
    if marker.get("source_dirty") is not False:
        raise ValueError("full-terminal dataset came from a dirty source tree")
    return {
        "dataset": path.name,
        "dataset_sha256": dataset_sha256,
        "dataset_completion_marker": marker_path.name,
        "dataset_completion_marker_sha256": _sha256_file(marker_path),
        "dataset_source_commit": source_commit,
    }


# ── Batch iteration (V7.0.2) ───────────────────────────────────────────────

class _DeviceBatches:
    """Epoch iterator over tensors parked on the training device.

    Drop-in for ``DataLoader`` in this trainer: same yielded tuples, same
    tail-batch behaviour, same shuffle-per-epoch semantics.

    Why it exists: every split is already a set of in-memory tensors, but
    the shipped path wrapped them in a ``TensorDataset`` and handed that to
    a ``DataLoader`` with 8 worker processes. Per batch that is 2048
    individual ``__getitem__`` calls, a collate, and an IPC copy — to
    deliver what is one contiguous slice of a tensor that already exists.
    Measured on DirectNet-large / batch 2048: **11.0 ms/step -> 3.3 ms/step**.

    The whole train split is small enough to park on the GPU (1.6M rows x
    34 float32 columns = 218 MB); ``_pick_loader`` checks free memory and
    falls back to the ``DataLoader`` when it would not fit comfortably.
    """

    def __init__(
        self, tensors: Sequence[torch.Tensor], batch_size: int,
        shuffle: bool, device: torch.device,
    ) -> None:
        self.tensors = [t.to(device, non_blocking=True) for t in tensors]
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.device = device
        self.n = int(self.tensors[0].shape[0])

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        bs = self.batch_size
        if self.shuffle:
            perm = torch.randperm(self.n, device=self.device)
            for i in range(0, self.n, bs):
                idx = perm[i:i + bs]
                yield tuple(t[idx] for t in self.tensors)
        else:
            # Contiguous views — no gather, no copy.
            for i in range(0, self.n, bs):
                yield tuple(t[i:i + bs] for t in self.tensors)


def _device_resident_bytes(tensors: Sequence[torch.Tensor]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


def _pick_loader(
    tensors: Sequence[torch.Tensor], batch_size: int, shuffle: bool,
    device: torch.device, label: str,
):
    """Return a GPU-resident iterator when it fits, else a ``DataLoader``.

    Override with ``BSIMAR_LOADER=torch`` to force the legacy path (e.g.
    to reproduce a historical run) or ``=device`` to force residency.
    """
    choice = os.environ.get("BSIMAR_LOADER", "auto").lower()
    if choice not in ("auto", "torch", "device"):
        raise ValueError(
            f"BSIMAR_LOADER must be auto|torch|device, got {choice!r}")

    need = _device_resident_bytes(tensors)
    if choice == "device":
        fits = True
    elif choice == "torch" or device.type != "cuda":
        fits = False
    else:
        free, _total = torch.cuda.mem_get_info(device)
        # Half of free memory: the model, optimizer state, activations and
        # any co-tenant training stream still need room.
        fits = need < 0.5 * free

    if fits:
        print(f"  Loader[{label}]: device-resident "
              f"({need / 1e6:.0f} MB on {device})")
        return _DeviceBatches(tensors, batch_size, shuffle, device)

    print(f"  Loader[{label}]: torch DataLoader "
          f"({need / 1e6:.0f} MB, num_workers={_NUM_WORKERS})")
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
        num_workers=_NUM_WORKERS, pin_memory=True, persistent_workers=True)


# ── Pre-flight checks ──────────────────────────────────────────────────────

def _assert_codes_in_vocab(
    datasets: Sequence[MOSFETDataset], num_tech_codes: int, tech_scope: str,
) -> None:
    """Raise if any split carries a tech code the embedding cannot index.

    audit C6q: ``nn.Embedding(num_tech_codes)`` has no range check of its
    own — an out-of-range code is an IndexError on CPU and an opaque
    device-side assert on CUDA, both surfacing an epoch into a multi-hour
    run with nothing naming the offending tech. The reachable case is the
    universal scope, whose vocabulary is TSMC-only (0-16 + UNKNOWN 17)
    while the registry also numbers ASAP7 at 18-21.
    """
    maxima = [int(ds.tech_codes.max()) for ds in datasets if len(ds) > 0]
    if not maxima or max(maxima) < num_tech_codes:
        return
    offenders = sorted({
        int(c)
        for ds in datasets if len(ds) > 0
        for c in torch.unique(ds.tech_codes).tolist()
        if int(c) >= num_tech_codes
    })
    named = ", ".join(
        f"{c}={CODE_TO_TECH_VARIANT.get(c, ('?', '?'))}" for c in offenders)
    raise ValueError(
        f"tech_scope={tech_scope!r}: dataset carries tech code(s) outside "
        f"the embedding vocabulary (num_tech_codes={num_tech_codes}, valid "
        f"0..{num_tech_codes - 1}): {named}. Drop those rows with "
        f"--exclude-techs, or size the vocabulary with --num-tech-codes "
        f"and warm-start from a checkpoint that has the extra rows.")


# ── Per-epoch helpers ──────────────────────────────────────────────────────

def _epoch_train(
    model: nn.Module, loader: DataLoader,
    criterion: MAELoss, optimizer: optim.Optimizer,
    device: torch.device, is_transformer: bool,
    ema_model: Optional[nn.Module] = None,
    subthresh_loss: Optional[nn.Module] = None,
    aux_norm: Optional[Dict[str, torch.Tensor]] = None,
    amp: bool = False,
    clip_grad: bool = False,
    autoregressive_training: bool = False,
    jacobian_objective: Optional[Callable[[nn.Module], torch.Tensor]] = None,
    worst_group_loss: Optional[nn.Module] = None,
    worst_group_coefficient: float = 0.0,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    """Run one epoch and return mean total and auxiliary loss."""
    model.train()
    # V7.0.2 — accumulate on-device. The old ``float(loss.item())`` per
    # batch forced a host sync every step (~800/epoch) for a scalar only
    # printed once per epoch.
    total = torch.zeros((), device=device)
    total_aux = torch.zeros((), device=device)
    n = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        x, y, tc, w = batch[:4]
        x, y, tc, w = (x.to(device), y.to(device),
                       tc.to(device), w.to(device))
        optimizer.zero_grad()
        with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            pred = (
                model(
                    x,
                    None if autoregressive_training else y,
                    tech_codes=tc,
                )
                if is_transformer else model(x, tech_codes=tc)
            )
            loss = criterion(pred.float(), y, weights=w)
        if subthresh_loss is not None:
            sub = subthresh_loss(
                x_norm=x, y_pred_norm=pred, y_true_norm=y,
                in_mean=aux_norm["in_mean"], in_std=aux_norm["in_std"],
                out_std=aux_norm["out_std"], out_mean=aux_norm["out_mean"],
                asinh_scale=aux_norm["asinh_scale"])
            loss = loss + sub
            total_aux += sub.detach()
        if jacobian_objective is not None:
            auxiliary = jacobian_objective(model)
            loss = loss + auxiliary
            total_aux += auxiliary.detach()
        if worst_group_loss is not None:
            raw, groups = (value.to(device) for value in batch[4:])
            auxiliary = worst_group_coefficient * worst_group_loss(pred, raw, groups)
            loss = loss + auxiliary
            total_aux += auxiliary.detach()
        if (jacobian_objective is not None or worst_group_loss is not None) and not torch.isfinite(loss):
            raise FloatingPointError("non-finite training objective")
        loss.backward()
        if jacobian_objective is not None or worst_group_loss is not None:
            gradients = [parameter.grad.detach().reshape(-1) for parameter in model.parameters()
                         if parameter.grad is not None]
            if gradients and not torch.isfinite(torch.cat(gradients)).all():
                raise FloatingPointError(
                    "non-finite experimental objective gradient before optimizer update")
        if is_transformer or clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if ema_model is not None:
            ema_model.update_parameters(model)
        total += loss.detach()
        n += 1
    n = max(n, 1)
    return float(total) / n, float(total_aux) / n


@torch.no_grad()
def _epoch_eval(
    model: nn.Module, loader: DataLoader, criterion: MAELoss,
    device: torch.device, is_transformer: bool,
    amp: bool = False,
    autoregressive: bool = False,
    target_mask: Optional[torch.Tensor] = None,
) -> float:
    """Evaluate one epoch, optionally matching Transformer deployment.

    ``target_mask`` (1, n_outputs) zeroes masked columns exactly as in training.
    """
    model.eval()
    total = torch.zeros((), device=device)
    n = 0
    for x, y, tc in loader:
        x, y, tc = x.to(device), y.to(device), tc.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            enabled=amp):
            if is_transformer:
                pred = model(
                    x,
                    None if autoregressive else y,
                    tech_codes=tc,
                )
            else:
                pred = model(x, tech_codes=tc)
        loss = (criterion(pred.float(), y) if target_mask is None
                else criterion(pred.float(), y, weights=target_mask))
        total += loss.detach()
        n += 1
    return float(total) / max(n, 1)


@torch.no_grad()
def _collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device,
    is_transformer: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect (pred_norm, true_norm, tech_codes) on a loader (AR for TF)."""
    model.eval()
    all_pred, all_true, all_tc = [], [], []
    for x, y, tc in loader:
        x, tc = x.to(device), tc.to(device)
        pred = model(x, tech_codes=tc)  # AR inference for the Transformer
        all_pred.append(pred.cpu().numpy())
        all_true.append(y.cpu().numpy())
        all_tc.append(tc.cpu().numpy())
    return (np.concatenate(all_pred),
            np.concatenate(all_true),
            np.concatenate(all_tc))


def _per_tech_report(
    pred_norm: np.ndarray, true_norm: np.ndarray,
    tech_codes: np.ndarray, normalizer: _NormalizerBase,
    raw_outputs: Optional[np.ndarray] = None,
    tech_scope: str = "universal",
) -> None:
    from neural_network.config import CODE_TO_TECH_VARIANT, LOCAL_VARIANT_CODES
    from neural_network.eval.metrics import compute_physical_metrics

    print(f"\n{'Tech':>15s} | {'n_test':>6s} | "
          f"{'NRMSE%':>8s} | {'R2':>8s}")
    print("-" * 50)
    code_names = (CODE_TO_TECH_VARIANT if tech_scope == "universal" else
                  {code: pair for pair, code in LOCAL_VARIANT_CODES[tech_scope].items()})
    for code in sorted(np.unique(tech_codes)):
        mask = tech_codes == code
        tech, variant = code_names.get(int(code), ("unk", "unk"))
        m = compute_physical_metrics(
            pred_norm[mask], true_norm[mask], normalizer,
            true_physical=None if raw_outputs is None else raw_outputs[mask])
        nr = [v["NRMSE(%)"] for v in m.values()
              if not np.isnan(v["NRMSE(%)"])]
        r2 = [v["R2"] for v in m.values() if not np.isnan(v["R2"])]
        print(f"{tech}:{variant:>9s} | {mask.sum():6d} | "
              f"{(np.mean(nr) if nr else float('nan')):8.3f} | "
              f"{(np.mean(r2) if r2 else float('nan')):8.4f}")


# ── Generic train loop ─────────────────────────────────────────────────────

def _train_loop(
    *,
    model: nn.Module,
    train_ds, val_ds, test_ds,
    normalizer: _NormalizerBase,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    save_prefix: str,
    device: torch.device,
    overwrite: bool,
    is_transformer: bool,
    arch_config: Optional[dict] = None,
    class_weights: Optional[Dict[str, float]] = None,
    swa_mode: str = "none",
    ema_decay: float = 0.999,
    subthresh: bool = False,
    lam_subthresh: float = 0.05,
    subthresh_s2: float = 1e-9,
    subthresh_upper: float = 1e-6,
    subthresh_floor: float = 1e-12,
    subthresh_off_floor: float = 1e-10,
    subthresh_ceiling_k: float = 1.0,
    subthresh_ceiling_w: float = 1.0,
    amp: bool = False,
    clip_grad: bool = False,
    autoregressive_validation: bool = False,
    autoregressive_training: bool = False,
    run_metadata: Optional[Dict[str, object]] = None,
    cosine_epochs: Optional[int] = None,
    save_epoch_snapshots: bool = False,
    jacobian_objective: Optional[Callable[[nn.Module], torch.Tensor]] = None,
    worst_group_loss: Optional[nn.Module] = None,
    worst_group_ids: Optional[np.ndarray] = None,
    worst_group_coefficient: float = 0.0,
    steps_per_epoch: Optional[int] = None,
    masked_targets: Optional[Sequence[str]] = None,
    lds_mode: str = "legacy",
) -> Tuple[nn.Module, _NormalizerBase]:
    horizon = epochs if cosine_epochs is None else cosine_epochs
    if epochs < 1 or horizon < epochs or horizon < 1:
        raise ValueError("cosine horizon must cover the requested epoch budget")
    metadata = run_metadata if run_metadata is not None else {}
    root = Path(__file__).resolve().parents[3]
    metadata.update({
        "seed": int(torch.initial_seed()),
        "training_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "training_dirty": bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, text=True).strip()),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": str(device), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "amp": amp, "swa_mode": swa_mode, "ema_decay": ema_decay,
        "cosine_epochs": horizon,
    })
    metadata.setdefault("normalization_rule", "asinh-geomean-v1")
    split_digest = hashlib.sha256()
    for name, ds in zip(("train", "validation", "test"), (train_ds, val_ds, test_ds)):
        split_digest.update(name.encode())
        split_digest.update(np.asarray(ds.row_ids, dtype=np.int64).tobytes())
    metadata["split_order_sha256"] = split_digest.hexdigest()
    if amp:
        print("  AMP: bf16 autocast ON (train + validation)")
    if autoregressive_validation and not is_transformer:
        raise ValueError(
            "autoregressive_validation requires a Transformer model")
    if autoregressive_training and not is_transformer:
        raise ValueError(
            "autoregressive_training requires a Transformer model")
    normalized_columns = list(
        normalizer.stats.output_columns
        if normalizer.stats.output_columns is not None
        else FULL_TERMINAL_OUTPUT_COLUMN_ORDER
    )
    allowed_columns = [list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)]
    if not is_transformer:
        allowed_columns.extend(list(order) for basis, order in CURRENT_BASIS_COLUMN_ORDERS.items()
                               if basis != "drain")
    if normalized_columns not in allowed_columns:
        raise ValueError(
            "normalizer columns do not match the full-terminal contract: "
            f"{normalized_columns}"
        )
    ordered_transformer_columns: Optional[list[str]] = None
    if is_transformer:
        ordered_transformer_columns = list(BSIMAR_FULL_TERMINAL_COLUMN_ORDER)
        if (len(ordered_transformer_columns) != len(normalized_columns)
                or set(ordered_transformer_columns) != set(normalized_columns)):
            raise ValueError(
                "Transformer target columns must be a permutation of the "
                f"normalizer columns: target={ordered_transformer_columns}, "
                f"normalizer={normalized_columns}")
        permutation = [
            normalized_columns.index(name)
            for name in ordered_transformer_columns
        ]
        for ds in (train_ds, val_ds, test_ds):
            ds.outputs = torch.tensor(
                ds.outputs.numpy()[:, permutation], dtype=torch.float32)
        print(f"  Transformer target order: {ordered_transformer_columns}")
        validation_mode = (
            "autoregressive" if autoregressive_validation else "teacher-forced"
        )
        training_mode = (
            "autoregressive" if autoregressive_training else "teacher-forced"
        )
        print(f"  Transformer training mode: {training_mode}")
        print(f"  Transformer validation mode: {validation_mode}")

    print("  Computing LDS weights …")
    lds = compute_lds_weights_per_target(
        train_ds.outputs.numpy(), n_bins=100,
        lds_kernel="gaussian", lds_ks=5, lds_sigma=0.8, reweight=lds_mode)
    if lds_mode != "legacy":
        metadata["lds_mode"] = lds_mode
        print(f"  LDS reweighting: {lds_mode}; per-target max weight = "
              f"{np.round(lds.max(axis=0), 3).tolist()}")
    means = lds.mean(axis=0, keepdims=True)
    means[means < 1e-12] = 1.0
    lds = lds / means

    # V6.4.7 S9b (plan P5 plumbing, pulled forward): per-sample-class
    # multipliers folded into the LDS tensor AFTER the per-target
    # mean-normalization above, then the product is RENORMALIZED to unit
    # mean per target — otherwise the effective LR changes and confounds
    # every A/B against control. Runs BEFORE the column-weight presets so
    # their deliberately non-unit means (e.g. qs=0) are preserved.
    if class_weights is not None:
        names = getattr(train_ds, "sample_class_names", None)
        sc = getattr(train_ds, "sample_class", None)
        if names is None or sc is None:
            raise ValueError(
                "class_weights requires a dataset with sample_class and "
                "meta_sample_class_names (regenerate the .npz with a "
                "sample_class-aware generator).")
        unknown = sorted(set(class_weights) - set(names))
        if unknown:
            raise ValueError(
                f"class_weights names {unknown} not in dataset "
                f"sample_class names {names}")
        w = np.ones(len(sc), dtype=np.float32)
        sc_np = sc.numpy()
        for name, mult in class_weights.items():
            w[sc_np == names.index(name)] = float(mult)
        lds = lds * w[:, None]
        prod_means = lds.mean(axis=0, keepdims=True)
        prod_means[prod_means < 1e-12] = 1.0
        lds = lds / prod_means
        print(f"  Class weights: {class_weights}")
        print(f"  LDS x class-weight product renormalized; post-product "
              f"per-target mean = {np.round(lds.mean(axis=0), 6).tolist()}")

    target_mask = None
    if masked_targets:
        # Diagnostic: drop named surfaces from the training and selection loss.
        # Unmasked columns keep their exact per-column gradient (MAE stays a
        # mean over all columns), so only the masked heads' gradients vanish.
        unknown = sorted(set(masked_targets).difference(normalized_columns))
        if unknown or len(set(masked_targets)) >= len(normalized_columns):
            raise ValueError(f"invalid masked targets {list(masked_targets)}")
        keep = np.array([name not in masked_targets for name in normalized_columns],
                        dtype=np.float64)
        lds = lds * keep[None, :]
        target_mask = torch.tensor(keep[None, :], dtype=torch.float32, device=device)
        metadata["masked_targets"] = sorted(set(masked_targets))
        print(f"  Masked targets (train and validation loss): {sorted(set(masked_targets))}")

    train_tensors = (train_ds.inputs, train_ds.outputs, train_ds.tech_codes,
                     torch.tensor(lds, dtype=torch.float32))
    if worst_group_loss is not None:
        train_tensors += (torch.as_tensor(train_ds.raw_outputs, dtype=torch.float64),
                          torch.as_tensor(worst_group_ids, dtype=torch.long))
    train_loader = _pick_loader(
        train_tensors,
        batch_size, True, device, "train")
    epoch_steps = len(train_loader) if steps_per_epoch is None else steps_per_epoch
    if not isinstance(epoch_steps, int) or not 1 <= epoch_steps <= len(train_loader):
        raise ValueError("steps_per_epoch must be within the nonempty training loader")
    metadata["steps_per_epoch"] = epoch_steps
    val_loader = _pick_loader(
        (val_ds.inputs, val_ds.outputs, val_ds.tech_codes),
        batch_size, False, device, "val")
    test_loader = _pick_loader(
        (test_ds.inputs, test_ds.outputs, test_ds.tech_codes),
        batch_size, False, device, "test")

    # V7.0.2 — fused AdamW folds the whole parameter update into one
    # kernel. At these model sizes the step is launch-overhead-bound, so
    # this is the single largest remaining training win after the loader:
    # 3.29 -> 1.77 ms/step on DirectNet-large. CUDA-only; the CPU path
    # keeps the reference implementation.
    optimizer = optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
        fused=(device.type == "cuda"))
    scheduler = CosineAnnealingLR(optimizer, T_max=horizon)
    criterion = MAELoss()

    # The subthreshold loss reads physical-space stats. Transformer output
    # tensors use their charge-first order, so permute only those stats.
    def _aux_cols_and_stats() -> Tuple[list, np.ndarray, np.ndarray, np.ndarray]:
        st = normalizer.stats
        if st.mode != "asinh" or st.asinh_scale is None:
            raise ValueError(
                "Aux losses require asinh output normalization")
        base_cols = (st.output_columns if st.output_columns is not None
                     else list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER))
        if not is_transformer:
            return base_cols, st.output_std, st.output_mean, st.asinh_scale
        assert ordered_transformer_columns is not None
        perm = [base_cols.index(c) for c in ordered_transformer_columns]
        return (ordered_transformer_columns, st.output_std[perm],
                st.output_mean[perm], st.asinh_scale[perm])

    def _nt(arr: np.ndarray) -> torch.Tensor:
        return torch.tensor(arr, dtype=torch.float32, device=device)

    # V6.4.7 S11 (P3) — subthreshold id value+ceiling term (asinh output
    # norm); re-scales the sub-uA roll-off (asinh s2) so the SRAM force_ic
    # weak-inversion band carries loss mass. Shares aux_norm (in_mean/in_std
    # for the per-fin OFF ceiling; out/asinh for denorm).
    subthresh_loss: Optional[nn.Module] = None
    aux_norm: Optional[Dict[str, torch.Tensor]] = None
    if subthresh:
        from neural_network.losses.bni_mae import SubthresholdIdLoss
        st = normalizer.stats
        cols, out_std_a, out_mean_a, asinh_a = _aux_cols_and_stats()
        subthresh_loss = SubthresholdIdLoss(
            lam=lam_subthresh, column_order=cols, s2=subthresh_s2,
            upper=subthresh_upper, id_floor=subthresh_floor,
            off_floor=subthresh_off_floor, ceiling_k=subthresh_ceiling_k,
            ceiling_w=subthresh_ceiling_w)
        aux_norm = {
            "in_mean": _nt(st.input_mean),
            "in_std": _nt(st.input_std),
            "out_std": _nt(out_std_a),
            "out_mean": _nt(out_mean_a),
            "asinh_scale": _nt(asinh_a),
        }
        print(f"  Subthreshold id loss ON (λ={lam_subthresh}, s2={subthresh_s2:g}, "
              f"upper={subthresh_upper:g}, off_floor={subthresh_off_floor:g}, "
              f"ceiling_k={subthresh_ceiling_k}, ceiling_w={subthresh_ceiling_w})")

    # V6.4.7 S9 — within-run weight averaging (P6, pulled forward).
    # "ema": per-step exponential moving average from epoch 1.
    # "swa": equal-weight averaging from 75% of max_epochs.
    # In either mode, val selection and the saved checkpoint use the
    # AVERAGED weights once averaging is active; the state_dict is taken
    # from avg_model.module so the on-disk key format is unchanged.
    if swa_mode not in ("none", "ema", "swa"):
        raise ValueError(f"swa_mode must be none|ema|swa, got {swa_mode!r}")
    avg_model = None
    swa_start = 1
    if swa_mode == "ema":
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        avg_model = AveragedModel(
            model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay),
            use_buffers=True)
        print(f"  SWA/EMA: per-step EMA, decay={ema_decay}")
    elif swa_mode == "swa":
        from torch.optim.swa_utils import AveragedModel
        avg_model = AveragedModel(model, use_buffers=True)
        swa_start = max(1, int(0.75 * epochs))
        print(f"  SWA/EMA: equal-weight SWA from epoch {swa_start}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = CHECKPOINT_DIR / f"{save_prefix}_best.pt"
    norm_path = CHECKPOINT_DIR / f"{save_prefix}_norm.npz"

    if best_path.exists() and not overwrite:
        raise SystemExit(
            f"Refusing to overwrite {best_path}. "
            "Pass --overwrite or pick a unique --exp-name.")

    snapshot_dir = CHECKPOINT_DIR / f"{save_prefix}_epochs"
    snapshots = []
    if save_epoch_snapshots:
        if snapshot_dir.exists() and not overwrite:
            raise FileExistsError(f"epoch snapshots already exist: {snapshot_dir}")
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    selected_epoch = 0
    bad = 0
    print(f"  Training {save_prefix} for {epochs} epochs "
          f"(patience={patience})")
    t0 = time.time()
    epoch = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_aux = _epoch_train(
            model, train_loader, criterion, optimizer, device, is_transformer,
            ema_model=avg_model if swa_mode == "ema" else None,
            subthresh_loss=subthresh_loss, aux_norm=aux_norm,
            amp=amp, clip_grad=clip_grad,
            autoregressive_training=autoregressive_training,
            jacobian_objective=jacobian_objective,
            worst_group_loss=worst_group_loss,
            worst_group_coefficient=worst_group_coefficient,
            max_batches=steps_per_epoch)
        if swa_mode == "swa" and epoch >= swa_start:
            avg_model.update_parameters(model)
            if epoch == swa_start:
                best_val = float("inf")  # selection switches candidates here
                bad = 0
        # Candidate = averaged weights once averaging is active, else raw.
        avg_active = (swa_mode == "ema"
                      or (swa_mode == "swa" and epoch >= swa_start))
        eval_model = avg_model if avg_active else model
        val_loss = _epoch_eval(
            eval_model, val_loader, criterion, device, is_transformer,
            amp=amp, autoregressive=autoregressive_validation,
            target_mask=target_mask)
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]

        if save_epoch_snapshots:
            snapshot = snapshot_dir / f"epoch{epoch:04d}.pt"
            state_src = avg_model.module if avg_active else model
            torch.save(state_src.state_dict(), snapshot)
            snapshots.append({"epoch": epoch, "file": snapshot.name,
                              "sha256": _sha256_file(snapshot),
                              "validation_loss": val_loss, "lr_after_epoch": lr_now})

        marker = ""
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            selected_epoch = epoch
            bad = 0
            state_src = avg_model.module if avg_active else model
            torch.save(state_src.state_dict(), str(best_path))
            normalizer.stats.save(str(norm_path))
            marker = " *best*"
        else:
            bad += 1

        if epoch <= 5 or epoch % 10 == 0 or marker:
            extra = (
                f" aux={train_aux:.5f}"
                if (subthresh_loss is not None or jacobian_objective is not None
                    or worst_group_loss is not None) else ""
            )
            print(f"  {epoch:4d} | train={train_loss:.5f}{extra} "
                  f"val={val_loss:.5f} lr={lr_now:.2e}{marker}")

        if bad >= patience:
            print(f"  Early stop at epoch {epoch}")
            break

    elapsed = time.time() - t0
    metadata.update({
        "epochs_run": epoch, "selected_epoch": selected_epoch,
        "early_stop_epoch": epoch if bad >= patience else None,
        "optimizer_steps": epoch * epoch_steps,
        "ema_updates": epoch * epoch_steps if swa_mode == "ema" else 0,
        "wall_seconds": elapsed, "best_validation_loss": best_val,
    })
    if save_epoch_snapshots:
        snapshot_manifest = snapshot_dir / "manifest.json"
        snapshot_manifest.write_text(json.dumps(snapshots, indent=2) + "\n")
        metadata["epoch_snapshots"] = {
            "directory": str(snapshot_dir), "manifest": snapshot_manifest.name,
            "manifest_sha256": _sha256_file(snapshot_manifest),
        }
    print(f"  Done in {elapsed:.0f}s "
          f"({elapsed / max(epoch, 1):.1f}s/epoch). Best val={best_val:.6f}")

    # Architecture sidecar for models the simulator can't shape-infer
    # (Transformer). DirectNet passes arch_config=None — unchanged.
    if arch_config is not None:
        np.savez(
            str(CHECKPOINT_DIR / f"{save_prefix}_config.npz"),
            **{k: np.array(v) for k, v in arch_config.items()})

    # Final test eval — use AR inference for the Transformer.
    model.load_state_dict(torch.load(str(best_path), weights_only=True))
    pred_norm, true_norm, test_tc = _collect_predictions(
        model, test_loader, device, is_transformer)
    if is_transformer:
        assert ordered_transformer_columns is not None
        inverse = [
            ordered_transformer_columns.index(name)
            for name in normalized_columns
        ]
        pred_norm = pred_norm[:, inverse]
        true_norm = true_norm[:, inverse]

    from neural_network.eval.metrics import compute_physical_metrics, print_metrics
    metrics = compute_physical_metrics(
        pred_norm, true_norm, normalizer, true_physical=test_ds.raw_outputs,
    )
    print("\nPhysical metrics (test set):")
    print_metrics(metrics)
    _per_tech_report(pred_norm, true_norm, test_tc, normalizer,
                     test_ds.raw_outputs, str(metadata.get("tech_scope", "universal")))
    print(f"\nSaved checkpoint: {best_path}")
    print(f"Saved norm stats: {norm_path}")
    return model, normalizer


# ── Public entry points ────────────────────────────────────────────────────

def train_directnet(
    data_path: str,
    device_type: str = "nmos",
    config: DirectNetConfig = DirectNetConfig(),
    device_str: str = "cpu",
    save_prefix: str = "refac_dnf_medium_nmos",
    exclude_techs: Optional[Set[str]] = None,
    num_tech_codes: int = NUM_TSMC_CODES_WITH_UNKNOWN,
    p_unknown: float = 0.1,
    max_rows: Optional[int] = None,
    overwrite: bool = False,
    tech_scope: str = "universal",
    swa_mode: str = "none",
    ema_decay: float = 0.999,
    class_weights: Optional[Dict[str, float]] = None,
    init_from: Optional[str] = None,
    amp: bool = False,
    split_mode: str = "combo",
    training_overlay_classes: Optional[Set[str]] = None,
    id_asinh_scale: Optional[float] = None,
    cosine_epochs: Optional[int] = None,
    save_epoch_snapshots: bool = False,
    current_jacobian: Optional[str] = None,
    lam_current_jacobian: float = 0.0,
    jacobian_batch_size: int = 128,
    jacobian_loss_cap: float = 10.0,
    lam_worst_group: float = 0.0,
    worst_group_floors: Optional[Sequence[float]] = None,
    worst_group_min_count: int = 64,
    worst_group_weight_cap: float = 4.0,
    steps_per_epoch: Optional[int] = None,
    normalization_from: Optional[str] = None,
    current_basis: str = "drain",
    masked_targets: Optional[Sequence[str]] = None,
    subthresh: bool = False,
    lam_subthresh: float = 0.05,
    subthresh_s2: float = 1e-9,
    subthresh_upper: float = 1e-6,
    subthresh_floor: float = 1e-12,
    subthresh_off_floor: float = 1e-10,
    subthresh_ceiling_k: float = 1.0,
    subthresh_ceiling_w: float = 1.0,
    lds_mode: str = "legacy",
    jacobian_space: str = "physical",
    jacobian_exclude_origin: bool = False,
    charge_jacobian: Optional[str] = None,
    lam_charge_jacobian: float = 0.0,
    charge_jacobian_batch_size: int = 2048,
) -> Tuple[nn.Module, _NormalizerBase]:
    """Train a six-surface DirectNet-Full checkpoint bundle."""
    from neural_network.models.direct_net import DirectNet, DirectNetSplit

    if current_basis not in CURRENT_BASIS_COLUMN_ORDERS:
        raise ValueError(f"unknown current basis {current_basis!r}")
    if current_basis != "drain" and (
            init_from or id_asinh_scale is not None or normalization_from
            or current_jacobian or lam_worst_group or class_weights):
        raise ValueError(
            "a changed current basis is a from-scratch single-mechanism arm")
    if id_asinh_scale is not None and init_from is not None:
        raise ValueError("a changed current transform must train from scratch")
    if normalization_from is not None and init_from is not None:
        raise ValueError("frozen-normalization coverage experiments train from scratch")
    for coefficient in (lam_current_jacobian, lam_worst_group):
        if not np.isfinite(coefficient) or coefficient < 0:
            raise ValueError("experimental loss coefficients must be finite and nonnegative")
    if lam_current_jacobian and not current_jacobian:
        raise ValueError("current Jacobian loss requires a validated sidecar")
    if current_jacobian is not None and (
        not isinstance(jacobian_batch_size, int) or isinstance(jacobian_batch_size, bool)
        or jacobian_batch_size < 1 or not np.isfinite(jacobian_loss_cap) or jacobian_loss_cap <= 0
    ):
        raise ValueError("Jacobian controls require a positive batch size and finite positive loss cap")
    if lam_current_jacobian and lam_worst_group:
        raise ValueError("screen J and W independently before combining objectives")
    if jacobian_space not in ("physical", "normalized-id"):
        raise ValueError(f"unknown Jacobian space {jacobian_space!r}")
    if jacobian_exclude_origin and jacobian_space != "normalized-id":
        raise ValueError("origin exclusion is defined only for the normalized id-Sobolev port")
    if not np.isfinite(lam_charge_jacobian) or lam_charge_jacobian < 0:
        raise ValueError("experimental loss coefficients must be finite and nonnegative")
    if lam_charge_jacobian and not charge_jacobian:
        raise ValueError("charge Jacobian loss requires a validated sidecar")
    if lam_charge_jacobian and (lam_current_jacobian or lam_worst_group):
        raise ValueError("screen charge and current derivative objectives independently")
    if (charge_jacobian or jacobian_space != "physical" or subthresh or lds_mode != "legacy") and (
            current_basis != "drain" or amp or init_from or split_mode != "combo"):
        raise ValueError("re-tried earlier families train drain-basis from scratch with frozen combo splits")
    if charge_jacobian is not None and charge_jacobian_batch_size < 1:
        raise ValueError("charge Jacobian batch size must be positive")
    if (current_jacobian or lam_worst_group) and (amp or init_from or split_mode != "combo"):
        raise ValueError("J/W require from-scratch, AMP-off training with frozen combo splits")

    device = torch.device(device_str)
    print(f"DirectNet on {device}; tech codes={num_tech_codes}, "
          f"p_unknown={p_unknown}")
    if exclude_techs:
        print(f"  Excluding techs: {exclude_techs}")

    dataset_provenance = _full_terminal_dataset_provenance(data_path)
    normalization_provenance = None
    if normalization_from is not None:
        norm_source = Path(normalization_from)
        if not norm_source.name.endswith("_norm.npz"):
            raise ValueError("normalization_from must name a complete control bundle's _norm.npz")
        norm_marker = norm_source.with_name(norm_source.name[:-9] + "_best.pt.complete")
        marker = json.loads(norm_marker.read_text())
        checkpoint = norm_source.with_name(norm_source.name[:-9] + "_best.pt")
        if (not isinstance(marker, dict) or marker.get("normalization") != norm_source.name
                or marker.get("normalization_sha256") != _sha256_file(norm_source)):
            raise ValueError("frozen control normalization checksum mismatch")
        if (marker.get("checkpoint") != checkpoint.name or not checkpoint.is_file()
                or marker.get("checkpoint_sha256") != _sha256_file(checkpoint)):
            raise ValueError("frozen normalization requires a complete checksum-valid control checkpoint")
        control_dataset = marker.get("dataset_sha256")
        if not isinstance(control_dataset, str) or re.fullmatch(r"[0-9a-f]{64}", control_dataset) is None:
            raise ValueError("frozen control dataset checksum is missing or invalid")
        with np.load(data_path, allow_pickle=False) as data:
            allowed_parent = (str(data["meta_parent_dataset_sha256"])
                              if "meta_parent_dataset_sha256" in data.files else None)
        if control_dataset not in (dataset_provenance["dataset_sha256"], allowed_parent):
            raise ValueError("frozen normalization control belongs to a different dataset")
        normalization_provenance = {"path": str(norm_source.resolve()),
                                    "sha256": _sha256_file(norm_source),
                                    "control_marker_sha256": _sha256_file(norm_marker)}
    train_ds, val_ds, test_ds, normalizer = load_and_split_bsimar(
        data_path, device_type=device_type,
        train_ratio=config.train_ratio, val_ratio=config.val_ratio,
        exclude_techs=exclude_techs,
        norm_mode=_NORM_MODE, max_rows=max_rows,
        tech_scope=tech_scope,
        split_mode=split_mode,
        training_overlay_classes=training_overlay_classes,
        id_asinh_scale=id_asinh_scale,
        normalization_from=normalization_from,
        current_basis=current_basis,
    )
    _assert_codes_in_vocab(
        (train_ds, val_ds, test_ds), num_tech_codes, tech_scope)
    in_dim = train_ds.inputs.shape[1]
    out_dim = train_ds.outputs.shape[1]
    # Place UNKNOWN at the last slot of whatever vocab we have. Universal
    # vocab=18 keeps unknown=17 (existing convention); per-tech vocab=5
    # (TSMC5) → unknown=4 / vocab=4 (TSMC7) → unknown=3. Without this,
    # `p_unknown` training-time dropout would write code 17 into a 5-row
    # embedding and trigger a CUDA assert.
    if current_basis == "kcl_split":
        # Main network identical to the default DirectNet; i_s from its own MLP.
        model = DirectNetSplit(
            input_dim=in_dim, hidden_dim=config.trunk_hidden,
            n_layers=config.trunk_layers + 1,
            num_tech_codes=num_tech_codes,
            tech_embed_dim=32, tech_embed_dropout=p_unknown,
            unknown_code_id=num_tech_codes - 1,
            source_hidden_dim=config.trunk_hidden // 2,
        ).to(device)
        run_metadata_source = {"source_hidden_dim": config.trunk_hidden // 2,
                               "source_seed": 20261004}
    else:
        model = DirectNet(
            input_dim=in_dim, hidden_dim=config.trunk_hidden,
            n_layers=config.trunk_layers + 1, output_dim=out_dim,
            num_tech_codes=num_tech_codes,
            tech_embed_dim=32, tech_embed_dropout=p_unknown,
            unknown_code_id=num_tech_codes - 1,
        ).to(device)
        run_metadata_source = None
    print(f"  Params: {model.count_parameters():,}")

    if init_from is not None:
        init_path = Path(init_from)
        if not init_path.suffix:
            init_path = CHECKPOINT_DIR / f"{init_from}_best.pt"
        if not init_path.exists():
            raise FileNotFoundError(
                f"init_from checkpoint not found: {init_path}")
        init_state = torch.load(str(init_path), weights_only=True,
                                map_location=device)
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"init_from architecture mismatch for {init_path.name}: "
                f"missing={list(missing)} unexpected={list(unexpected)}")
        print(f"  Warm-started from {init_path.name}")

    run_metadata = {"config": asdict(config), "tech_scope": tech_scope,
                    "class_weights": class_weights, "init_from": init_from,
                    "p_unknown": p_unknown, "split_mode": split_mode,
                    "id_asinh_scale": id_asinh_scale,
                    "normalization_rule": ("asinh-fixed-id-v1" if id_asinh_scale is not None
                                           else "asinh-geomean-v1")}
    if current_basis != "drain":
        run_metadata["current_basis"] = current_basis
    if run_metadata_source is not None:
        run_metadata["source_network"] = run_metadata_source
    if subthresh:
        run_metadata["subthresh"] = {
            "coefficient": lam_subthresh, "s2": subthresh_s2, "upper": subthresh_upper,
            "floor": subthresh_floor, "off_floor": subthresh_off_floor,
            "ceiling_k": subthresh_ceiling_k, "ceiling_w": subthresh_ceiling_w,
        }
    if normalization_provenance is not None:
        run_metadata["normalization_from"] = normalization_provenance
        run_metadata["normalization_rule"] = "frozen-control-v1"
    jacobian_objective = None
    if current_jacobian is not None:
        from neural_network.data.current_jacobian import load_current_jacobian
        from neural_network.losses.current_jacobian import CurrentJacobianLoss, SparseJacobianObjective

        labels = load_current_jacobian(Path(current_jacobian), Path(data_path))
        target, mask = labels.aligned(train_ds.row_ids, partition=0)
        if not np.any(mask):
            raise ValueError("no supervised Jacobian rows in the training partition")
        run_metadata["current_jacobian"] = {
            "path": str(Path(current_jacobian).resolve()),
            "sha256": _sha256_file(Path(current_jacobian)),
            "completion_marker_sha256": _sha256_file(Path(current_jacobian + ".complete")),
            "coefficient": lam_current_jacobian, "batch_size": jacobian_batch_size,
            "loss_cap": jacobian_loss_cap, "training_rows": int(mask.sum()),
            "derivative_forward": "eval-mode-physical-asinh-source-relative",
        }
        if jacobian_space != "physical":
            run_metadata["current_jacobian"].update(
                space=jacobian_space, id_floor=1e-12, strong_floor=1e-6, strong_boost=4.0)
        if jacobian_exclude_origin:
            # E1b: S10's data had no drain-origin overlay, where normalized
            # slope targets reach several hundred; supervise |Vds| > 5 mV only.
            # Training rows have Vs = 0, so Vds is the de-normalized drain input.
            stats = normalizer.stats
            vds = train_ds.inputs[:, 0].double().numpy() * stats.input_std[0] + stats.input_mean[0]
            mask = mask & (np.abs(vds) > 0.005)
            run_metadata["current_jacobian"].update(exclude_abs_vds_at_most=0.005,
                                                    training_rows=int(mask.sum()))
        if lam_current_jacobian:
            # Fixed local permutation balances the cyclic derivative stream and
            # consumes neither the model nor value-loader random generator.
            selected = np.flatnonzero(mask)
            selected = np.random.default_rng(42).permutation(selected)
            if jacobian_space == "normalized-id":
                from neural_network.losses.current_jacobian import IdSobolevLoss
                criterion = IdSobolevLoss(normalizer.stats)
                reference = torch.as_tensor(
                    np.asarray(train_ds.raw_outputs)[selected, 0], dtype=torch.float64, device=device)
            else:
                criterion = CurrentJacobianLoss(normalizer.stats, labels.scales, jacobian_loss_cap)
                reference = None
            jacobian_objective = SparseJacobianObjective(
                train_ds.inputs[selected].to(device), train_ds.tech_codes[selected].to(device),
                torch.as_tensor(target[selected], dtype=torch.float64, device=device),
                criterion.to(device), lam_current_jacobian, jacobian_batch_size, reference,
            )
    if charge_jacobian is not None:
        from neural_network.data.charge_jacobian import load_charge_jacobian
        from neural_network.losses.current_jacobian import ChargeSobolevLoss, SparseJacobianObjective

        charges = load_charge_jacobian(Path(charge_jacobian), Path(data_path))
        target, mask = charges.aligned(train_ds.row_ids, partition=0)
        if not np.any(mask):
            raise ValueError("no supervised charge-Jacobian rows in the training partition")
        run_metadata["charge_jacobian"] = {
            "path": str(Path(charge_jacobian).resolve()),
            "sha256": _sha256_file(Path(charge_jacobian)),
            "completion_marker_sha256": _sha256_file(Path(charge_jacobian + ".complete")),
            "coefficient": lam_charge_jacobian, "batch_size": charge_jacobian_batch_size,
            "training_rows": int(mask.sum()), "space": "normalized", "cap_floor": 1e-19,
        }
        if lam_charge_jacobian:
            selected = np.random.default_rng(42).permutation(np.flatnonzero(mask))
            jacobian_objective = SparseJacobianObjective(
                train_ds.inputs[selected].to(device), train_ds.tech_codes[selected].to(device),
                torch.as_tensor(target[selected], dtype=torch.float64, device=device),
                ChargeSobolevLoss(normalizer.stats).to(device),
                lam_charge_jacobian, charge_jacobian_batch_size,
            )
    worst_loss, worst_ids = None, None
    if lam_worst_group:
        from neural_network.data.worst_group import prepare_worst_group
        from neural_network.losses.worst_group import WorstGroupLoss

        if worst_group_floors is None:
            raise ValueError("W requires explicitly registered six-surface objective floors")
        specification, worst_ids = prepare_worst_group(
            data_path, train_ds.row_ids, device_type,
            floors=np.asarray(worst_group_floors), min_count=worst_group_min_count,
        )
        worst_loss = WorstGroupLoss(normalizer.stats, specification,
                                    weight_cap=worst_group_weight_cap).to(device)
        run_metadata["worst_group"] = {
            "coefficient": lam_worst_group, "weight_cap": worst_group_weight_cap,
            "specification": specification.to_dict(),
        }
    trained = _train_loop(
        model=model, is_transformer=False,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        normalizer=normalizer,
        epochs=config.max_epochs, batch_size=config.batch_size,
        lr=config.lr, weight_decay=config.weight_decay,
        patience=config.patience, save_prefix=save_prefix,
        device=device, overwrite=overwrite,
        class_weights=class_weights,
        swa_mode=swa_mode, ema_decay=ema_decay,
        amp=amp,
        run_metadata=run_metadata,
        cosine_epochs=cosine_epochs,
        save_epoch_snapshots=save_epoch_snapshots,
        jacobian_objective=jacobian_objective,
        worst_group_loss=worst_loss, worst_group_ids=worst_ids,
        worst_group_coefficient=lam_worst_group,
        steps_per_epoch=steps_per_epoch,
        masked_targets=masked_targets,
        subthresh=subthresh, lam_subthresh=lam_subthresh,
        subthresh_s2=subthresh_s2, subthresh_upper=subthresh_upper,
        subthresh_floor=subthresh_floor, subthresh_off_floor=subthresh_off_floor,
        subthresh_ceiling_k=subthresh_ceiling_k, subthresh_ceiling_w=subthresh_ceiling_w,
        lds_mode=lds_mode,
    )
    checkpoint_path = CHECKPOINT_DIR / f"{save_prefix}_best.pt"
    norm_path = CHECKPOINT_DIR / f"{save_prefix}_norm.npz"
    marker_path = checkpoint_path.with_suffix(".pt.complete")
    marker_path.write_text(json.dumps({
        "family": "directnet-full",
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "normalization": norm_path.name,
        "normalization_sha256": _sha256_file(norm_path),
        "output_columns": list(CURRENT_BASIS_COLUMN_ORDERS[current_basis]),
        **dataset_provenance,
        "training": run_metadata,
    }, sort_keys=True, indent=2) + "\n")
    return trained


def train_transformer(
    data_path: str,
    save_prefix: str = "refac_tff_medium_nmos",
    device_type: str = "nmos",
    config: TransformerConfig = TransformerConfig(),
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    patience: Optional[int] = None,
    lr: Optional[float] = None,
    device_str: str = "cpu",
    overwrite: bool = False,
    exclude_techs: Optional[Set[str]] = None,
    num_tech_codes: int = NUM_TSMC_CODES_WITH_UNKNOWN,
    p_unknown: float = 0.1,
    max_rows: Optional[int] = None,
    tech_scope: str = "universal",
    swa_mode: str = "none",
    ema_decay: float = 0.999,
    class_weights: Optional[Dict[str, float]] = None,
    subthresh: bool = False,
    lam_subthresh: float = 0.05,
    subthresh_s2: float = 1e-9,
    subthresh_upper: float = 1e-6,
    subthresh_floor: float = 1e-12,
    subthresh_off_floor: float = 1e-10,
    subthresh_ceiling_k: float = 1.0,
    subthresh_ceiling_w: float = 1.0,
    init_from: Optional[str] = None,
    amp: bool = False,
    split_mode: str = "combo",
    training_overlay_classes: Optional[Set[str]] = None,
    full_terminal_ar_target_dim: Optional[int] = None,
    autoregressive_training: bool = False,
    id_asinh_scale: Optional[float] = None,
    cosine_epochs: Optional[int] = None,
    save_epoch_snapshots: bool = False,
) -> Tuple[nn.Module, _NormalizerBase]:
    """Train a six-surface BSIM-AR-Full checkpoint bundle."""
    from neural_network.models.transformer import TransformerEncoderModel

    if id_asinh_scale is not None and init_from is not None:
        raise ValueError("a changed current transform must train from scratch")

    epochs = epochs if epochs is not None else config.max_epochs
    batch_size = batch_size if batch_size is not None else config.batch_size
    patience = patience if patience is not None else config.patience
    lr = lr if lr is not None else config.lr

    device = torch.device(device_str)
    print(f"BSIMAR Transformer on {device}; tech codes={num_tech_codes}, "
          f"p_unknown={p_unknown}")
    if exclude_techs:
        print(f"  Excluding techs: {exclude_techs}")

    dataset_provenance = _full_terminal_dataset_provenance(data_path)
    ar_target_dim = (
        len(BSIMAR_FULL_TERMINAL_COLUMN_ORDER)
        if full_terminal_ar_target_dim is None
        else int(full_terminal_ar_target_dim)
    )
    if ar_target_dim not in (3, 6):
        raise ValueError(
            "BSIM-AR-Full supports 3 or 6 autoregressive targets, got "
            f"{ar_target_dim}"
        )
    target_columns = list(BSIMAR_FULL_TERMINAL_COLUMN_ORDER)

    train_ds, val_ds, test_ds, normalizer = load_and_split_bsimar(
        data_path, device_type=device_type,
        exclude_techs=exclude_techs,
        norm_mode=_NORM_MODE, max_rows=max_rows,
        tech_scope=tech_scope,
        split_mode=split_mode,
        training_overlay_classes=training_overlay_classes,
        id_asinh_scale=id_asinh_scale,
    )
    _assert_codes_in_vocab(
        (train_ds, val_ds, test_ds), num_tech_codes, tech_scope)
    in_dim = train_ds.inputs.shape[1]
    out_dim = train_ds.outputs.shape[1]

    model = TransformerEncoderModel(
        input_dim=in_dim, target_dim=out_dim,
        d_model=config.d_model, nhead=config.nhead,
        num_layers=config.num_layers,
        dim_feedforward=config.dim_feedforward,
        dropout=config.dropout,
        num_tech_codes=num_tech_codes,
        tech_embed_dropout=p_unknown,
        # Rule 16: UNKNOWN at the tail of the (possibly local) vocab.
        unknown_code_id=num_tech_codes - 1,
        ar_target_dim=ar_target_dim,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}")

    if init_from is not None:
        init_path = Path(init_from)
        if not init_path.suffix:
            init_path = CHECKPOINT_DIR / f"{init_from}_best.pt"
        if not init_path.exists():
            raise FileNotFoundError(
                f"init_from checkpoint not found: {init_path}")
        init_state = torch.load(str(init_path), weights_only=True,
                                map_location=device)
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"init_from architecture mismatch for {init_path.name}: "
                f"missing={list(missing)} unexpected={list(unexpected)}")
        print(f"  Warm-started from {init_path.name}")

    arch_config = {
        "input_dim": in_dim, "target_dim": out_dim,
        "d_model": config.d_model, "nhead": config.nhead,
        "num_layers": config.num_layers,
        "dim_feedforward": config.dim_feedforward,
        "dropout": config.dropout,
        "num_tech_codes": num_tech_codes,
    }
    arch_config.update({
        "ar_target_dim": ar_target_dim,
        "output_contract": FULL_TERMINAL_OUTPUT_CONTRACT,
        "target_columns": target_columns,
        "training_mode": (
            "autoregressive" if autoregressive_training
            else "teacher-forced"
        ),
        "validation_mode": "autoregressive",
    })
    run_metadata = {"config": {**asdict(config), "max_epochs": epochs,
                               "batch_size": batch_size, "patience": patience, "lr": lr},
                    "tech_scope": tech_scope, "class_weights": class_weights,
                    "init_from": init_from, "p_unknown": p_unknown,
                    "split_mode": split_mode, "subthresh": subthresh,
                    "lam_subthresh": lam_subthresh,
                    "autoregressive_training": autoregressive_training,
                    "id_asinh_scale": id_asinh_scale,
                    "normalization_rule": ("asinh-fixed-id-v1" if id_asinh_scale is not None
                                           else "asinh-geomean-v1")}
    trained = _train_loop(
        model=model, is_transformer=True,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds,
        normalizer=normalizer,
        epochs=epochs, batch_size=batch_size,
        lr=lr, weight_decay=config.weight_decay,
        patience=patience, save_prefix=save_prefix,
        device=device, overwrite=overwrite,
        arch_config=arch_config,
        class_weights=class_weights,
        swa_mode=swa_mode, ema_decay=ema_decay,
        subthresh=subthresh, lam_subthresh=lam_subthresh,
        subthresh_s2=subthresh_s2, subthresh_upper=subthresh_upper,
        subthresh_floor=subthresh_floor,
        subthresh_off_floor=subthresh_off_floor,
        subthresh_ceiling_k=subthresh_ceiling_k,
        subthresh_ceiling_w=subthresh_ceiling_w,
        amp=amp,
        autoregressive_validation=True,
        autoregressive_training=autoregressive_training,
        run_metadata=run_metadata,
        cosine_epochs=cosine_epochs,
        save_epoch_snapshots=save_epoch_snapshots,
    )
    checkpoint_path = CHECKPOINT_DIR / f"{save_prefix}_best.pt"
    norm_path = CHECKPOINT_DIR / f"{save_prefix}_norm.npz"
    config_path = CHECKPOINT_DIR / f"{save_prefix}_config.npz"
    marker_path = checkpoint_path.with_suffix(".pt.complete")
    marker_path.write_text(json.dumps({
        "family": "bsimar-full",
        "training": run_metadata,
        "checkpoint": checkpoint_path.name,
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "normalization": norm_path.name,
        "normalization_sha256": _sha256_file(norm_path),
        "configuration": config_path.name,
        "configuration_sha256": _sha256_file(config_path),
        "output_columns": list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
        "target_columns": target_columns,
        "ar_target_dim": ar_target_dim,
        "training_mode": (
            "autoregressive" if autoregressive_training
            else "teacher-forced"
        ),
        **dataset_provenance,
    }, sort_keys=True, indent=2) + "\n")
    return trained
