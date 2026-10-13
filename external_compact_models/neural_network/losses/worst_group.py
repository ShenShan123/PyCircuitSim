"""Bounded group amplification for physical six-surface value errors."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER
from neural_network.data.normalize import NormStats
from neural_network.data.worst_group import WorstGroupSpec


class WorstGroupLoss(nn.Module):
    """Add a physical value penalty with capped hard-group amplification.

    Each present eligible group contributes its mean absolute physical error
    divided by a frozen training scale. Its detached amplification is its
    error divided by the mean present-group error, bounded to [1, weight_cap].
    The arithmetic mean of these weighted errors is the penalty. Detaching
    weights prevents reducing another group's error from being discouraged.
    The trainer owns the outer coefficient and retains its base value loss.

    When the specification records training-label bounds, each prediction is
    clamped to its surface's label range before the physical map. Inside the
    range the objective is unchanged; outside it W contributes no gradient,
    which removes the ``cosh(inner)`` growth of an asinh output that has left
    the data range (BSIM-AR TSMC5 PMOS: gate-current inner 111 against labels
    within +-22.7 overflowed the backward pass).

    This is minibatch group-robust weighting, not an exact full-dataset
    maximum or a guarantee of better held-out accuracy. Minimum counts are
    frozen globally; there is no minimum minibatch count or resampling.
    """

    def __init__(
        self,
        norm_stats: NormStats,
        spec: WorstGroupSpec,
        weight_cap: float = 4.0,
    ) -> None:
        super().__init__()
        if not np.isfinite(weight_cap) or weight_cap < 1:
            raise ValueError("worst-group weight cap must be finite and at least one")
        columns = list(norm_stats.output_columns or FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
        if len(columns) != 6 or set(columns) != set(FULL_TERMINAL_OUTPUT_COLUMN_ORDER):
            raise ValueError("worst-group loss requires all six physical surfaces")
        if norm_stats.mode not in {"zscore", "asinh"}:
            raise ValueError("worst-group loss requires zscore or asinh normalization")
        self.mode = norm_stats.mode
        self.weight_cap = float(weight_cap)
        self.register_buffer("canonical_indices", torch.tensor(
            [columns.index(name) for name in FULL_TERMINAL_OUTPUT_COLUMN_ORDER],
            dtype=torch.long,
        ))
        for name, values in (("output_mean", norm_stats.output_mean),
                             ("output_std", norm_stats.output_std)):
            array = np.asarray(values, dtype=np.float64)
            if array.shape != (6,) or not np.isfinite(array).all():
                raise ValueError(f"invalid worst-group normalization {name}")
            if name == "output_std" and np.any(array <= 0):
                raise ValueError("worst-group output standard deviations must be positive")
            self.register_buffer(name, torch.tensor(array, dtype=torch.float64))
        if self.mode == "asinh":
            scale = np.asarray(norm_stats.asinh_scale, dtype=np.float64)
            if scale.shape != (6,) or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("worst-group asinh scales must be finite and positive")
            self.register_buffer("asinh_scale", torch.tensor(scale, dtype=torch.float64))
            scale_inner = scale
        scale = np.asarray(spec.scales, dtype=np.float64)
        counts = np.asarray(spec.counts)
        if (scale.shape != (len(spec.keys),) or len(scale) == 0
                or counts.shape != scale.shape or not np.isfinite(scale).all()
                or np.any(scale <= 0)):
            raise ValueError("invalid frozen worst-group scales or counts")
        self.register_buffer("group_scales", torch.tensor(scale, dtype=torch.float64))
        self.register_buffer("eligible_groups", torch.tensor(counts >= spec.min_count))
        self.bounded = "label_bounds" in spec.metadata
        if self.bounded:
            bounds = np.asarray(spec.metadata["label_bounds"], dtype=np.float64)
            if bounds.shape != (2, 6) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
                raise ValueError("worst-group label bounds must be finite (2, 6) [min, max] rows")
            # Canonical label bounds -> this model's column order and inner space.
            bounds = bounds[:, [FULL_TERMINAL_OUTPUT_COLUMN_ORDER.index(name) for name in columns]]
            if self.mode == "asinh":
                bounds = np.arcsinh(bounds / scale_inner)
            self.register_buffer("inner_bounds", torch.tensor(bounds, dtype=torch.float64))

    def forward(
        self,
        pred_norm: torch.Tensor,
        raw_target: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Read raw targets and IDs in canonical order, predictions in model order."""
        if (pred_norm.ndim != 2 or pred_norm.shape[1] != 6
                or raw_target.shape != pred_norm.shape or group_ids.shape != pred_norm.shape):
            raise ValueError("worst-group predictions, raw labels and group IDs must have shape (N, 6)")
        if raw_target.dtype != torch.float64:
            raise ValueError("worst-group references must preserve raw float64 labels")
        if group_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("worst-group IDs must be integer tensors")
        if not torch.isfinite(pred_norm).all() or not torch.isfinite(raw_target).all():
            raise ValueError("worst-group predictions and raw labels must be finite")
        if torch.any(group_ids < -1) or torch.any(group_ids >= len(self.group_scales)):
            raise ValueError("worst-group IDs are outside the frozen specification")
        ids = group_ids.reshape(-1).long()
        valid = ids >= 0
        if not torch.any(valid):
            return pred_norm.sum() * 0.0
        ids = ids[valid]
        if not torch.all(self.eligible_groups[ids]):
            raise ValueError("sparse worst-group IDs must be excluded with -1")
        inner = pred_norm.double() * self.output_std + self.output_mean
        if self.bounded:
            inner = torch.clamp(inner, self.inner_bounds[0], self.inner_bounds[1])
        physical = self.asinh_scale * torch.sinh(inner) if self.mode == "asinh" else inner
        if not torch.isfinite(physical).all():
            raise ValueError("worst-group physical prediction overflow")
        physical = physical[:, self.canonical_indices]
        errors = (physical - raw_target).abs().reshape(-1)[valid] / self.group_scales[ids]
        sums = torch.zeros_like(self.group_scales).scatter_add(0, ids, errors)
        counts = torch.zeros_like(self.group_scales).scatter_add(0, ids, torch.ones_like(errors))
        means = sums[counts > 0] / counts[counts > 0]
        average = means.detach().mean()
        denominator = average.clamp_min(torch.finfo(average.dtype).tiny)
        weights = (means.detach() / denominator).clamp(1.0, self.weight_cap)
        return (weights * means).mean()
