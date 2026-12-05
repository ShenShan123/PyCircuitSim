"""G: bounded relative output-conductance loss on amplifier-band rows.

Open-loop amplifier AC error comes from saturation gds at sub-uA to uA bias
(docs/accuracy/2026-12-04-amplifier-ac-attribution.md). A physical-unit
Jacobian loss ignores those rows (gds ~1e-7 S), so this loss scores the
relative gds error on band rows only.

The autograd slope maps to A/V through the **label** current:
``gds = dy/dx_vd * out_std * sqrt(s^2 + I_label^2) / in_std_vd``. The runtime
stamp uses the predicted current in the same factor, so the two agree when the
value is exact. Mapping through the label keeps the factor finite (it cannot
overflow like the predicted-current J loss) and constant (the network cannot
shrink its own error by moving the current, as it could in E1).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER
from neural_network.data.normalize import NormStats

#: Label gm/gds at or above this marks a saturated row; the band screen uses
#: the same threshold.
SATURATION_MIN_GAIN = 5.0
_DRAIN_INPUT = 0


def saturated(label_jacobian: np.ndarray) -> np.ndarray:
    """Rows whose label |gm| >= SATURATION_MIN_GAIN * |gds| (D/G/S/B order)."""
    gm, gds = label_jacobian[:, 0, 1], label_jacobian[:, 0, 0]
    return (np.abs(gm) >= SATURATION_MIN_GAIN * np.abs(gds)) & (gds != 0)


class BandGdsLoss(nn.Module):
    """Smoothly capped |gds_pred - gds_label| / |gds_label| on band rows."""

    def __init__(self, stats: NormStats, cap: float) -> None:
        super().__init__()
        columns = list(stats.output_columns or FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
        if (stats.mode != "asinh" or stats.asinh_scale is None
                or columns != list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)):
            raise ValueError("band gds loss requires canonical six-surface asinh stats")
        if not np.isfinite(cap) or cap <= 0:
            raise ValueError("band gds cap must be finite and positive")
        self.cap = float(cap)
        drain = columns.index("i_d")
        for name, value in (("input_std", stats.input_std[_DRAIN_INPUT]),
                            ("output_std", stats.output_std[drain]),
                            ("asinh_scale", stats.asinh_scale[drain])):
            value = float(value)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"band gds loss needs a finite positive {name}")
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))
        self.drain = drain

    def gds(self, prediction: torch.Tensor, inputs: torch.Tensor,
            label_current: torch.Tensor, *, create_graph: bool = True) -> torch.Tensor:
        """Predicted dI_d/dV_d in A/V, mapped through the label current."""
        slope = torch.autograd.grad(prediction[:, self.drain].sum(), inputs,
                                    create_graph=create_graph)[0][:, _DRAIN_INPUT]
        factor = torch.hypot(self.asinh_scale, label_current.double())
        return slope.double() * self.output_std * factor / self.input_std

    def forward(self, prediction: torch.Tensor, inputs: torch.Tensor,
                label_current: torch.Tensor, label_gds: torch.Tensor) -> torch.Tensor:
        error = ((self.gds(prediction, inputs, label_current) - label_gds) / label_gds).abs()
        loss = (self.cap * error / (self.cap + error)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite band gds loss")
        return loss


class BandGdsObjective:
    """Cycle band rows in a fixed order, in eval mode, consuming no RNG.

    The value loader's shuffles and embedding dropout therefore see the same
    random stream with or without G, so a paired fine-tune stays paired.
    """

    def __init__(self, inputs: torch.Tensor, codes: torch.Tensor,
                 label_current: torch.Tensor, label_gds: torch.Tensor,
                 criterion: BandGdsLoss, coefficient: float, batch_size: int,
                 order_seed: int) -> None:
        count = len(inputs)
        if not count or any(len(t) != count for t in (codes, label_current, label_gds)):
            raise ValueError("band gds supervision requires aligned nonempty rows")
        if not np.isfinite(coefficient) or coefficient <= 0 or batch_size < 1:
            raise ValueError("band gds coefficient and batch size must be positive")
        order = torch.as_tensor(np.random.default_rng(order_seed).permutation(count),
                                device=inputs.device)
        self.inputs, self.codes = inputs[order], codes[order]
        self.label_current, self.label_gds = label_current[order], label_gds[order]
        self.criterion = criterion
        self.coefficient, self.batch_size = float(coefficient), int(batch_size)
        self.offset = 0

    def __call__(self, model: nn.Module) -> torch.Tensor:
        index = (torch.arange(self.batch_size, device=self.inputs.device)
                 + self.offset) % len(self.inputs)
        self.offset = (self.offset + self.batch_size) % len(self.inputs)
        inputs = self.inputs[index].detach().requires_grad_(True)
        training = model.training
        try:
            model.eval()
            prediction = model(inputs, tech_codes=self.codes[index])
            return self.coefficient * self.criterion(
                prediction, inputs, self.label_current[index], self.label_gds[index])
        finally:
            model.train(training)
