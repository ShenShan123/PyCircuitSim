"""Physical, source-relative current derivatives for the opt-in J experiment."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from neural_network.data.contracts import (
    FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
    KCL_CLOSURE_OUTPUT_COLUMN_ORDER,
    SOURCE_BASIS_OUTPUT_COLUMN_ORDER,
)
from neural_network.data.normalize import NormStats
from neural_network.models.kcl_closure import kcl_project


class CurrentJacobianLoss(nn.Module):
    """Compare autograd terminal matrices in A/V, ordered D/G/S/B.

    Derivatives pass through the predicted inverse asinh transform. The source
    row and column follow closure, matching the runtime's source-relative
    frame; the unused absolute source input is never treated as a fourth bias.
    """

    def __init__(self, stats: NormStats, scales: np.ndarray, cap: float = 10.0) -> None:
        super().__init__()
        columns = list(stats.output_columns or FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
        if (stats.mode != "asinh" or stats.asinh_scale is None
                or columns not in (list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
                                   list(SOURCE_BASIS_OUTPUT_COLUMN_ORDER),
                                   list(KCL_CLOSURE_OUTPUT_COLUMN_ORDER))):
            raise ValueError("current Jacobian loss requires canonical six-surface asinh stats")
        # Column 0 is the drain (default) or, in the source basis, the source.
        # The kcl basis learns four currents (D, G, B, S heads) and projects them.
        self.source_basis = columns[0] == "i_s"
        self.kcl_projection = columns == list(KCL_CLOSURE_OUTPUT_COLUMN_ORDER)
        self.outputs = len(columns)
        currents = 4 if self.kcl_projection else 3
        scales = np.asarray(scales, dtype=np.float64)
        if scales.shape != (4, 4) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Jacobian scales must be finite positive 4x4 A/V values")
        if not np.isfinite(cap) or cap <= 0:
            raise ValueError("Jacobian loss cap must be finite and positive")
        self.cap = float(cap)
        for name, value in (
            ("input_std", stats.input_std[:4]),
            ("output_std", stats.output_std[:currents]),
            ("output_mean", stats.output_mean[:currents]),
            ("asinh_scale", stats.asinh_scale[:currents]),
            ("scales", scales),
        ):
            array = np.asarray(value, dtype=np.float64)
            if not np.isfinite(array).all():
                raise ValueError(f"non-finite normalization: {name}")
            if name in ("input_std", "output_std", "asinh_scale") and (array <= 0).any():
                raise ValueError(f"non-positive normalization: {name}")
            self.register_buffer(name, torch.as_tensor(array.copy()))

    def matrix(
        self, prediction: torch.Tensor, inputs: torch.Tensor, *, create_graph: bool = True,
    ) -> torch.Tensor:
        """Return the full physical Jacobian of a row-independent model."""
        if prediction.ndim != 2 or prediction.shape[1] != self.outputs or inputs.shape[1] != 7:
            raise ValueError("expected the bundle's model outputs and seven normalized inputs")
        currents = len(self.output_std)
        physical = torch.sinh(prediction[:, :currents].double() * self.output_std + self.output_mean)
        physical = physical * self.asinh_scale
        # Squaring a finite inverse-transform current can overflow before the
        # bounded loss acts. Hypot evaluates the same factor without that square.
        factors = torch.hypot(self.asinh_scale, physical)
        independent = []
        for column in range(currents):
            gradient = torch.autograd.grad(
                prediction[:, column].sum(), inputs, create_graph=create_graph,
                retain_graph=True,
            )[0][:, :4].double()
            # Match the deployed float64 inverse chain; applying the physical
            # factor inside network backprop rounds it to the input dtype.
            # Factors still depend on predictions, preserving double backward.
            gradient = (gradient * self.output_std[column]
                        * factors[:, column, None] / self.input_std)
            drain, gate, bulk = gradient[:, 0], gradient[:, 1], gradient[:, 3]
            independent.append(torch.stack((drain, gate, -(drain + gate + bulk), bulk), dim=1))
        if self.kcl_projection:
            # Heads are (D, G, B, S); kcl_project takes terminal order (D, G, S, B).
            order = [0, 1, 3, 2]
            _, projected = kcl_project(
                physical[:, order], torch.stack([independent[k] for k in order], dim=1),
                self.output_std[order], self.asinh_scale[order])
            return projected
        first, gate, bulk = independent
        if self.source_basis:
            return torch.stack((-(first + gate + bulk), gate, first, bulk), dim=1)
        return torch.stack((first, gate, -(first + gate + bulk), bulk), dim=1)

    def forward(
        self, prediction: torch.Tensor, inputs: torch.Tensor, target: torch.Tensor,
    ) -> torch.Tensor:
        matrix = self.matrix(prediction, inputs)
        if target.shape != matrix.shape or not torch.isfinite(target).all():
            raise ValueError("current-Jacobian target is invalid")
        error = (matrix - target).abs() / self.scales
        if not torch.isfinite(error).all():
            raise FloatingPointError("non-finite physical current-Jacobian loss")
        # Smooth saturation bounds influence without a zero-gradient hard clip.
        return (self.cap * (error / (self.cap + error))).mean()


class SparseJacobianObjective:
    """Cycle frozen supervised rows without changing the value-loader RNG.

    A separate deterministic pass disables embedding dropout to differentiate
    the deployed function. No extra optimizer steps or value samples are added.
    """

    def __init__(
        self, inputs: torch.Tensor, codes: torch.Tensor, target: torch.Tensor,
        criterion: CurrentJacobianLoss, coefficient: float, batch_size: int,
    ) -> None:
        if len(inputs) == 0 or len(inputs) != len(codes) or len(inputs) != len(target):
            raise ValueError("Jacobian supervision requires aligned nonempty training rows")
        if not np.isfinite(coefficient) or coefficient <= 0 or batch_size < 1:
            raise ValueError("Jacobian coefficient and batch size must be positive")
        self.inputs, self.codes, self.target = inputs, codes, target
        self.criterion = criterion
        self.coefficient, self.batch_size = float(coefficient), int(batch_size)
        self.offset = 0

    def __call__(self, model: nn.Module) -> torch.Tensor:
        index = (torch.arange(self.batch_size, device=self.inputs.device) + self.offset) % len(self.inputs)
        self.offset = (self.offset + self.batch_size) % len(self.inputs)
        inputs = self.inputs[index].detach().requires_grad_(True)
        training = model.training
        try:
            model.eval()
            prediction = model(inputs, tech_codes=self.codes[index])
            return self.coefficient * self.criterion(prediction, inputs, self.target[index])
        finally:
            model.train(training)
