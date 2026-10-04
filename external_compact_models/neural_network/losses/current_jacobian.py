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


class _NormalizedSobolevLoss(nn.Module):
    """MAE between autograd and labelled slopes in normalized-asinh units.

    For a head ``k`` with asinh scale ``s`` and an input ``v``,
    ``d(y_k)/d(x_v) = (in_std_v / out_std_k) * dI/dV / sqrt(s² + I_pred²)``.
    The physical label is mapped into those units with the predicted
    chain-rule factor, as in the V6.4.7 S10 / V6.5.2 losses this ports.
    ``channels`` lists (head column, label row, label column, input column).
    The factor is evaluated in float64, like ``CurrentJacobianLoss``: in
    float32 ``sinh`` overflows once a prediction's inner value passes ~89,
    and ``hypot``'s gradient at an infinite current is NaN (captured E1b
    failure: inner 126 on one derivative row; float64 loss identical).
    """

    def __init__(self, stats: NormStats, channels: list[tuple[int, int, int, int]]) -> None:
        super().__init__()
        columns = list(stats.output_columns or FULL_TERMINAL_OUTPUT_COLUMN_ORDER)
        if (stats.mode != "asinh" or stats.asinh_scale is None
                or columns != list(FULL_TERMINAL_OUTPUT_COLUMN_ORDER)):
            raise ValueError("normalized Sobolev losses require drain-basis six-surface asinh stats")
        self.channels = channels
        for name, value in (("input_std", stats.input_std), ("output_std", stats.output_std),
                            ("output_mean", stats.output_mean), ("asinh_scale", stats.asinh_scale)):
            array = np.asarray(value, dtype=np.float64)
            if not np.isfinite(array).all():
                raise ValueError(f"non-finite normalization: {name}")
            self.register_buffer(name, torch.as_tensor(array.copy()))

    def _channel_errors(self, prediction: torch.Tensor, inputs: torch.Tensor,
                        target: torch.Tensor) -> list[torch.Tensor]:
        gradients: dict[int, torch.Tensor] = {}
        factors: dict[int, torch.Tensor] = {}
        errors = []
        for head, row, column, voltage in self.channels:
            if head not in gradients:
                gradients[head] = torch.autograd.grad(
                    prediction[:, head].sum(), inputs, create_graph=True, retain_graph=True)[0]
                scale = self.asinh_scale[head]
                physical = scale * torch.sinh(prediction[:, head].double() * self.output_std[head]
                                              + self.output_mean[head])
                factors[head] = torch.hypot(scale, physical)
            label = (target[:, row, column].double() * self.input_std[voltage]
                     / self.output_std[head] / factors[head])
            errors.append((gradients[head][:, voltage].double() - label).abs())
        return errors


class IdSobolevLoss(_NormalizedSobolevLoss):
    """S10 port: drain-current slopes against the current-Jacobian sidecar.

    Rows with ``|i_d| <= id_floor`` are masked (their slopes are solver
    noise); rows above ``strong_floor`` are weighted by ``strong_boost``.
    Labels are positive-leaving A/V in source-relative D/G/S/B order, the
    i_d column's own convention, so no sign map is needed.
    """

    def __init__(self, stats: NormStats, id_floor: float = 1e-12,
                 strong_floor: float = 1e-6, strong_boost: float = 4.0) -> None:
        # Drain row against Vd, Vg and Vb (inputs 0, 1, 3).
        super().__init__(stats, [(0, 0, 0, 0), (0, 0, 1, 1), (0, 0, 3, 3)])
        if not 0 < id_floor < strong_floor or strong_boost <= 0:
            raise ValueError("invalid id-Sobolev floors or boost")
        self.id_floor, self.strong_floor, self.strong_boost = id_floor, strong_floor, strong_boost

    def forward(self, prediction: torch.Tensor, inputs: torch.Tensor, target: torch.Tensor,
                reference: torch.Tensor) -> torch.Tensor:
        magnitude = reference.abs()
        weight = (magnitude > self.id_floor).double()
        weight = weight * torch.where(magnitude > self.strong_floor,
                                      torch.full_like(weight, self.strong_boost), torch.ones_like(weight))
        rows = (magnitude > self.id_floor).sum().clamp_min(1)
        errors = self._channel_errors(prediction, inputs, target)
        return torch.stack([(error * weight).sum() / rows for error in errors]).mean()


class ChargeSobolevLoss(_NormalizedSobolevLoss):
    """V6.5.2 port: qd/qg slopes against OSDI condensed capacitances.

    Labels are raw ``dq_row/dV_column`` in source-relative D/G/S/B order, the
    stored charges' own convention, so the old SPICE off-diagonal sign map
    does not apply. Entries at or below ``cap_floor`` are masked per channel.
    """

    def __init__(self, stats: NormStats, cap_floor: float = 1e-19) -> None:
        # (qd, qg) heads 3/4, label rows d/g, against Vd and Vg.
        super().__init__(stats, [(4, 1, 1, 1), (4, 1, 0, 0), (3, 0, 1, 1), (3, 0, 0, 0)])
        if cap_floor <= 0:
            raise ValueError("charge-Sobolev floor must be positive")
        self.cap_floor = cap_floor

    def forward(self, prediction: torch.Tensor, inputs: torch.Tensor, target: torch.Tensor,
                reference: torch.Tensor | None = None) -> torch.Tensor:
        del reference
        errors = self._channel_errors(prediction, inputs, target)
        terms = []
        for (_, row, column, _), error in zip(self.channels, errors):
            mask = (target[:, row, column].abs() > self.cap_floor).double()
            terms.append((error * mask).sum() / mask.sum().clamp_min(1))
        return torch.stack(terms).mean()


class SparseJacobianObjective:
    """Cycle frozen supervised rows without changing the value-loader RNG.

    A separate deterministic pass disables embedding dropout to differentiate
    the deployed function. No extra optimizer steps or value samples are added.
    ``reference`` carries per-row label-side values a criterion masks on.
    """

    def __init__(
        self, inputs: torch.Tensor, codes: torch.Tensor, target: torch.Tensor,
        criterion: nn.Module, coefficient: float, batch_size: int,
        reference: torch.Tensor | None = None,
    ) -> None:
        if len(inputs) == 0 or len(inputs) != len(codes) or len(inputs) != len(target):
            raise ValueError("Jacobian supervision requires aligned nonempty training rows")
        if reference is not None and len(reference) != len(inputs):
            raise ValueError("Jacobian reference values must align with the supervised rows")
        if not np.isfinite(coefficient) or coefficient <= 0 or batch_size < 1:
            raise ValueError("Jacobian coefficient and batch size must be positive")
        self.inputs, self.codes, self.target = inputs, codes, target
        self.reference = reference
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
            extra = () if self.reference is None else (self.reference[index],)
            return self.coefficient * self.criterion(prediction, inputs, self.target[index], *extra)
        finally:
            model.train(training)
