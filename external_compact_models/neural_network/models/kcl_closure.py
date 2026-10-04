"""Magnitude-weighted KCL closure for four independently learned terminal currents.

A fixed derived terminal absorbs the summed error of the other three heads:
the drain basis corrupts the hot source current, the source basis the drain
conductance. Here all four currents are learned, and the KCL residual
``r = sum_k I_k`` is removed by weighted least squares::

    I'_k = I_k - (w_k / W) r,   W = sum_k w_k,
    w_k = sigma_k**2 * (s_k**2 + I_k**2).

``w_k`` is the variance of a head's physical error for a unit normalized
error: the inverse asinh transform maps it to ``sigma_k * sqrt(s_k**2 + I_k**2)``
amperes. Small terminals therefore keep their own head error while large ones
absorb the residual. Every head sees the same source-relative inputs, so the
projection preserves translation invariance; its Jacobian, including the
weight derivatives, is exact, and both values and Jacobian rows sum to zero.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


def kcl_project(
    values: torch.Tensor,
    jacobian: Optional[torch.Tensor],
    output_std: torch.Tensor,
    asinh_scale: torch.Tensor,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Project four terminal currents (D, G, S, B) onto KCL.

    ``values`` is ``(N, 4)`` in amperes; ``jacobian`` is ``(N, 4, 4)`` with
    row ``k`` the derivative of ``values[:, k]`` with respect to (Vd, Vg, Vs,
    Vb); ``output_std`` and ``asinh_scale`` are the four heads' persisted
    asinh-space standard deviations and scales, in the same terminal order.
    """
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("KCL closure needs (N, 4) terminal currents")
    variance = output_std.to(values) ** 2
    scale = asinh_scale.to(values)
    weights = variance * (scale * scale + values * values)
    total = weights.sum(dim=1, keepdim=True)
    share = weights / total
    residual = values.sum(dim=1, keepdim=True)
    projected = values - share * residual
    if jacobian is None:
        return projected, None
    if jacobian.shape != (values.shape[0], 4, 4):
        raise ValueError("KCL closure needs an (N, 4, 4) terminal Jacobian")
    d_residual = jacobian.sum(dim=1, keepdim=True)                  # (N, 1, 4)
    d_weights = 2.0 * (variance * values)[:, :, None] * jacobian    # (N, 4, 4)
    d_total = d_weights.sum(dim=1, keepdim=True)                    # (N, 1, 4)
    d_share = (d_weights * total[:, :, None]
               - weights[:, :, None] * d_total) / (total[:, :, None] ** 2)
    projected_jacobian = (jacobian - share[:, :, None] * d_residual
                          - residual[:, :, None] * d_share)
    return projected, projected_jacobian


__all__ = ["kcl_project"]
