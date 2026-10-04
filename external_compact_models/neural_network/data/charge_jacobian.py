"""Checksum-bound OSDI charge derivatives on a current-Jacobian sidecar's rows.

The E4 charge-Sobolev re-try supervises autograd ``dq/dV`` with OSDI's
Schur-condensed capacitance matrix. Every label is checked when it is made
against a central difference of the same charges stored in the parent, and
that evidence is re-checked here before any training row is released.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np

from neural_network.data.current_jacobian import CurrentJacobianData, TERMINALS, load_current_jacobian
from neural_network.data.dataset import _sha256


CHARGE_JACOBIAN_CONTRACT = "charge-jacobian-dgsb-v1"


# OSDI's internal-node solve leaves ~1e-5 of a matrix's largest entry in tiny
# junction terms (hot, strongly-on TSMC12 PMOS d(qb)/d(Vs) ~ 6e-21 F against
# ~1e-15 F), so tiny entries are judged against the matrix scale.
MATRIX_RTOL = 1e-4


def charge_label_mismatch(labels: np.ndarray, differences: np.ndarray,
                          rtol: float, floor: float) -> np.ndarray:
    """Return a per-row flag for labels outside the finite-difference tolerance."""
    scale = np.max(np.abs(labels), axis=(1, 2), keepdims=True)
    excess = np.abs(labels - differences) > floor + rtol * np.abs(differences) + MATRIX_RTOL * scale
    return excess.reshape(len(labels), -1).any(axis=1)


def validate_charge_jacobians(values: np.ndarray, floor: float) -> None:
    """Charge conservation and translation invariance close rows and columns."""
    if values.ndim != 3 or values.shape[1:] != (4, 4) or not len(values):
        raise ValueError("charge Jacobians must have nonempty shape (N, 4, 4)")
    if values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("charge Jacobians must be finite float64 labels")
    tolerance = 1e-6 * np.max(np.abs(values), axis=(1, 2)) + 4 * floor
    for axis in (1, 2):
        if np.any(np.abs(values.sum(axis=axis)) > tolerance[:, None]):
            raise ValueError("charge Jacobian violates charge or source-frame closure")


def origin_ambiguous(vds: np.ndarray, step: float) -> np.ndarray:
    """Rows whose FD stencil reaches the source/drain symmetry point.

    At |Vds| <= step OSDI's condensed matrix and the stored charges disagree
    by ~0.2% even in the Vg column (TSMC5 PMOS, 398 K), so the derivative is
    not well defined there; these rows are neither checked nor supervised.
    """
    return np.abs(vds) <= step


def load_charge_jacobian(path: str | Path, dataset_path: str | Path) -> CurrentJacobianData:
    """Require clean provenance, the current sidecar's rows and FD agreement.

    Returns only the supervised rows (away from the Vds = 0 symmetry point).
    """
    path, parent = Path(path), Path(dataset_path)
    marker = json.loads(path.with_suffix(path.suffix + ".complete").read_text())
    if not isinstance(marker, dict) or marker.get("sidecar_sha256") != _sha256(path):
        raise ValueError("charge-Jacobian sidecar checksum mismatch")
    with np.load(path, allow_pickle=False) as source:
        rows, partition = source["row_ids"], source["partition"]
        jacobian, differences = source["jacobian"], source["finite_difference"]
        supervised = source["supervised"]
        metadata = json.loads(str(source["metadata_json"]))
    if (metadata.get("contract") != CHARGE_JACOBIAN_CONTRACT
            or metadata.get("terminal_order") != list(TERMINALS)
            or metadata.get("voltage_frame") != "source-relative" or metadata.get("units") != "C/V"):
        raise ValueError("unknown charge-Jacobian contract")
    if metadata.get("source_dirty") is not False or metadata.get("diagnostic") is not False:
        raise ValueError("diagnostic or dirty-source charge Jacobians cannot supervise training")
    if not re.fullmatch(r"[0-9a-f]{40}", str(metadata.get("source_commit", ""))):
        raise ValueError("charge-Jacobian evaluator provenance is incomplete")
    if metadata.get("parent_sha256") != _sha256(parent):
        raise ValueError("charge Jacobians belong to a different parent dataset")
    current_path = Path(str(metadata.get("current_jacobian", "")))
    if metadata.get("current_jacobian_sha256") != _sha256(current_path):
        raise ValueError("charge Jacobians name a changed current-Jacobian sidecar")
    current = load_current_jacobian(current_path, parent)
    if not (np.array_equal(rows, current.row_ids) and np.array_equal(partition, current.partition)):
        raise ValueError("charge Jacobians must reuse the current sidecar's rows and partitions")
    floor, rtol = float(metadata["capacitance_floor"]), float(metadata["fd_rtol"])
    step = float(metadata["fd_step_v"])
    if not np.isfinite([floor, rtol, step]).all() or floor <= 0 or not 0 < rtol < 1 or step <= 0:
        raise ValueError("invalid charge-derivative tolerances")
    with np.load(parent, allow_pickle=False) as source:
        parent_rows, inputs = source["row_ids"], source["inputs"]
        order = np.argsort(parent_rows)
        positions = order[np.searchsorted(parent_rows[order], rows)]
        vds = inputs[positions, 0] - inputs[positions, 2]
    if supervised.dtype != np.bool_ or not np.array_equal(supervised, ~origin_ambiguous(vds, step)):
        raise ValueError("charge-Jacobian supervision mask differs from the frozen origin rule")
    jacobian, differences = jacobian[supervised], differences[supervised]
    validate_charge_jacobians(jacobian, floor)
    if differences.shape != jacobian.shape or charge_label_mismatch(jacobian, differences, rtol, floor).any():
        raise ValueError("charge Jacobians disagree with their finite-difference evidence")
    rows, partition = rows[supervised], partition[supervised]
    training = jacobian[partition == 0]
    scales = np.maximum(np.quantile(np.abs(training), 0.9, axis=0), floor)
    return CurrentJacobianData(rows, partition, jacobian, scales, metadata)
