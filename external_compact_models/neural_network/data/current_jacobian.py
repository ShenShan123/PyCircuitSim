"""Checksum-bound physical current derivatives on frozen parent row identities."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

from neural_network.data.dataset import _sha256, validate_canonical_dataset
from neural_network.data.sampling import _groups, persisted_split_indices


CURRENT_JACOBIAN_CONTRACT = "current-jacobian-dgsb-v1"
TERMINALS = ("d", "g", "s", "b")
#: Amplifier band (docs/plans/2026-12-04-amplifier-ac-accuracy.md): forward
#: bias past the origin regimes, at the drain-current densities the band
#: screen scores. Saturation is decided from the labels by the loss.
BAND_DENSITY_A_PER_FIN = (0.05e-6, 10e-6)
BAND_MIN_FORWARD_VDS_V = 0.005


def band_candidates(inputs: np.ndarray, outputs: np.ndarray, geometry: np.ndarray,
                    device: str) -> np.ndarray:
    """Rows in the amplifier band: forward |Vds| > 5 mV, |Id|/NFIN in the window."""
    if device not in ("nmos", "pmos"):
        raise ValueError("band selection device must be nmos or pmos")
    sign = 1 if device == "nmos" else -1
    density = np.abs(outputs[:, 0]) / geometry[:, 0]
    low, high = BAND_DENSITY_A_PER_FIN
    return ((sign * (inputs[:, 0] - inputs[:, 2]) > BAND_MIN_FORWARD_VDS_V)
            & (density >= low) & (density <= high))


def dc_quantization_floor(voltages: np.ndarray, step: float, conductance_floor: float) -> float:
    """Propagate the larger audited current quantum through a central difference."""
    magnitude = max(float(np.max(np.abs(voltages))) + step, 1.0)
    quantum = max(2.0 ** -42, 1000 * abs(float(np.spacing(magnitude))))
    return conductance_floor + quantum / step


def resolved_dc_entries(reference_ac: np.ndarray, reference_dc: np.ndarray,
                        dc_floor: np.ndarray, conductance_floor: float) -> np.ndarray:
    """Require a 200-quantum difference before interpreting a DC slope.

    ``dc_floor - conductance_floor`` is q/h, so 100*q/h corresponds to
    200 current quanta across the endpoints. A large AC OR DC response
    triggers comparison; an inaccurate large DC difference cannot hide
    behind a small AC reference. AC validation still covers every entry.
    """
    return np.maximum(np.abs(reference_ac[..., None, :, :]), np.abs(reference_dc)) >= (
        100 * (dc_floor - conductance_floor))


def bias_regimes(inputs: np.ndarray, outputs: np.ndarray, device: str) -> np.ndarray:
    """Separate exact zero, both nonzero origin signs, reverse, weak and on."""
    if device not in ("nmos", "pmos"):
        raise ValueError("current-Jacobian device must be nmos or pmos")
    vds = inputs[:, 0] - inputs[:, 2]
    sign = 1 if device == "nmos" else -1
    regime = np.where(np.abs(outputs[:, 0]) < 1e-7, 4, 5)
    regime[sign * vds < 0] = 3
    regime[(vds > 0) & (vds <= 0.005)] = 1
    regime[(vds < 0) & (vds >= -0.005)] = 2
    regime[vds == 0] = 0
    return regime.astype(np.int8)


#: Evaluator currents must reproduce the frozen parent row to this tolerance.
PARENT_CURRENT_ATOL, PARENT_CURRENT_RTOL = 1e-15, 1e-7


def check_parent_currents(reevaluated: np.ndarray | None, parent: np.ndarray) -> None:
    """Require re-evaluated (i_d, i_g, i_b) to reproduce every parent row."""
    if (reevaluated is None or reevaluated.shape != parent.shape
            or reevaluated.dtype != np.float64 or not np.isfinite(reevaluated).all()):
        raise ValueError("parent-current binding needs finite float64 re-evaluated currents")
    if np.any(np.abs(reevaluated - parent) > PARENT_CURRENT_ATOL + PARENT_CURRENT_RTOL * np.abs(parent)):
        raise ValueError("re-evaluated currents differ from the frozen parent rows")


def validate_jacobians(values: np.ndarray, resolution_floor: float = 1e-16) -> None:
    """Reject nonphysical matrices before any source row/column reconstruction."""
    if values.ndim != 3 or values.shape[1:] != (4, 4) or not len(values):
        raise ValueError("current Jacobians must have nonempty shape (N, 4, 4)")
    if values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("current Jacobians must be finite float64 labels")
    if not np.isfinite(resolution_floor) or resolution_floor <= 0:
        raise ValueError("current-Jacobian resolution floor must be finite and positive")
    # Four independently rounded entries contribute to each closure sum.
    # Keep raw source labels: projecting them would hide the reference error.
    tolerance = 1e-10 * np.max(np.abs(values), axis=(1, 2)) + 4 * resolution_floor
    for axis in (1, 2):
        if np.any(np.abs(values.sum(axis=axis)) > tolerance[:, None]):
            raise ValueError("current Jacobian violates KCL or source-frame closure")


@dataclass(frozen=True)
class CurrentJacobianData:
    """Sparse labels; only partition 0 is eligible for gradient training."""

    row_ids: np.ndarray
    partition: np.ndarray
    jacobian: np.ndarray
    scales: np.ndarray
    metadata: dict[str, Any]

    def aligned(self, row_ids: np.ndarray, partition: int) -> tuple[np.ndarray, np.ndarray]:
        """Return zero-filled labels and an explicit presence mask in caller order."""
        if partition not in (0, 1, 2):
            raise ValueError("partition must be train=0, validation=1, or test=2")
        query = np.asarray(row_ids)
        if query.ndim != 1 or query.dtype.kind not in "iu":
            raise ValueError("requested row identities must be an integer vector")
        order = np.argsort(self.row_ids)
        sorted_ids = self.row_ids[order]
        indices = np.searchsorted(sorted_ids, query)
        safe = np.minimum(indices, len(sorted_ids) - 1)
        found = (indices < len(sorted_ids)) & (sorted_ids[safe] == query)
        positions = order[safe]
        if np.any(self.partition[positions[found]] != partition):
            raise ValueError("requested Jacobian rows cross the frozen partition")
        result = np.zeros((len(query), 4, 4), dtype=np.float64)
        result[found] = self.jacobian[positions[found]]
        return result, found


def load_current_jacobian(path: str | Path, dataset_path: str | Path) -> CurrentJacobianData:
    """Require clean provenance, exact parent identity and independent validation."""
    path, parent = Path(path), Path(dataset_path)
    validate_canonical_dataset(parent)
    marker = json.loads(path.with_suffix(path.suffix + ".complete").read_text())
    if not isinstance(marker, dict) or marker.get("sidecar_sha256") != _sha256(path):
        raise ValueError("current-Jacobian sidecar checksum mismatch")
    with np.load(path, allow_pickle=False) as source:
        rows = source["row_ids"]
        partition = source["partition"]
        jacobian = source["jacobian"]
        scales = source["scales"]
        metadata = json.loads(str(source["metadata_json"]))
        validation_rows = source["validation_row_ids"]
        reference = source["reference_ac"]
        reference_dc = source["reference_dc"]
        dc_floor = source["reference_dc_floor"]
        dc_resolved = source["reference_dc_resolved"]
        reevaluated = (source["reevaluated_currents"]
                       if "reevaluated_currents" in source.files else None)
    if (metadata.get("contract") != CURRENT_JACOBIAN_CONTRACT
            or metadata.get("terminal_order") != list(TERMINALS)
            or metadata.get("current_convention") != "positive-leaving"
            or metadata.get("voltage_frame") != "source-relative"
            or metadata.get("units") != "A/V"):
        raise ValueError("unknown current-Jacobian contract")
    if metadata.get("source_dirty") is not False or metadata.get("diagnostic") is not False:
        raise ValueError("diagnostic or dirty-source Jacobians cannot supervise training")
    if (not re.fullmatch(r"[0-9a-f]{40}", str(metadata.get("source_commit", "")))
            or not re.fullmatch(r"[0-9a-f]{64}", str(metadata.get("ngspice_sha256", "")))
            or not isinstance(metadata.get("source_sha256"), dict)
            or not metadata["source_sha256"]
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(value))
                   for value in metadata["source_sha256"].values())):
        raise ValueError("current-Jacobian evaluator provenance is incomplete")
    if metadata.get("parent_sha256") != _sha256(parent):
        raise ValueError("current Jacobians belong to a different parent dataset")
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not len(rows)
            or len(np.unique(rows)) != len(rows)
            or partition.shape != rows.shape or partition.dtype.kind not in "iu"
            or not np.isin(partition, (0, 1, 2)).all()):
        raise ValueError("invalid current-Jacobian row identities or partitions")
    floor = float(metadata["conductance_floor"])
    rtol = float(metadata["reference_rtol"])
    if not np.isfinite([floor, rtol]).all() or floor <= 0 or not 0 < rtol < 1:
        raise ValueError("invalid derivative reference tolerances")
    validate_jacobians(jacobian, floor)
    if len(jacobian) != len(rows):
        raise ValueError("current-Jacobian labels and identities differ in length")
    if (scales.shape != (4, 4) or not np.isfinite(scales).all()
            or np.any(scales <= 0)):
        raise ValueError("current-Jacobian scales must be finite positive 4x4 values")
    with np.load(parent, allow_pickle=False) as source:
        parent_rows, parent_partition = source["row_ids"], source["split_partition"]
        if (parent_rows.ndim != 1 or parent_rows.dtype.kind not in "iu"
                or len(np.unique(parent_rows)) != len(parent_rows)
                or parent_partition.shape != parent_rows.shape
                or parent_partition.dtype.kind not in "iu"):
            raise ValueError("parent row identities or frozen partitions are invalid")
        order = np.argsort(parent_rows)
        positions = np.searchsorted(parent_rows[order], rows)
        if np.any(positions == len(parent_rows)) or not np.array_equal(parent_rows[order[positions]], rows):
            raise ValueError("current Jacobians name missing parent rows")
        if not np.array_equal(parent_partition[order[positions]], partition):
            raise ValueError("current Jacobians changed the frozen parent partition")
        # Variant labels are a separate immutable parent artifact. Bind their
        # checksum so validation strata cannot silently merge distinct VTs.
        variant_path = parent.with_name(parent.stem + "_tech_variant_labels.npy")
        if metadata.get("parent_variant_sha256") != _sha256(variant_path):
            raise ValueError("current-Jacobian parent variant identities changed")
        variant_codes = np.load(variant_path, allow_pickle=False)
        if variant_codes.shape != parent_rows.shape or variant_codes.dtype.kind not in "iu":
            raise ValueError("invalid parent variant identities")
        geometry = source["geometry"]
        persisted_split_indices(np.column_stack([variant_codes, geometry[:, :3]]),
                                parent_partition, source["split_rank"])
        selected_positions = order[positions]
        selected_inputs = source["inputs"][selected_positions]
        regimes = bias_regimes(selected_inputs, source["outputs"][selected_positions],
                               str(metadata.get("device", "")))
        selected_strata = np.column_stack([variant_codes[selected_positions],
                                          geometry[selected_positions, :3], partition, regimes])
        if metadata.get("osdi_sha256") != str(source["meta_osdi_sha256"]):
            raise ValueError("current Jacobians use a different parent OSDI binary")
        parent_cards = json.loads(str(source["meta_modelcard_sha256_json"]))
        cards = metadata.get("modelcard_sha256", {})
        binding = metadata.get("modelcard_binding", "sha256")
        if not cards:
            raise ValueError("current Jacobians use different parent modelcards")
        if binding == "sha256":
            if any(value not in parent_cards.values() for value in cards.values()):
                raise ValueError("current Jacobians use different parent modelcards")
        elif binding == "parent-currents":
            # The parent's card files were regenerated since it was built, so
            # bind the evaluator to the parent rows themselves: every label's
            # re-evaluated currents must reproduce the stored parent currents.
            check_parent_currents(reevaluated, source["outputs"][selected_positions, :3])
        else:
            raise ValueError(f"unknown modelcard binding {binding!r}")
    training = jacobian[partition == 0]
    if not len(training) or not np.array_equal(scales, np.maximum(np.quantile(np.abs(training), 0.9, axis=0), floor)):
        raise ValueError("current-Jacobian scales do not match train-only calibration")
    result = CurrentJacobianData(rows, partition, jacobian, scales, metadata)
    if (validation_rows.ndim != 1 or validation_rows.dtype.kind not in "iu"
            or not len(validation_rows) or len(np.unique(validation_rows)) != len(validation_rows)):
        raise ValueError("independent derivative validation is missing or duplicated")
    if metadata.get("validated_strata") != len(validation_rows):
        raise ValueError("independent derivative validation count differs from manifest")
    selected_groups = _groups(selected_strata)
    if (len(validation_rows) != len(selected_groups)
            or any(np.count_nonzero(np.isin(rows[group], validation_rows)) != 1
                   for group in selected_groups)):
        raise ValueError("independent derivative validation does not cover every selected stratum")
    validation_order = np.argsort(rows)
    locations = np.searchsorted(rows[validation_order], validation_rows)
    if np.any(locations == len(rows)) or not np.array_equal(rows[validation_order[locations]], validation_rows):
        raise ValueError("derivative validation names missing labels")
    tested = jacobian[validation_order[locations]]
    if reference.shape != tested.shape or not np.isfinite(reference).all():
        raise ValueError("independent AC derivative evidence is malformed")
    if np.any(np.abs(tested - reference) > floor + rtol * np.abs(reference)):
        raise ValueError("current-Jacobian labels fail NGSPICE AC validation")
    expected = (len(validation_rows), 2, 4, 4)
    if (reference_dc.shape != expected or dc_floor.shape != expected
            or not np.isfinite(reference_dc).all() or not np.isfinite(dc_floor).all()
            or np.any(dc_floor <= 0)):
        raise ValueError("independent multi-step DC evidence is malformed")
    steps = np.asarray(metadata.get("dc_steps"), dtype=np.float64)
    if (steps.shape != (2,) or not np.isfinite(steps).all() or np.any(steps <= 0)
            or steps[0] == steps[1] or metadata.get("dc_percent_quanta") != 200):
        raise ValueError("invalid frozen DC steps or resolution rule")
    inputs = selected_inputs[validation_order[locations]]
    expected_floors = np.asarray([
        [dc_quantization_floor(voltage - voltage[2], step, floor) for step in steps]
        for voltage in inputs
    ])[:, :, None, None]
    if not np.array_equal(dc_floor, np.broadcast_to(expected_floors, expected)):
        raise ValueError("DC quantization floors do not match parent biases and steps")
    expected_mask = resolved_dc_entries(reference, reference_dc, dc_floor, floor)
    if dc_resolved.dtype != np.bool_ or not np.array_equal(dc_resolved, expected_mask):
        raise ValueError("DC resolution mask does not match the frozen 200-quantum rule")
    if np.any(dc_resolved & (np.abs(reference_dc - reference[:, None]) > dc_floor + rtol * np.abs(reference[:, None]))):
        raise ValueError("NGSPICE AC and multi-step DC derivatives disagree")
    return result
