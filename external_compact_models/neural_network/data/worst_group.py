"""Training-only groups and physical scales for the opt-in W objective."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER


@dataclass(frozen=True)
class WorstGroupSpec:
    """Frozen temperature/terminal/regime/PDK-bin training statistics."""

    keys: tuple[tuple[float, str, str, str], ...]
    counts: np.ndarray
    scales: np.ndarray
    floors: np.ndarray
    min_count: int
    scale_quantile: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "physical-worst-group-v1",
            "keys": [list(key) for key in self.keys],
            "counts": self.counts.tolist(),
            "scales": self.scales.tolist(),
            "floors": self.floors.tolist(),
            "min_count": self.min_count,
            "scale_quantile": self.scale_quantile,
            "metadata": self.metadata,
        }


def fit_worst_group_spec(
    raw_train: np.ndarray,
    temperatures: np.ndarray,
    regimes: np.ndarray,
    pdk_bins: np.ndarray,
    *,
    floors: np.ndarray,
    min_count: int = 64,
    scale_quantile: float = 0.9,
) -> tuple[WorstGroupSpec, np.ndarray]:
    """Fit six physical scales per group on training rows only.

    ``pdk_bins`` must name actual modelcard bins, never raw fin counts.
    The caller owns provenance for explicitly supplied arrays; the dataset
    adapter below resolves bins directly from the technology registry.
    Groups below the frozen minimum count receive ID -1 and remain covered
    by the trainer's ordinary six-surface value loss.
    """
    raw = np.asarray(raw_train, dtype=np.float64)
    floor = np.asarray(floors, dtype=np.float64)
    temperature = np.asarray(temperatures, dtype=np.float64)
    regime = np.asarray(regimes)
    bins = np.asarray(pdk_bins)
    if raw.ndim != 2 or raw.shape[1] != 6 or len(raw) == 0:
        raise ValueError("worst-group fitting requires nonempty (N, 6) raw training outputs")
    if not np.isfinite(raw).all():
        raise ValueError("worst-group raw training outputs must be finite")
    if floor.shape != (6,) or not np.isfinite(floor).all() or np.any(floor <= 0):
        raise ValueError("worst-group objective floors require six finite positive values")
    if (not isinstance(min_count, int) or isinstance(min_count, bool)
            or min_count < 1 or not np.isfinite(scale_quantile)
            or not 0 <= scale_quantile <= 1):
        raise ValueError("invalid worst-group minimum count or scale quantile")
    if temperature.shape != (len(raw),) or not np.isfinite(temperature).all():
        raise ValueError("worst-group temperatures must be finite and row-aligned")
    for name, values in (("regimes", regime), ("PDK bin names", bins)):
        if values.shape != (len(raw),) or values.dtype.kind not in "US":
            raise ValueError(f"worst-group {name} require explicit row-aligned strings")
        if np.any(np.char.str_len(np.char.strip(values.astype(str))) == 0):
            raise ValueError(f"worst-group {name} cannot be empty")
    if all(str(value).replace(".", "", 1).isdigit() for value in np.unique(bins)):
        raise ValueError("PDK bin names must identify modelcard bins, not NFIN values")

    temp_names, temp_ids = np.unique(temperature, return_inverse=True)
    regime_names, regime_ids = np.unique(regime, return_inverse=True)
    bin_names, bin_ids = np.unique(bins, return_inverse=True)
    combinations, row_groups, row_counts = np.unique(
        np.column_stack((temp_ids, regime_ids, bin_ids)), axis=0,
        return_inverse=True, return_counts=True,
    )
    order = np.argsort(row_groups, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(row_counts)))
    scales = np.empty((len(combinations), 6), dtype=np.float64)
    keys: list[tuple[float, str, str, str]] = []
    for group, (temp, region, pdk) in enumerate(combinations):
        rows = order[offsets[group]:offsets[group + 1]]
        scales[group] = np.maximum(np.quantile(np.abs(raw[rows]), scale_quantile, axis=0), floor)
        keys.extend(
            (float(temp_names[temp]), terminal, str(regime_names[region]), str(bin_names[pdk]))
            for terminal in FULL_TERMINAL_OUTPUT_COLUMN_ORDER
        )
    eligible = row_counts >= min_count
    if not np.any(eligible):
        raise ValueError("no worst-group training group meets the frozen minimum count")
    group_ids = (row_groups[:, None] * 6 + np.arange(6)).astype(np.int32)
    group_ids[~eligible[row_groups]] = -1
    spec = WorstGroupSpec(
        tuple(keys), np.repeat(row_counts, 6), scales.ravel(), floor.copy(),
        min_count, float(scale_quantile),
        {"training_rows": len(raw), "excluded_sparse_rows": int(row_counts[~eligible].sum())},
    )
    return spec, group_ids


def resolve_pdk_bins(
    geometry: np.ndarray,
    global_tech_codes: np.ndarray,
    device_type: str,
) -> tuple[np.ndarray, dict[str, str]]:
    """Select the registry's actual numbered PDK bin at each exact L/NFIN.

    Scan each source card once and use the same ordered, inclusive first
    match as PyCMG's modelcard resolver. No process parameters are exported.
    The returned hashes bind the grouping to the source cards that were read.
    """
    from neural_network.config import CODE_TO_TECH_VARIANT, TECH_CONFIGS
    from pycmg.parser import _scan_all_variants
    from pycmg.tech import _resolve_path

    geom = np.asarray(geometry)
    codes = np.asarray(global_tech_codes)
    if (device_type not in {"nmos", "pmos"} or geom.ndim != 2
            or geom.shape[1] != 15 or codes.shape != (len(geom),)
            or not np.isfinite(geom).all() or codes.dtype.kind not in "iu"):
        raise ValueError("PDK grouping requires valid raw geometry and global technology codes")
    combinations, inverse = np.unique(
        np.column_stack((codes, geom[:, :2])), axis=0, return_inverse=True,
    )
    scans: dict[tuple[str, str], list[Any]] = {}
    hashes: dict[str, str] = {}
    names: list[str] = []
    for code, nfin, length in combinations:
        if int(code) not in CODE_TO_TECH_VARIANT:
            raise ValueError("PDK grouping cannot resolve an unknown technology code")
        tech, variant = CODE_TO_TECH_VARIANT[int(code)]
        config = TECH_CONFIGS[tech].pycmg_tech
        device = config.get_device(f"{device_type}_{variant}")
        if config.pdk_path is None or device.pdk_device is None:
            raise ValueError(f"PDK grouping needs numbered bin metadata for {tech}/{variant}")
        path = _resolve_path(config.pdk_path)
        key = (str(path), device.pdk_device)
        if key not in scans:
            scans[key] = _scan_all_variants(str(path), device.pdk_device)
            if str(path) not in hashes:
                hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        match = next((entry for entry in scans[key]
                      if entry.lmin <= length <= entry.lmax
                      and entry.nfinmin is not None and entry.nfinmax is not None
                      and entry.nfinmin <= nfin <= entry.nfinmax), None)
        if match is None:
            raise ValueError(f"no PDK bin for {tech}/{variant}, L={length}, NFIN={nfin}")
        names.append(f"{tech}:{device.pdk_device}.{match.variant_num}")
    return np.asarray(names)[inverse], hashes


def prepare_worst_group(
    data_path: str | Path,
    train_row_ids: np.ndarray,
    device_type: str,
    *,
    floors: np.ndarray,
    min_count: int = 64,
    scale_quantile: float = 0.9,
    weak_current: float = 1e-6,
    origin_voltage: float = 0.01,
    label_bounds: bool = False,
) -> tuple[WorstGroupSpec, np.ndarray]:
    """Bind training IDs to original FP64 labels and authoritative PDK bins.

    Regimes separate exact-zero drain bias, signed nonzero drain-origin,
    reverse bias, weak drain current and on-state, in that precedence.
    All six terminals share the bias regime but retain separate scales.
    The dataset must already pass canonical validation at the trainer entry.
    ``label_bounds`` records each canonical surface's training-label
    [min, max]; the loss then evaluates W only inside that range.
    """
    from neural_network.data.tech_labels import get_or_build_tech_variant_labels

    if (device_type not in {"nmos", "pmos"} or not np.isfinite(weak_current)
            or weak_current <= 0 or not np.isfinite(origin_voltage) or origin_voltage <= 0):
        raise ValueError("invalid worst-group polarity or regime thresholds")
    requested = np.asarray(train_row_ids)
    if requested.ndim != 1 or requested.dtype.kind not in "iu" or len(np.unique(requested)) != len(requested):
        raise ValueError("worst-group training row IDs must be unique integers")
    with np.load(data_path, allow_pickle=False) as data:
        columns = tuple(str(value) for value in data["meta_output_columns"])
        if columns != FULL_TERMINAL_OUTPUT_COLUMN_ORDER:
            raise ValueError("worst-group data must declare the canonical six-surface order")
        ids = (data["row_ids"] if "row_ids" in data.files
               else np.arange(len(data["outputs"]), dtype=np.int64))
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("dataset row IDs must be unique integers")
        order = np.argsort(ids)
        positions = np.searchsorted(ids[order], requested)
        if np.any(positions >= len(ids)) or not np.array_equal(ids[order[positions]], requested):
            raise ValueError("worst-group training row IDs are absent from the dataset")
        selected = order[positions]
        if "split_partition" in data.files and np.any(data["split_partition"][selected] != 0):
            raise ValueError("worst-group scales cannot include held-out rows")
        raw = np.asarray(data["outputs"][selected], dtype=np.float64)
        geometry = data["geometry"][selected]
        inputs = data["inputs"][selected]
    labels = get_or_build_tech_variant_labels(str(data_path), device_type, verbose=False)
    bins, hashes = resolve_pdk_bins(geometry, labels[selected], device_type)
    vds = inputs[:, 0] - inputs[:, 2]
    signed_vds = vds if device_type == "nmos" else -vds
    regimes = np.full(len(raw), "on", dtype="U16")
    regimes[np.abs(raw[:, 0]) < weak_current] = "weak"
    regimes[signed_vds < 0] = "reverse"
    near = np.abs(vds) < origin_voltage
    regimes[near & (signed_vds < 0)] = "origin_negative"
    regimes[near & (signed_vds > 0)] = "origin_positive"
    regimes[vds == 0] = "zero_drain_bias"
    spec, groups = fit_worst_group_spec(
        raw, geometry[:, 2], regimes, bins, floors=floors,
        min_count=min_count, scale_quantile=scale_quantile,
    )
    spec.metadata.update({
        "source_pdk_sha256": hashes,
        "train_row_ids_sha256": hashlib.sha256(np.ascontiguousarray(requested, dtype=np.int64).tobytes()).hexdigest(),
        "weak_current": weak_current,
        "origin_voltage": origin_voltage,
    })
    if label_bounds:
        spec.metadata["label_bounds"] = [raw.min(axis=0).tolist(), raw.max(axis=0).tolist()]
    return spec, groups
