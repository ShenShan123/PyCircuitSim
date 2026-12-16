"""Configuration for full-terminal NN training and inference.

- Re-exports PyCMG's technology registry.
- Defines project paths: checkpoints, results, data.
- Defines training hyperparameter dataclasses for both architectures.
- Defines the tech-variant code registry (discrete tech embedding).

Downstream consumers should import technology and checkpoint configuration
from here, and output schemas from ``neural_network.data.contracts``.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ── Project paths ────────────────────────────────────────────────────────────
# Path hierarchy (after path-depth collapse):
#   parents[0] = neural_network/                  (NN_ROOT — package lives at the top of its dir)
#   parents[1] = external_compact_models/
#   parents[2] = <project root>                   (PROJECT_ROOT)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NN_ROOT = Path(__file__).resolve().parents[0]
import os as _os
CHECKPOINT_DIR = Path(_os.environ["BSIMAR_CHECKPOINT_DIR"]) if "BSIMAR_CHECKPOINT_DIR" in _os.environ else NN_ROOT / "checkpoints"
RESULTS_DIR = NN_ROOT / "results"
DATA_DIR = NN_ROOT / "data" / "datasets"

# ── Make pycmg importable ────────────────────────────────────────────────────
PYCMG_DIR = PROJECT_ROOT / "external_compact_models" / "bsim_cmg"
_PYCMG_PYPATH = str(PYCMG_DIR)
if _PYCMG_PYPATH not in sys.path:
    sys.path.insert(0, _PYCMG_PYPATH)

# ── Re-export PyCMG's NN config (single source of truth) ─────────────────────
from pycmg.nn_config import (  # noqa: E402,F401  (public re-exports)
    OSDI_PATH,
    DEFAULT_TEMPERATURE,
    NNTechConfig,
    TECH_CONFIGS,
)

# ── Tech-Variant Code Registry ──────────────────────────────────────────────
# Each (tech, variant) pair gets a stable integer ID stored in every
# dataset's *_tech_variant_labels.npy sidecar; the loader remaps it to the
# model's local vocabulary. TSMC5/7/12/16 occupy 0-16, 17 is UNKNOWN,
# 18-21 are retired (ASAP7, which has no NN data since V7.8.1) and TSMC6
# holds 22-24 (appended in V6.9.0).
#
# CODE-STABILITY INVARIANT: never renumber. A new technology is appended at
# the tail; retired slots stay reserved.

# 17 is UNKNOWN and 18-21 are the retired ASAP7 slots, so the tail starts here.
_FIRST_TAIL_CODE: int = 22


def _build_tech_variant_codes() -> Tuple[
    Dict[Tuple[str, str], int],
    Dict[int, Tuple[str, str]],
]:
    """Build the canonical (tech, variant) -> code mapping.

    Returns (forward_map, reverse_map).
    """
    # Within each tech, variants follow the order in TECH_CONFIGS.
    blocks = (
        (0, ("tsmc5", "tsmc7", "tsmc12", "tsmc16")),
        (_FIRST_TAIL_CODE, ("tsmc6",)),
    )
    forward: Dict[Tuple[str, str], int] = {}
    reverse: Dict[int, Tuple[str, str]] = {}
    for code, techs in blocks:
        for tech_name in techs:
            for variant in TECH_CONFIGS[tech_name].variant_names:
                forward[(tech_name, variant)] = code
                reverse[code] = (tech_name, variant)
                code += 1
    if max(code for code in forward.values() if code < _FIRST_TAIL_CODE) != 16:
        raise AssertionError("the legacy TSMC block must occupy codes 0-16")
    return forward, reverse


TECH_VARIANT_CODES: Dict[Tuple[str, str], int]
CODE_TO_TECH_VARIANT: Dict[int, Tuple[str, str]]
TECH_VARIANT_CODES, CODE_TO_TECH_VARIANT = _build_tech_variant_codes()

# Dataset label sidecars store these registry codes; tech_variant_to_code
# returns UNKNOWN_CODE_ID for a pair outside the registry. Models never use
# them directly: every model is per-technology and embeds local codes.
UNKNOWN_CODE_ID: int = 17

# ── TSMC6: a knowingly-duplicated tech scope ────────────────────────────────
# TSMC6 was onboarded in V6.9.0, retired on 2026-07-24 (audit D1) and restored
# in V7.1.0 by explicit decision. The retirement finding still stands and has
# not been softened: as far as BSIM-CMG is concerned TSMC6 *is* TSMC7.
# tsmc6_{nmos,pmos}.npz were bit-identical to tsmc7_* in inputs, geometry,
# outputs and sample_class (1,816,830 / 2,187,292 rows) with only
# meta_tech_name differing, and two LEVEL=72 Id-Vgs sweeps matched to the last
# printed digit. The raw PDKs do differ, but every differing key
# (tmi_ver_lod, tmi_ver_isocpode, sfxmin, samax_c, wodx5akvth0) is a TSMC
# TMI-proprietary extension with zero occurrences in the BSIM-CMG Verilog-A.
#
# So a TSMC6 checkpoint is a *second training run on the TSMC7 data*, and any
# TSMC6-vs-TSMC7 difference is training-run luck, not tech fidelity. It is
# carried because it is the project's only controlled repeat experiment.
# TSMC6 holds tail codes 22-24, so its presence or absence renumbers nothing.

# Input layout: 7 continuous features (no process params)
INPUT_COLUMNS: List[str] = [
    "Vd", "Vg", "Vs", "Vb",   # 4 terminal voltages
    "NFIN", "L", "T",          # 3 geometry / operating-condition scalars
]
INPUT_DIM: int = 7


def tech_variant_to_code(tech: str, variant: str) -> int:
    """Look up the integer code for a (tech, variant) pair.

    Returns UNKNOWN_CODE_ID if the pair is not in the registry.
    """
    return TECH_VARIANT_CODES.get(
        (tech.lower(), variant.lower()), UNKNOWN_CODE_ID
    )


# ── Per-technology local variant codes ──────────────────────────────────────
# Every model is trained for one technology. Its embedding vocabulary is that
# technology's variants plus one UNKNOWN slot at the tail, 0-indexed locally
# and saved with the checkpoint. The parser remaps (tech, variant) through
# ``local_variant_code(scope, ...)`` before passing tech_code to the model;
# the registry code would index out of range or pick the wrong row.

VALID_TECH_SCOPES: Tuple[str, ...] = (
    "tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16",
)


def _build_local_codes(tech_name: str) -> Dict[Tuple[str, str], int]:
    cfg = TECH_CONFIGS[tech_name]
    return {(tech_name, v.lower()): i for i, v in enumerate(cfg.variant_names)}


LOCAL_VARIANT_CODES: Dict[str, Dict[Tuple[str, str], int]] = {
    "tsmc5":  _build_local_codes("tsmc5"),
    "tsmc6":  _build_local_codes("tsmc6"),
    "tsmc7":  _build_local_codes("tsmc7"),
    "tsmc12": _build_local_codes("tsmc12"),
    "tsmc16": _build_local_codes("tsmc16"),
}
LOCAL_UNKNOWN_CODE_ID: Dict[str, int] = {
    scope: len(table) for scope, table in LOCAL_VARIANT_CODES.items()
}
LOCAL_VOCAB_SIZE: Dict[str, int] = {
    scope: len(table) + 1 for scope, table in LOCAL_VARIANT_CODES.items()
}


#: NN device types; every bundle is one technology and one polarity.
SUPPORTED_DEVICE_TYPES: Tuple[str, ...] = ("nmos", "pmos")


def supported_nn_technologies() -> str:
    """Supported technologies with their VT variants, for error messages."""
    return "; ".join(
        f"{tech} ({', '.join(variant for _, variant in table)})"
        for tech, table in LOCAL_VARIANT_CODES.items())


def validate_nn_device(tech: str, variant: str, device_type: str) -> None:
    """Raise, naming what is supported, unless an NN model can exist."""
    tech, variant = tech.lower(), variant.lower()
    if device_type.lower() not in SUPPORTED_DEVICE_TYPES:
        raise ValueError(
            f"Unknown device type {device_type!r}; supported device types: "
            f"{', '.join(SUPPORTED_DEVICE_TYPES)}")
    if tech not in LOCAL_VARIANT_CODES:
        raise ValueError(
            f"Unknown technology {tech!r}; supported technologies and VT "
            f"variants: {supported_nn_technologies()}")
    if (tech, variant) not in LOCAL_VARIANT_CODES[tech]:
        raise ValueError(
            f"Unknown VT variant {variant!r} for {tech}; supported: "
            f"{', '.join(v for _, v in LOCAL_VARIANT_CODES[tech])}")


def local_variant_code(scope: str, tech: str, variant: str) -> int:
    """Look up the local-vocab tech code for a per-tech model.

    Raises for an unknown technology or VT variant and for a ``tech`` other
    than the model's ``scope``: no input falls back to the UNKNOWN row.
    """
    if scope not in LOCAL_VARIANT_CODES:
        raise ValueError(
            f"Unknown tech_scope: {scope!r} (valid: {VALID_TECH_SCOPES})")
    validate_nn_device(tech, variant, "nmos")
    if tech.lower() != scope:
        raise ValueError(
            f"TECH={tech.lower()} cannot use a {scope} model; every NN model "
            f"is trained for one technology")
    return LOCAL_VARIANT_CODES[scope][(tech.lower(), variant.lower())]


def tech_scope_vocab_size(scope: str) -> int:
    """Embedding vocabulary size of a per-technology model."""
    if scope not in LOCAL_VOCAB_SIZE:
        raise ValueError(
            f"Unknown tech_scope: {scope!r} (valid: {VALID_TECH_SCOPES})")
    return LOCAL_VOCAB_SIZE[scope]


# ── Training hyperparameters ─────────────────────────────────────────────────
@dataclass
class DirectNetConfig:
    """Training hyperparameters for the DirectNet (MLP baseline)."""
    # Data
    batch_size: int = 1024
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    # Architecture
    trunk_hidden: int = 128
    trunk_layers: int = 3
    # Optimization
    lr: float = 1e-3
    weight_decay: float = 1e-5
    max_epochs: int = 500
    patience: int = 50


@dataclass
class TransformerConfig:
    """Training hyperparameters for the BSIM-AR Transformer model."""
    # Architecture
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 1024
    dropout: float = 0.2
    architecture: str = "decoder-only"
    num_encoder_layers: int | None = None
    num_decoder_layers: int | None = None
    parameter_budget: int | None = None
    # Optimization
    batch_size: int = 1024
    max_epochs: int = 500
    lr: float = 8e-4
    weight_decay: float = 1e-4
    # Early stopping
    patience: int = 30
    delta: float = 1e-5
