"""Shared names and ordered schemas for neural compact-model contracts."""

from typing import Dict, Tuple


FULL_TERMINAL_OUTPUT_CONTRACT = "full-terminal"
FULL_TERMINAL_OUTPUT_COLUMN_ORDER: Tuple[str, ...] = (
    "i_d", "i_g", "i_b", "qd", "qg", "qb",
)
BSIMAR_FULL_TERMINAL_COLUMN_ORDER: Tuple[str, ...] = (
    "qg", "qb", "qd", "i_d", "i_g", "i_b",
)
# Opt-in DirectNet source-current basis: learn ``i_s`` in the ``i_d`` slot and
# derive the drain by KCL. Deriving the source amplifies head error by up to
# 1e8-1e10 at hot leakage biases; deriving the drain stays below 1e6.
SOURCE_BASIS_OUTPUT_COLUMN_ORDER: Tuple[str, ...] = (
    "i_s", "i_g", "i_b", "qd", "qg", "qb",
)
# Opt-in four-current basis: every terminal current is learned and the runtime
# removes the KCL residual by magnitude-weighted least squares
# (``neural_network.models.kcl_closure``), so no terminal is derived.
KCL_CLOSURE_OUTPUT_COLUMN_ORDER: Tuple[str, ...] = (
    "i_d", "i_g", "i_b", "i_s", "qd", "qg", "qb",
)
CURRENT_BASIS_COLUMN_ORDERS: Dict[str, Tuple[str, ...]] = {
    "drain": FULL_TERMINAL_OUTPUT_COLUMN_ORDER,
    "source": SOURCE_BASIS_OUTPUT_COLUMN_ORDER,
    "kcl": KCL_CLOSURE_OUTPUT_COLUMN_ORDER,
    # Same columns and closure; i_s comes from a separate network (DirectNetSplit).
    "kcl_split": KCL_CLOSURE_OUTPUT_COLUMN_ORDER,
}
# Every LEVEL=75/76 dataset is generated at these temperatures only. The
# runtime rejects any other temperature: the 300-398 K hot gate-current
# transition is neither trained nor gated, so interpolation is uncertified.
TRAINED_TEMPERATURES_K: Tuple[float, ...] = (248.15, 300.15, 398.15)
CANONICAL_SAFETY_REJECTION_REASONS: Tuple[str, ...] = (
    "internal_node_solve_failed",
    "non_finite_output",
    "terminal_current_over_1A",
)


def dataset_filename(
    scope: str,
    device: str,
    version_tag: str = "",
) -> str:
    """Return the canonical six-surface dataset name."""
    parts = [scope]
    if version_tag:
        parts.append(version_tag)
    # ``dnf`` is the existing architecture-neutral full-terminal data tag.
    parts.append("dnf")
    parts.append(device)
    return "_".join(parts) + ".npz"


__all__ = [
    "FULL_TERMINAL_OUTPUT_CONTRACT",
    "FULL_TERMINAL_OUTPUT_COLUMN_ORDER",
    "BSIMAR_FULL_TERMINAL_COLUMN_ORDER",
    "SOURCE_BASIS_OUTPUT_COLUMN_ORDER",
    "KCL_CLOSURE_OUTPUT_COLUMN_ORDER",
    "CURRENT_BASIS_COLUMN_ORDERS",
    "TRAINED_TEMPERATURES_K",
    "CANONICAL_SAFETY_REJECTION_REASONS",
    "dataset_filename",
]
