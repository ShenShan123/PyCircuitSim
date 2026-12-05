"""Derivative supervision must preserve parent partitions and independent evidence."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external_compact_models"))

from neural_network.data.current_jacobian import (
    CURRENT_JACOBIAN_CONTRACT, load_current_jacobian, resolved_dc_entries, validate_jacobians,
)
from neural_network.data.dataset import _sha256
from scripts.prepare_current_jacobian_data import (
    bias_regimes, dc_quantization_floor, select_rows, strict_current_jacobian,
)
from pycmg.model import Instance


def _matrix() -> np.ndarray:
    return np.array([[1.2, 0, -1.2, 0], [0, 4, 0, -4],
                     [-1.2, 0, 1.2, 0], [0, -4, 0, 4]], dtype=np.float64)


def test_dc_difference_floor_includes_audited_quantum_and_all_terminal_biases() -> None:
    floor = dc_quantization_floor(np.array([.5, .8, 0, 0]), 5e-6, 1e-12)
    assert floor == pytest.approx(1e-12 + 2.0**-42 / 5e-6)
    # This PMOS pilot difference is below the 200-quantum slope threshold.
    dc = np.full((2, 4, 4), 9.094947017729281e-8)
    ac = np.full((4, 4), 1.2373561730782967e-8)
    assert not resolved_dc_entries(ac, dc, np.full_like(dc, floor), 1e-12).any()
    dc[0, 0, 0] = 1e-3
    assert resolved_dc_entries(ac, dc, np.full_like(dc, floor), 1e-12)[0, 0, 0]
    larger_bias = dc_quantization_floor(np.array([.01, 4.1, 0, 0]), 5e-6, 1e-12)
    assert larger_bias > floor


def _write_npz(path: Path, arrays: dict[str, Any], parent: bool = False) -> None:
    np.savez_compressed(path, **arrays)
    marker = dict(sidecar_sha256=_sha256(path))
    if parent:
        marker = dict(dataset=path.name, dataset_sha256=_sha256(path), rows=6,
                      source_commit="b"*40, generator_release="V7.7.7")
    path.with_suffix(".npz.complete").write_text(json.dumps(marker))


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    parent = tmp_path / "parent.npz"
    metadata = dict(allow_rejected_points=False, dataset_variant="origin",
                    dropped_bins=0, generator_release="V7.7.7", kept_rows=6,
                    manifest_json='[{"status":"complete"}]',
                    modelcard_sha256_json=json.dumps({"card.lib": "c"*64}),
                    osdi_sha256="a"*64, rejected_rows=0, requested_rows=6,
                    source_commit="b"*40, source_dirty=False)
    arrays = dict(inputs=np.zeros((6, 4)), geometry=np.zeros((6, 15)),
                  outputs=np.zeros((6, 6)), row_ids=np.array([10, 11, 20, 21, 30, 31]),
                  split_partition=np.repeat(np.arange(3), 2), split_rank=np.tile([0, 1], 3),
                  meta_output_columns=np.array(["i_d", "i_g", "i_b", "qd", "qg", "qb"]))
    arrays.update({"meta_"+key: np.asarray(value) for key, value in metadata.items()})
    arrays["geometry"][:, 0] = np.repeat([2, 3, 4], 2)
    _write_npz(parent, arrays, parent=True)
    variant_path = parent.with_name(parent.stem + "_tech_variant_labels.npy")
    np.save(variant_path, np.zeros(6, dtype=np.int64))
    metadata = dict(contract=CURRENT_JACOBIAN_CONTRACT, terminal_order=["d", "g", "s", "b"],
                    current_convention="positive-leaving", voltage_frame="source-relative", units="A/V",
                    source_dirty=False, diagnostic=False, source_commit="b"*40,
                    source_sha256={"model.py": "f"*64}, ngspice_sha256="d"*64,
                    parent_sha256=_sha256(parent), osdi_sha256="a"*64,
                    parent_variant_sha256=_sha256(variant_path), device="nmos", tech="tsmc5",
                    modelcard_sha256={"card.lib": "c"*64}, conductance_floor=1e-14,
                    reference_rtol=0.01, validated_strata=3, dc_steps=[1e-5, 5e-6], dc_percent_quanta=200)
    jacobian = np.stack([_matrix(), 2*_matrix(), 100*_matrix()])
    content = dict(row_ids=np.array([10, 20, 30]), partition=np.arange(3), jacobian=jacobian,
                   scales=np.maximum(np.abs(jacobian[0]), 1e-14),
                   validation_row_ids=np.array([10, 20, 30]), reference_ac=jacobian.copy(),
                   reference_dc=np.repeat(jacobian[:, None], 2, axis=1),
                   reference_dc_floor=np.full((3, 2, 4, 4), 1e-10),
                   metadata_json=np.array(json.dumps(metadata)))
    content["reference_dc_floor"] = np.broadcast_to(
        np.asarray([dc_quantization_floor(np.zeros(4), step, 1e-14)
                    for step in metadata["dc_steps"]])[None, :, None, None], (3, 2, 4, 4)).copy()
    content["reference_dc_resolved"] = resolved_dc_entries(
        content["reference_ac"], content["reference_dc"], content["reference_dc_floor"], 1e-14)
    sidecar = tmp_path / "jacobian.npz"
    _write_npz(sidecar, content)
    return parent, sidecar, content


def test_sparse_alignment_preserves_identity_and_partition(files: tuple[Path, Path, dict[str, Any]]) -> None:
    parent, path, _ = files
    labels = load_current_jacobian(path, parent)
    values, mask = labels.aligned(np.array([11, 10]), 0)
    np.testing.assert_array_equal(mask, [False, True])
    np.testing.assert_array_equal(values[1], _matrix())
    with pytest.raises(ValueError, match="cross.*partition"):
        labels.aligned(np.array([20]), 0)


@pytest.mark.parametrize("mutation,match", [
    ("partition", "frozen parent partition"), ("row", "missing parent rows"),
    ("duplicate", "row identities"), ("scale", "train-only"),
    ("ac_sign", "AC validation"), ("dc_disagreement", "DC derivatives disagree"),
    ("closure", "closure"), ("nan", "finite float64"),
    ("dirty", "dirty-source"), ("diagnostic", "diagnostic"),
    ("parent", "different parent dataset"), ("osdi", "OSDI"),
    ("card", "modelcards"), ("empty_reference", "validation is missing"),
    ("dc_floor", "DC quantization floors"), ("dc_mask", "DC resolution mask"),
    ("partial_reference", "every selected stratum"),
])
def test_loader_rejects_unsafe_supervision(files: tuple[Path, Path, dict[str, Any]],
                                         mutation: str, match: str) -> None:
    parent, path, arrays = files
    metadata = json.loads(str(arrays["metadata_json"]))
    if mutation == "partition":
        arrays["partition"][1] = 0
    elif mutation == "row":
        arrays["row_ids"][1] = 99
    elif mutation == "duplicate":
        arrays["row_ids"][1] = 10
    elif mutation == "scale":
        arrays["scales"] *= 100
    elif mutation == "ac_sign":
        arrays["reference_ac"] *= -1
    elif mutation == "dc_disagreement":
        arrays["reference_dc"][0, 1, 0, 0] += 1
    elif mutation == "dc_floor":
        arrays["reference_dc_floor"] *= 10
    elif mutation == "dc_mask":
        arrays["reference_dc_resolved"][:] = False
    elif mutation == "closure":
        arrays["jacobian"][0, 0, 0] += 1
    elif mutation == "nan":
        arrays["jacobian"][0, 0, 0] = np.nan
    elif mutation == "dirty":
        metadata["source_dirty"] = True
    elif mutation == "diagnostic":
        metadata["diagnostic"] = True
    elif mutation == "parent":
        metadata["parent_sha256"] = "9"*64
    elif mutation == "osdi":
        metadata["osdi_sha256"] = "9"*64
    elif mutation == "card":
        metadata["modelcard_sha256"]["card.lib"] = "9"*64
    elif mutation == "empty_reference":
        arrays["validation_row_ids"] = np.array([], dtype=np.int64)
    elif mutation == "partial_reference":
        for key in ("validation_row_ids", "reference_ac", "reference_dc", "reference_dc_floor"):
            arrays[key] = arrays[key][:1]
        metadata["validated_strata"] = 1
    arrays["metadata_json"] = np.array(json.dumps(metadata))
    _write_npz(path, arrays)
    with pytest.raises(ValueError, match=match):
        load_current_jacobian(path, parent)


@pytest.mark.parametrize("mutation,match", [
    (None, None), ("perturbed", "differ from the frozen parent"),
    ("missing", "re-evaluated currents"), ("unknown", "unknown modelcard binding"),
])
def test_parent_current_binding_replaces_card_hashes_only_with_reproduced_rows(
        files: tuple[Path, Path, dict[str, Any]], mutation: str | None, match: str | None) -> None:
    """A regenerated card file is acceptable only if every label reproduces its parent row."""
    parent, path, arrays = files
    metadata = json.loads(str(arrays["metadata_json"]))
    metadata["modelcard_sha256"] = {"regenerated.lib": "9"*64}  # not a parent card hash
    metadata["modelcard_binding"] = "unknown" if mutation == "unknown" else "parent-currents"
    with np.load(parent) as source:
        rows = list(source["row_ids"])
        currents = source["outputs"][[rows.index(r) for r in arrays["row_ids"]], :3].copy()
    if mutation == "perturbed":
        currents[1, 0] += 1e-9
    if mutation != "missing":
        arrays["reevaluated_currents"] = currents
    arrays["metadata_json"] = np.array(json.dumps(metadata))
    _write_npz(path, arrays)
    if match is None:
        assert len(load_current_jacobian(path, parent).row_ids) == 3
    else:
        with pytest.raises(ValueError, match=match):
            load_current_jacobian(path, parent)


def test_loader_binds_completion_checksum(files: tuple[Path, Path, dict[str, Any]]) -> None:
    parent, path, _ = files
    with path.open("ab") as handle:
        handle.write(b"stale")
    with pytest.raises(ValueError, match="checksum"):
        load_current_jacobian(path, parent)


def test_closure_tolerance_uses_declared_resolution_without_projection() -> None:
    matrix = np.zeros((1, 4, 4), dtype=np.float64)
    matrix[0, 0, 0] = 3e-13
    with pytest.raises(ValueError, match="closure"):
        validate_jacobians(matrix, 1e-14)
    validate_jacobians(matrix, 1e-12)
    assert matrix[0, 0, 0] == 3e-13
    matrix[0, 0, 0] = 1e-6
    with pytest.raises(ValueError, match="closure"):
        validate_jacobians(matrix, 1e-12)


def test_selection_never_moves_holdout_rows() -> None:
    one_group = np.array([[0, .5, 0, 0], [1e-5, .5, 0, 0], [-1e-5, .5, 0, 0],
                          [-.2, .5, 0, 0], [.2, 0, 0, 0], [.5, .5, 0, 0]])
    arrays = dict(inputs=np.tile(one_group, (3, 1)), outputs=np.zeros((18, 6)),
                  geometry=np.repeat([[2, 16e-9, 300.15], [3, 16e-9, 300.15], [4, 16e-9, 300.15]], 6, axis=0),
                  row_ids=np.arange(18)+100, split_partition=np.repeat(np.arange(3), 6),
                  split_rank=np.tile(np.arange(6), 3))
    arrays["outputs"][[5, 11, 17], 0] = 1e-3
    original = arrays["split_partition"].copy()
    selected, validated = select_rows(arrays, np.zeros(18), "nmos", 1, 42)
    np.testing.assert_array_equal(np.sort(selected), np.arange(18))
    np.testing.assert_array_equal(validated, selected)
    np.testing.assert_array_equal(arrays["split_partition"], original)
    np.testing.assert_array_equal(bias_regimes(one_group, arrays["outputs"][:6], "nmos"), np.arange(6))
    arrays["split_partition"][1] = 1
    with pytest.raises(ValueError, match="leaks a geometry group"):
        select_rows(arrays, np.zeros(18), "nmos", 1, 42)


class Evaluator:
    """A passive five-node network tests actual Schur elimination and ordering."""

    def __init__(self) -> None:
        self.nodes: dict[str, float] = {}
        self.full = np.zeros((5, 5))
        for left, right, conductance in ((2, 4, 2.0), (0, 4, 3.0), (1, 3, 4.0)):
            self.full[left, left] += conductance
            self.full[right, right] += conductance
            self.full[left, right] -= conductance
            self.full[right, left] -= conductance
        self._sim = SimpleNamespace(terminal_indices=[0, 1, 2, 3], internal_indices=[4],
                                    node_names=["s", "e", "d", "g", "di"],
                                    jacobian_resist=self.full, jacobian_react=np.zeros((5, 5)))
        self.missing = False

    def eval_dc(self, nodes: dict[str, float]) -> dict[str, float]:
        self.nodes = nodes
        return dict(id=-1e-4, ig=0., **{"is": 1e-4, "ie": 0.})

    def _read_opvar(self, name: str, alias: str) -> float | None:
        return None if self.missing else 0.0

    def _build_full_jacobian(self, sim: Any, values: np.ndarray) -> np.ndarray:
        return values

    _schur_condense = staticmethod(Instance._schur_condense)


def test_strict_extraction_maps_terminals_condenses_internal_and_uses_source_frame() -> None:
    instance = Evaluator()
    currents, matrix = strict_current_jacobian(instance, np.array([1.1, 1.2, 1., .9]))
    np.testing.assert_allclose(list(instance.nodes.values()), [.1, .2, 0, -.1], atol=1e-15)
    np.testing.assert_allclose(matrix, _matrix())
    assert currents[0] > 0


@pytest.mark.parametrize("mode", ["singular", "opvar"])
def test_strict_extraction_rejects_silent_fallbacks(mode: str) -> None:
    instance = Evaluator()
    if mode == "singular":
        instance.full[4, 4] = 0
    else:
        instance.missing = True
    with pytest.raises(ValueError, match="singular|opvar"):
        strict_current_jacobian(instance, np.array([.1, .2, 0, 0]))


def test_geometry_worker_preserves_warm_start_order_and_global_positions(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import prepare_current_jacobian_data as generator
    from tests.common import base

    card = tmp_path/"card.lib"
    card.write_text("unit modelcard identity")
    monkeypatch.setitem(generator.TECH_CONFIGS, "tsmc5", SimpleNamespace(
        resolve_modelcard=lambda *args: card, get_model_name=lambda *args: "unit", tfin=5e-9))
    instances = []
    def create(*args: Any) -> tuple[None, Any, Any]:
        instance = SimpleNamespace(total=0.)
        instances.append(instance)
        return None, instance, SimpleNamespace(as_array=lambda: np.zeros(12))
    def evaluate(instance: Any, voltages: np.ndarray, *args: Any) -> tuple[np.ndarray, np.ndarray]:
        instance.total += voltages[0]
        return np.array([1e-4, 0, -1e-4, 0]), _matrix()*instance.total
    def reference(*args: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        matrix = args[4]
        return matrix, np.repeat(matrix[None], 2, axis=0), np.full((2, 4, 4), 1e-12)
    monkeypatch.setattr(generator, "_create_model_and_instance", create)
    monkeypatch.setattr(generator, "strict_current_jacobian", evaluate)
    monkeypatch.setattr(generator, "validate_reference", reference)
    monkeypatch.setattr(base, "bake_inst_params", lambda *args: None)
    job = dict(tech="tsmc5", device="nmos", variant="lvt", group_index=5, evidence=str(tmp_path),
        geometry=np.array([2, 16e-9, 300.15]+[0.]*12), parent_card_hashes={_sha256(card)},
        inputs=np.array([[.1, .2, 0, 0], [.2, .2, 0, 0], [.3, .2, 0, 0]]),
        currents=np.tile([1e-4, 0, 0], (3, 1)), row_ids=np.array([90, 20, 70]),
        parent_indices=np.array([9, 2, 7]), label_positions=np.array([4, 1, 8]),
        validation_positions=np.array([-1, 2, 0]), conductance_floor=1e-12,
        reference_rtol=.01, dc_steps=(1e-5, 5e-6), modelcard_binding="sha256")
    first, second = list(generator.evaluate_groups([job, job], 1))
    assert instances[0] is not instances[1]
    np.testing.assert_array_equal(first["labels"], second["labels"])
    np.testing.assert_array_equal(first["label_positions"], [4, 1, 8])
    np.testing.assert_allclose(first["labels"], np.stack([_matrix()*value for value in (.1, .3, .6)]))
    assert [entry[0] for entry in first["validation"]] == [2, 0]


def test_geometry_workers_reject_invalid_count() -> None:
    from scripts.prepare_current_jacobian_data import evaluate_groups
    with pytest.raises(ValueError, match="workers must be positive"):
        list(evaluate_groups([], 0))
