"""Coverage must not silently change the transform or expand runtime support."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_compact_models"))

from neural_network.data.contracts import FULL_TERMINAL_OUTPUT_COLUMN_ORDER
from neural_network.data.dataset import load_and_split_bsimar
from neural_network.training import trainer


def test_frozen_normalization_survives_changed_label_distribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(8)
    arrays = dict(
        inputs=rng.uniform(-.5, .5, (60, 4)),
        geometry=np.column_stack([np.repeat([2, 3, 4], 20), np.full(60, 16e-9),
                                  np.full(60, 300.15), np.zeros((60, 12))]),
        outputs=rng.uniform(1e-7, 1e-5, (60, 6)),
        meta_output_columns=np.asarray(FULL_TERMINAL_OUTPUT_COLUMN_ORDER),
        row_ids=np.arange(60), split_partition=np.repeat([0, 1, 2], 20),
        split_rank=np.tile(np.arange(20), 3),
    )
    monkeypatch.setattr("neural_network.eval.loo_labels.get_or_build_tech_variant_labels",
                        lambda *args, **kwargs: np.zeros(60, dtype=int))
    parent = tmp_path / "parent.npz"
    np.savez(parent, **arrays)
    _, _, _, normalizer = load_and_split_bsimar(str(parent), "nmos")
    frozen = tmp_path / "control_norm.npz"
    normalizer.stats.save(str(frozen))
    arrays["outputs"] *= 10
    candidate = tmp_path / "candidate.npz"
    np.savez(candidate, **arrays)
    train, _, _, restored = load_and_split_bsimar(
        str(candidate), "nmos", normalization_from=str(frozen),
    )
    for name in ("input_mean", "input_std", "input_min", "input_max",
                 "output_mean", "output_std", "asinh_scale"):
        np.testing.assert_array_equal(getattr(restored.stats, name), getattr(normalizer.stats, name))
    np.testing.assert_allclose(train.outputs, normalizer.normalize_outputs(arrays["outputs"][:20]), rtol=1e-6)
    with pytest.raises(ValueError, match="changed drain scale"):
        load_and_split_bsimar(str(candidate), "nmos", normalization_from=str(frozen), id_asinh_scale=1e-7)
    arrays["inputs"][0, 0] = 2
    np.savez(candidate, **arrays)
    with pytest.raises(ValueError, match="widen"):
        load_and_split_bsimar(str(candidate), "nmos", normalization_from=str(frozen))


@pytest.mark.parametrize("defect", ["dataset_hash", "checkpoint", "normalization_name"])
def test_frozen_control_requires_complete_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str,
) -> None:
    norm, checkpoint = tmp_path / "control_norm.npz", tmp_path / "control_best.pt"
    norm.write_bytes(b"normalization")
    checkpoint.write_bytes(b"checkpoint")
    marker = dict(normalization=norm.name, normalization_sha256=hashlib.sha256(norm.read_bytes()).hexdigest(),
                  checkpoint=checkpoint.name, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  dataset_sha256="a" * 64)
    if defect == "dataset_hash":
        del marker["dataset_sha256"]
    elif defect == "checkpoint":
        checkpoint.unlink()
    else:
        marker["normalization"] = "different_norm.npz"
    checkpoint.with_suffix(".pt.complete").write_text(json.dumps(marker))
    monkeypatch.setattr(trainer, "_full_terminal_dataset_provenance", lambda _: {"dataset_sha256": "a" * 64})
    with pytest.raises(ValueError, match="checksum|complete"):
        trainer.train_directnet("unused.npz", normalization_from=str(norm))
