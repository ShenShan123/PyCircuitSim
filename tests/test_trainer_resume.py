"""Full-state trainer resume (V7.8.0).

Large and XL encoder-decoder jobs run for more than a day on a server that is
shut down without warning. A job that restarts from scratch after every
shutdown never finishes, so the trainer writes a resume file after each epoch.
Resume exists only to finish the *same* run: if continuing changes a single
bit of the selected checkpoint, a resumed bundle is a different model with
the same name. These tests therefore interrupt one run at the points a
SIGKILL can land and require the final ``_best.pt`` to be byte-identical to
an uninterrupted run with the same seed. They also require a refusal
whenever the run being resumed is not the run being continued.

The CUDA gates (device loader, fused AdamW, two jobs per GPU) are campaign
evidence under ``results/v780_campaign``; this is their collected CPU twin.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "external_compact_models"))

from neural_network.config import TransformerConfig
from neural_network.models.encoder_decoder import parameter_matched_config
from neural_network.training import trainer
from neural_network.utils.seed import set_seed

FULL_COLUMNS = ["i_d", "i_g", "i_b", "qd", "qg", "qb"]
N_ROWS = 64
PREFIX = "tsmc5_tff_medium_nmos"
NUM_TECH_CODES = 2


class _Killed(Exception):
    """Stands in for a SIGKILL: the process ends with no cleanup."""


def _write_dataset(root: Path) -> Path:
    rng = np.random.default_rng(780)
    data_path = root / "tsmc5_dnf_nmos.npz"
    np.savez(
        data_path,
        inputs=rng.uniform(-0.5, 0.5, size=(N_ROWS, 4)),
        geometry=np.column_stack([
            np.full(N_ROWS, 2.0), np.full(N_ROWS, 16e-9),
            np.full(N_ROWS, 300.15), np.zeros((N_ROWS, 12)),
        ]),
        outputs=np.column_stack([
            rng.normal(scale=1e-4, size=(N_ROWS, 3)),
            rng.normal(scale=1e-15, size=(N_ROWS, 3)),
        ]),
        meta_output_columns=np.asarray(FULL_COLUMNS),
        sample_class=np.zeros(N_ROWS, dtype=np.int8),
    )
    data_path.with_suffix(".npz.complete").write_text(json.dumps({
        "dataset": data_path.name,
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "source_commit": "a" * 40,
        "source_dirty": False,
    }))
    return data_path


@pytest.fixture
def data_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        "neural_network.data.tech_labels.get_or_build_tech_variant_labels",
        lambda *_args, **_kwargs: np.zeros(N_ROWS, dtype=int),
    )
    monkeypatch.setattr(trainer, "_NUM_WORKERS", 1)
    # The campaign's loader; CPU "auto" would pick the non-resumable DataLoader.
    monkeypatch.setenv("BSIMAR_LOADER", "device")
    return _write_dataset(tmp_path)


def _config(lr: float = 8e-4) -> TransformerConfig:
    # Dropout and tech-embedding dropout make every epoch draw from the RNG,
    # so a resume that restored the weights but not the generators would
    # diverge on the very next batch.
    baseline = TransformerConfig(
        batch_size=8, d_model=8, nhead=2, num_layers=2, dim_feedforward=16,
        dropout=0.2, max_epochs=8, patience=3, lr=lr,
    )
    return parameter_matched_config(baseline, NUM_TECH_CODES)


def _train(data_path: Path, checkpoint_dir: Path, monkeypatch: pytest.MonkeyPatch,
           *, resume: bool = False, lr: float = 8e-4, swa_mode: str = "ema") -> None:
    """One trainer process: the CLI seeds before every launch."""
    monkeypatch.setattr(trainer, "CHECKPOINT_DIR", checkpoint_dir)
    set_seed(42)
    trainer.train_transformer(
        str(data_path), save_prefix=PREFIX, config=_config(lr),
        device_str="cpu", num_tech_codes=NUM_TECH_CODES, p_unknown=0.3,
        tech_scope="tsmc5", split_mode="random", swa_mode=swa_mode,
        resume=resume,
    )


def _killing_writer(schedule: Dict[int, str], seen: list) -> Callable:
    """Kill the trainer around the resume write of the scheduled epochs.

    "before" lands between the epoch's _best.pt save and its state write, so
    the resume file is one epoch older than _best.pt; "after" lands just past
    the write, at the start of the next epoch.
    """
    real = trainer._write_resume_state

    def writer(path: Path, state: dict) -> None:
        how = schedule.pop(state["epoch"], None)
        if how == "before":
            on_disk = (path.parent / f"{PREFIX}_best.pt").read_bytes()
            seen.append(on_disk != _saved_best(path))
            raise _Killed
        real(path, state)
        if how == "after":
            raise _Killed

    return writer


def _saved_best(path: Path) -> bytes:
    if not path.exists():
        return b""
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state["best_checkpoint"].numpy().tobytes()


def _marker(checkpoint_dir: Path) -> dict:
    return json.loads((checkpoint_dir / f"{PREFIX}_best.pt.complete").read_text())


@pytest.mark.parametrize("schedule", [
    {2: "after"},
    {2: "before"},
    {1: "after", 3: "before"},
], ids=["killed-after-state-write", "killed-between-best-and-state", "killed-twice"])
def test_resumed_run_selects_the_identical_checkpoint(
    data_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    schedule: Dict[int, str],
) -> None:
    control, interrupted = tmp_path / "control", tmp_path / "interrupted"
    _train(data_path, control, monkeypatch)

    seen: list = []
    kills = len(schedule)
    monkeypatch.setattr(trainer, "_write_resume_state", _killing_writer(dict(schedule), seen))
    launches = 0
    while True:
        try:
            _train(data_path, interrupted, monkeypatch, resume=launches > 0)
            break
        except _Killed:
            launches += 1
    assert launches == kills
    # A "before" kill must really leave a newer _best.pt than the resume state;
    # otherwise this case would not exercise the restore it exists to test.
    assert all(seen)

    expected = (control / f"{PREFIX}_best.pt").read_bytes()
    assert (interrupted / f"{PREFIX}_best.pt").read_bytes() == expected
    reference, resumed = _marker(control)["training"], _marker(interrupted)["training"]
    assert [entry["after_epoch"] for entry in resumed.pop("resumes")] == sorted(
        epoch if how == "after" else epoch - 1 for epoch, how in schedule.items())
    for volatile in ("wall_seconds",):
        reference.pop(volatile), resumed.pop(volatile)
    assert resumed == reference
    assert not trainer.resume_state_path(PREFIX).exists()


def test_resume_restores_the_selected_checkpoint_before_training(
    data_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kill between the best save and the state write leaves a newer
    _best.pt. On CPU the rerun epoch re-saves identical bytes, which would
    hide a stale file; on a GPU whose rerun is not bit-identical it would
    ship. So the restore must happen before the first resumed batch."""
    monkeypatch.setattr(trainer, "_write_resume_state", _killing_writer({2: "before"}, []))
    with pytest.raises(_Killed):
        _train(data_path, tmp_path, monkeypatch)
    selected = _saved_best(trainer.resume_state_path(PREFIX))
    assert (tmp_path / f"{PREFIX}_best.pt").read_bytes() != selected

    real_epoch = trainer._epoch_train
    checked: list = []

    def first_epoch(*args: object, **kwargs: object) -> object:
        if not checked:
            checked.append((tmp_path / f"{PREFIX}_best.pt").read_bytes() == selected)
        return real_epoch(*args, **kwargs)

    monkeypatch.setattr(trainer, "_epoch_train", first_epoch)
    _train(data_path, tmp_path, monkeypatch, resume=True)
    assert checked == [True]


def test_completed_run_leaves_no_resume_file(
    data_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _train(data_path, tmp_path / "run", monkeypatch)
    assert "resumes" not in _marker(tmp_path / "run")["training"]
    assert not (tmp_path / "run" / f"{PREFIX}_resume.pt").exists()


def test_resume_refuses_a_changed_training_argument(
    data_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trainer, "_write_resume_state", _killing_writer({2: "after"}, []))
    with pytest.raises(_Killed):
        _train(data_path, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="identity changed.*lr"):
        _train(data_path, tmp_path, monkeypatch, resume=True, lr=4e-4)


def test_resume_refuses_modes_it_does_not_cover(
    data_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="SWA"):
        _train(data_path, tmp_path, monkeypatch, resume=True, swa_mode="swa")


def test_dataloader_runs_offer_no_resume_point(
    data_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recreated DataLoader re-draws its worker seed, so resume would drift."""
    monkeypatch.setenv("BSIMAR_LOADER", "torch")
    writes: list = []
    monkeypatch.setattr(trainer, "_write_resume_state", lambda path, state: writes.append(path))
    _train(data_path, tmp_path, monkeypatch)
    assert writes == []
    with pytest.raises(FileNotFoundError, match="no resume state"):
        _train(data_path, tmp_path, monkeypatch, resume=True)
