"""Harness fixes may reuse training only with exact numerical source identity."""
from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from scripts.v710_regate_manifest import validate_dataset_source


def commit(root: Path, message: str) -> str:
    subprocess.run(["git", "add", "."], cwd=root, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
                    "commit", "-qm", message], cwd=root, check=True, capture_output=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


@pytest.fixture
def source_repo(tmp_path: Path) -> tuple[Path, str]:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    for name in ("pycircuitsim/solver.py", "external_compact_models/neural_network/config.py",
                 "external_compact_models/bsim_cmg/pycmg/nn_generate.py",
                 "circuit_templates/L0_devices/device.spice.tmpl", "PDKs/ASAP7/card.pm",
                 "environment.yml"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original\n")
    return tmp_path, commit(tmp_path, "test: original numerical source")


def test_harness_change_requires_explicit_original_source(source_repo: tuple[Path, str]) -> None:
    root, source = source_repo
    (root / "tests").mkdir()
    (root / "tests/metric.py").write_text("fixed metric classification\n")
    (root / "external_compact_models/neural_network/README.md").write_text("campaign update\n")
    gate = commit(root, "test: harness and documentation correction")
    with pytest.raises(ValueError, match="does not match"):
        validate_dataset_source(root, {source}, gate)
    identity = validate_dataset_source(root, {source}, gate, source)
    assert identity["dataset_source_commit"] == source
    assert len(identity["model_source_sha256"]) == 64
    with pytest.raises(ValueError, match="does not match"):
        validate_dataset_source(root, {source, gate}, gate, source)


@pytest.mark.parametrize("changed", (
    "pycircuitsim/solver.py", "external_compact_models/neural_network/config.py",
    "external_compact_models/bsim_cmg/pycmg/nn_generate.py",
    "circuit_templates/L0_devices/device.spice.tmpl", "PDKs/ASAP7/card.pm", "environment.yml",
))
def test_changed_numerical_inputs_cannot_reuse_the_old_source(
    source_repo: tuple[Path, str], changed: str,
) -> None:
    root, source = source_repo
    (root / changed).write_text("changed numerical input\n")
    gate = commit(root, "test: mutate numerical source")
    with pytest.raises(ValueError, match="sources differ"):
        validate_dataset_source(root, {source}, gate, source)


def test_same_source_rejects_a_misleading_explicit_pin(source_repo: tuple[Path, str]) -> None:
    root, source = source_repo
    assert validate_dataset_source(root, {source}, source) == {}
    with pytest.raises(ValueError, match="declared dataset source"):
        validate_dataset_source(root, {source}, source, "0" * 40)


def test_corrected_runtime_is_an_explicit_separate_arm(
    source_repo: tuple[Path, str],
) -> None:
    root, source = source_repo
    (root / "pycircuitsim/solver.py").write_text("corrected transient integration\n")
    gate = commit(root, "test: corrected evaluation runtime")
    with pytest.raises(ValueError, match="sources differ"):
        validate_dataset_source(root, {source}, gate, source)
    identity = validate_dataset_source(root, {source}, gate, source, gate)
    assert identity["source_relationship"] == "distinct-evaluation-arm"
    assert identity["training_source_sha256"] != identity["evaluation_source_sha256"]
    assert "model_source_sha256" not in identity
    assert identity["dataset_source_commit"] == source
    assert identity["evaluation_runtime_commit"] == gate
    for commits, data_pin, runtime_pin, message in (
        ({source, gate}, source, gate, "one explicit dataset source"),
        ({source}, None, gate, "one explicit dataset source"),
        ({source}, gate, gate, "one explicit dataset source"),
        ({source}, source, source, "runtime pin does not match"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_dataset_source(root, commits, gate, data_pin, runtime_pin)


def test_distinct_arm_report_does_not_claim_source_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from scripts import v730_docs_build as docs

    label = "V7.7.2 models / audited runtime 2026-09-12"
    campaign = tmp_path / "results/v772_eval_20260912_full_clean"
    campaign.mkdir(parents=True)
    (campaign / "campaign_manifest.json").write_text(json.dumps({
        "source_relationship": "distinct-evaluation-arm",
        "dataset_source_commit": "a" * 40, "source_commit": "b" * 40,
        "evaluation_runtime_commit": "b" * 40,
        "training_source_sha256": "c" * 64, "evaluation_source_sha256": "d" * 64,
        "job_count": 600, "checkpoint_sha256": {},
    }))
    monkeypatch.setattr(docs, "ROOT", tmp_path)
    monkeypatch.setitem(docs.REPORT_PASS, "dnf", label)
    text = docs.campaign_provenance("dnf")
    assert "a" * 40 in text and "b" * 40 in text
    assert "c" * 64 in text and "d" * 64 in text
    assert "identical model/runtime/template" not in text


def test_fresh_training_on_preserved_data_keeps_generation_and_training_separate(
    source_repo: tuple[Path, str],
) -> None:
    root, generation = source_repo
    (root / "external_compact_models/neural_network/config.py").write_text("new architecture\n")
    training = commit(root, "test: new model trained on preserved data")
    identity = validate_dataset_source(
        root, {generation}, training, generation, training, training,
    )
    assert identity["dataset_source_commit"] == generation
    assert identity["training_source_commit"] == training
    assert identity["training_source_sha256"] == identity["evaluation_source_sha256"]
    assert identity["dataset_source_sha256"] != identity["training_source_sha256"]
    with pytest.raises(ValueError, match="requires a distinct"):
        validate_dataset_source(root, {training}, training, training, None, training)
