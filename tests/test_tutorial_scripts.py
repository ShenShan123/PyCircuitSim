"""Contracts for the four root tutorial scripts (README stages 1-4).

The scripts are front ends: stage 1 calls the catalog harness and stages 2-4
forward a reduced option set to ``main.py``. These tests pin the two
properties the tutorial promises: stage 1 and stage 4 cover the same test
circuits, and no stage turns a failure or a bad selection into a green run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import evaluate_models
import generate_data
import main as workflow
import simulate_reference
import train_models
from tests.common.simple_circuit_catalog import cases
from tests.common.simple_circuit_harness import Trace


@pytest.fixture
def forwarded(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Capture the argv each wrapper hands to ``main.main``."""
    calls: list[list[str]] = []
    for module in (generate_data, train_models, evaluate_models):
        monkeypatch.setattr(module.workflow, "main",
                            lambda argv: calls.append(list(argv)) or 0)
    return calls


def test_stage_one_and_stage_four_default_to_the_same_circuits(
    forwarded: list[list[str]],
) -> None:
    """Every circuit simulated in stage 1 is scored by default in stage 4."""
    assert evaluate_models.main(["--tech", "tsmc5"]) == 0
    argv = forwarded[0]
    tiers = argv[argv.index("--tiers") + 1:]
    _, selected = workflow.select_cases(tiers, None, None)
    simulated = {case.case_id for case in cases()}

    assert tiers == ["L0_devices", "L1_primitives", "L2_stages", "L3_blocks", "L4_systems", "subcircuits"]
    assert simulated <= set(selected)


def test_evaluate_case_selection_is_split_by_group_without_dropping_names(
    forwarded: list[list[str]],
) -> None:
    evaluate_models.main(["--tech", "tsmc5", "--case", "ring_osc", "device_integrity", "nand2",
                          "--dry-run"])
    argv = forwarded[0]

    circuits = argv[argv.index("--circuit") + 1:argv.index("--dry-run")]
    suites = argv[argv.index("--device-suite") + 1:argv.index("--circuit")]
    assert circuits == ["ring_osc", "nand2"]
    assert suites == ["device_integrity"]
    assert "--tiers" not in argv


def test_stage_wrappers_forward_the_shared_run_selection(
    forwarded: list[list[str]],
) -> None:
    generate_data.main(["--tech", "tsmc5", "tsmc12", "--workers", "8"])
    train_models.main(["--tech", "tsmc5", "tsmc12", "--model", "direct", "transformer", "--gpus", "0", "2",
                       "--epochs", "3"])
    data, train = forwarded

    assert data[:2] == ["data", "--run-dir"] and data[2] == "results/tutorial"
    assert data[data.index("--tech") + 1:data.index("--workers")] == ["tsmc5", "tsmc12"]
    assert train[train.index("--gpus") + 1:train.index("--epochs")] == ["0", "2"]
    assert train[train.index("--model") + 1:train.index("--size")] == [
        "direct", "transformer"]


@pytest.mark.parametrize("module, argv", (
    (generate_data, ["--tech", "tsmc5", "tsmc5"]),
    (train_models, ["--tech", "tsmc5", "--size", "small", "small"]),
    (evaluate_models, ["--tech", "tsmc5", "--case", "opamp", "opamp"]),
    (evaluate_models, ["--tech", "tsmc5", "--case", "not_a_case"]),
    (simulate_reference, ["--tech", "tsmc5", "--case", "opamp", "opamp"]),
    (simulate_reference, ["--tech", "tsmc5", "--run-dir", "/tmp/outside"]),
    # Every NN model is per-technology, so no stage picks one by default.
    (generate_data, []),
    (train_models, ["--model", "direct"]),
    (evaluate_models, ["--case", "opamp"]),
    (simulate_reference, ["--case", "opamp"]),
))
def test_bad_selections_fail_before_any_work(
    module: object, argv: list[str], forwarded: list[list[str]],
) -> None:
    with pytest.raises(SystemExit) as raised:
        module.main(argv)

    assert raised.value.code == 2
    assert forwarded == []


def test_listing_cases_needs_no_technology(forwarded: list[list[str]]) -> None:
    """Listing names runs nothing, so it is the one mode without --tech."""
    assert evaluate_models.main(["--list"]) == 0
    assert "--list-cases" in forwarded[0] and "--tech" not in forwarded[0]


def test_reference_failure_is_reported_and_not_green(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """One failed NGSPICE analysis leaves an error row and a nonzero exit."""
    def fake(case, analysis, bench, corner, work_dir):
        if analysis.name == "pmos":
            raise RuntimeError("ngspice failed")
        trace = Trace("sweep", np.linspace(0.0, 1.0, 3), {"v(out)": np.ones(3)},
                      reference=True)
        return analysis, "* deck\n", trace

    monkeypatch.setattr(simulate_reference, "run_reference_analysis", fake)
    monkeypatch.setattr(simulate_reference, "plot_trace", lambda *args: None)
    monkeypatch.setattr(simulate_reference, "ROOT", tmp_path)

    code = simulate_reference.main(["--tech", "tsmc5", "--case", "source_follower",
                                    "--run-dir", "results/run"])

    root = tmp_path / "results/run/reference"
    summary = json.loads((root / "summary.json").read_text())
    assert code == 1
    assert [row["status"] for row in summary] == ["ok", "error"]
    assert {row["tier"] for row in summary} == {"L1_primitives"}
    assert "ngspice failed" in summary[1]["error"]
    assert (root / "L1_primitives/TSMC5/source_follower/nmos/trace.csv").is_file()
