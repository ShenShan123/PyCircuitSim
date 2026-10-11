"""The fair comparison must retain its complete matrix and resource policy."""

from __future__ import annotations

from pathlib import Path
import json
import sys

import pytest

from scripts import encoder_decoder_campaign as campaign


def test_inventory_covers_four_scales_and_both_polarities_with_pilot_reuse() -> None:
    inventory = campaign.training_inventory()
    assert len(inventory) == len({job.name for job in inventory}) == 80
    expected = {
        (arm, size, tech, device)
        for arm in ("encoder-decoder", "decoder-only")
        for size in ("small", "medium", "large", "xl")
        for tech in ("tsmc5", "tsmc6", "tsmc7", "tsmc12", "tsmc16")
        for device in ("nmos", "pmos")
    }
    assert {(job.arm, job.size, job.tech, job.device) for job in inventory} == expected
    assert all(job.tech == "tsmc5" and job.size == "small" for job in inventory[:4])
    for job in inventory:
        command = campaign.training_command(job, "/env/python", Path("/data"))
        assert "--max-rows" not in command and "--epochs" not in command
        assert "--overwrite" not in command
        assert command[command.index("--transformer-architecture") + 1] == job.arm


@pytest.mark.parametrize(("occupants", "memory", "available"), (
    ("12345\n", "100\n", False),
    ("", "600\n", False),
    ("", "499\n", True),
))
def test_busy_gpu_is_never_claimed(
    occupants: str, memory: str, available: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def query(command: list[str], **kwargs: object) -> str:
        return occupants if "--query-compute-apps=pid" in command else memory
    monkeypatch.setattr(campaign.subprocess, "check_output", query)
    assert campaign.idle_gpu("GPU-existing") is available


def test_full_gate_inventory_keeps_every_scale_and_thread_probe() -> None:
    pools = campaign.build_pools()
    for pool, lines in pools.items():
        selected = [line.split() for line in lines if line.split()[0] == "tff"]
        assert {parts[1] for parts in selected} == set(campaign.SIZES)
        assert {parts[2].lower() for parts in selected} == set(campaign.TECHS)
        assert all(parts[4] == "1" for parts in selected) if pool != "clean" else (
            {parts[4] for parts in selected} == {"1", "2", "4"}
        )


def test_dispatch_removes_inherited_knobs_and_resumes_across_terminals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(campaign.jobs, "STATE", tmp_path)
    monkeypatch.setattr(campaign.jobs, "assert_source", lambda commit: None)
    monkeypatch.setenv("PYCIRCUITSIM_NN_AR_CACHE", "1")
    monkeypatch.setenv("TERM", "terminal-one")
    command = [sys.executable, "-c", (
        "import os; print(os.environ.get('PYCIRCUITSIM_NN_AR_CACHE', 'unset'))"
    )]
    campaign.run_job("flags-off", command, campaign.campaign_environment(), "a" * 40)
    record_path = tmp_path / "jobs/flags-off.json"
    record = json.loads(record_path.read_text())
    assert Path(record["log"]).read_text().strip() == "unset"
    assert "TERM" not in record["environment"]
    monkeypatch.setenv("TERM", "terminal-two")
    campaign.run_job("flags-off", command, campaign.campaign_environment(), "a" * 40)
    assert json.loads(record_path.read_text()) == record
