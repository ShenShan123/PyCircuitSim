"""Contracts for the campaign report tools (V7.7.6 case matrix)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from campaign_case_matrix import cell_text  # noqa: E402


def _row(status: str, nrmse: float | None = None) -> dict:
    metrics = {} if nrmse is None else {"nrmse_pct": nrmse}
    return {"status": status, "metrics": metrics}


def test_error_rows_keep_their_slot_but_never_enter_the_median() -> None:
    """Methodology §5: an ERROR row stays in the denominator, not the numbers.

    An unconverged row's recovered metrics must not pull the median; its count
    is shown instead, and a case with no converged row reads ``E``.
    """
    rows = [_row("diagnostic", 1.0), _row("diagnostic", 3.0),
            _row("error", 900.0), _row("fail", 2.0)]
    assert cell_text(rows) == "2.00 1E 1F"
    assert cell_text([_row("error", 5.0), _row("error")]) == "E"
    assert cell_text([_row("pass")]) == "—"
    assert cell_text(None) == "…"


def test_sram_gate_rows_use_their_worst_lobe_nrmse() -> None:
    row = {"status": "pass", "metrics": {"worst_nrmse_pct": 6.1}}
    assert cell_text([row]) == "6.10"


def test_matrix_is_structured_as_l0_to_l4_level_evaluations() -> None:
    """Each case sits under its template level; an unleveled suite is fatal.

    A level summary pools the level's rows, so an all-ERROR level reads as a
    0% converged share rather than disappearing from the table.
    """
    import pytest
    from campaign_case_matrix import render

    cells = {
        ("dnf", "small", "TSMC5", "verify_nn_multi_tech_dc"): [_row("pass", 1.0)],
        ("dnf", "small", "TSMC5",
         "verify_circuit_topologies__ldo_regulator"): [_row("error", 3.0)],
    }
    text = render(cells, "t")
    assert (text.index("## L0") < text.index("| device_dc |")
            < text.index("## L4") < text.index("| ldo_regulator |"))
    level4 = text[text.index("## L4"):]
    assert "| TSMC5 | — · 0% |" in level4
    with pytest.raises(SystemExit, match="without a level"):
        render({("dnf", "small", "TSMC5", "verify_unknown"): []}, "t")


def test_archived_tier_may_contain_jobs_from_two_original_manifests(tmp_path: Path) -> None:
    """SRAM and NAND share L2 but retain distinct evidence and verdicts."""
    import hashlib
    import json

    import pytest
    from campaign_case_matrix import collect

    directory = tmp_path / "L2_stages/dnf/small/tsmc5"
    directory.mkdir(parents=True)
    for role, suite in (("gates", "verify_circuit_sram_snm"),
                        ("diagnostics", "verify_circuit_topologies__nand2")):
        manifest = tmp_path / "evidence" / role / "campaign_manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"job_count": 1, "role": role}))
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        log = directory / f"{suite}.omp1.log"
        log.write_text(f"===V710_PROVENANCE sha256={digest}===\n"
                       '===PYCIRCUITSIM_GATE_RESULT {"status":"pass"}===\n'
                       "===V710_DONE rc=0===\n")

    assert len(collect([tmp_path], partial=False)) == 2
    log.unlink()
    with pytest.raises(SystemExit, match="log count mismatch"):
        collect([tmp_path], partial=False)


def test_new_tier_report_keeps_errors_and_excludes_unrequested_gates() -> None:
    from scripts.v710_regate_collect import render

    sram = {"TSMC5": {"omp1": {"rc": "1", "status": "ERROR"}}}
    data = {"dnf": {"small": {"verify_circuit_sram_snm": sram}}}
    report = render(data, "L2_stages")
    assert "L2_stages" in report
    assert "| tech | sram_snm |" in report
    assert "| TSMC5 | ERROR |" in report
    assert "0/1" in report
    assert "ring_osc" not in report
