"""The signed-origin counterexample and all 648 comparison slots stay mandatory."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from scripts import screen_origin_candidate as origin


def _arrays() -> dict[str, np.ndarray]:
    return dict(current=np.zeros((648, 4), dtype=np.float64),
                conductance=np.ones((648, 4, 4), dtype=np.float64),
                capacitance=np.zeros((648, 4, 4), dtype=np.float64))


def _manifest() -> dict[str, Any]:
    return dict(contract=origin.REFERENCE_CONTRACT, status="COMPLETE", points=648,
                rows=origin.inventory(), terminal_order=["d", "g", "s", "b"],
                current_convention="positive-leaving", ac_frequency_hz=origin.AC_FREQUENCY_HZ)


def test_inventory_retains_interpolated_signed_origin_for_both_polarities() -> None:
    rows = origin.inventory()
    assert len(rows) == 648
    for tech in ("TSMC5", "TSMC12"):
        for device in ("nmos", "pmos"):
            group = [row for row in rows if row["tech"] == tech and row["device"] == device]
            assert len(group) == 162
            interpolated = [row for row in group if row["geometry"] == "interpolated"]
            assert len(interpolated) == 81
            assert all(row["L"] == 18e-9 and row["NFIN"] == 3 for row in interpolated)
            assert {row["temp_c"] for row in interpolated} == set(origin.TEMPERATURES)
            assert {row["vd"] for row in interpolated} == set(origin.DRAINS)
            assert all(row["vg"] >= 0 if device == "nmos" else row["vg"] <= 0 for row in group)


@pytest.mark.parametrize("mutation", ["missing", "interpolated", "nonfinite", "float32", "sign"])
def test_reference_contract_rejects_scope_or_numeric_damage(mutation: str) -> None:
    manifest, arrays = _manifest(), _arrays()
    if mutation == "missing":
        arrays["current"] = arrays["current"][:-1]
    elif mutation == "interpolated":
        manifest["rows"][81] = manifest["rows"][0]
    elif mutation == "nonfinite":
        arrays["conductance"][0, 0, 0] = np.nan
    elif mutation == "float32":
        arrays["capacitance"] = arrays["capacitance"].astype(np.float32)
    else:
        manifest["current_convention"] = "incoming"
    with pytest.raises(ValueError):
        origin.validate_reference_payload(manifest, arrays)


def test_interpolated_new_negative_gds_cannot_hide_in_good_average() -> None:
    rows, reference = origin.inventory(), _arrays()
    predictions = {name: copy.deepcopy(reference) for name in ("control", "candidate")}
    index = next(index for index, row in enumerate(rows) if row["tech"] == "TSMC5" and row["device"] == "nmos"
                 and row["geometry"] == "interpolated" and row["gate_fraction"] == 1 and row["vd"] == 1e-5)
    predictions["candidate"]["conductance"][index, 0, 0] = -1
    report = origin.summarize(rows, reference, predictions, 1e-9)
    assert report["status"] == "REJECTED"
    assert report["points"] == 648
    assert report["new_negative_on_state_gds_points"] == 1
    assert report["failures"][0]["L"] == 18e-9
    assert report["qualification_passed"] is False
    assert report["convergence"].startswith("NOT_APPLICABLE")


def test_unresolved_slope_is_reported_without_fabricated_relative_error() -> None:
    rows, reference = origin.inventory(), _arrays()
    reference["conductance"] *= 1e-12
    predictions = {name: copy.deepcopy(reference) for name in ("control", "candidate")}
    predictions["candidate"]["conductance"] *= -1
    report = origin.summarize(rows, reference, predictions, 1e-9)
    assert report["status"] == "REJECTED"
    assert all(group["predictions"]["candidate"]["on_gds_max_relative_error"] is None for group in report["groups"])
    assert all(group["resolved_on_gds_points"] == 0 for group in report["groups"])
    assert report["qualification_passed"] is False
    assert all("no resolved" in reason for reason in report["rejection_reasons"])


def test_reference_cache_is_bound_to_source_and_artifact_checksums(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path/"reference.json"
    osdi, ngspice, card = (tmp_path/name for name in ("model.osdi", "ngspice", "card.lib"))
    for artifact in (osdi, ngspice, card):
        artifact.write_text(artifact.name)
    monkeypatch.setattr(origin, "OSDI_PATH", osdi)
    monkeypatch.setattr(origin, "NGSPICE_BIN", str(ngspice))
    monkeypatch.setattr(origin, "source_snapshot", lambda: {"source.py": "a"*64})
    np.savez_compressed(path.with_suffix(".npz"), **_arrays())
    manifest = _manifest()
    manifest.update(array_sha256=origin._sha256(path.with_suffix(".npz")), source_sha256={"source.py": "a"*64},
                    osdi_sha256=origin._sha256(osdi), ngspice_sha256=origin._sha256(ngspice),
                    modelcard_sha256={str(card): origin._sha256(card)})
    path.write_text(json.dumps(manifest))
    Path(str(path)+".complete").write_text(json.dumps(dict(manifest_sha256=origin._sha256(path))))
    origin.load_reference(path)
    monkeypatch.setattr(origin, "source_snapshot", lambda: {"source.py": "b"*64})
    with pytest.raises(ValueError, match="evaluator source changed"):
        origin.load_reference(path)
    monkeypatch.setattr(origin, "source_snapshot", lambda: {"source.py": "a"*64})
    card.write_text("changed geometry bin")
    with pytest.raises(ValueError, match="modelcard changed"):
        origin.load_reference(path)


def test_reference_decks_use_shared_four_terminal_template(tmp_path: Path) -> None:
    row = origin.inventory()[0]
    bt = origin._bench(row)
    bias = origin.TerminalBias("origin", row["vd"], row["vg"], 0., 0.)
    _, deck, analysis = origin.render_terminal_ac_decks(bt, row["device"], bias, "s",
                                                      baked_lib=tmp_path/"unit.lib", level=75)
    assert "Four-terminal MOSFET characterization template" in deck
    assert "Vs s 0 DC=0 AC=1 0" in deck
    assert "ac lin 1" in analysis


def test_standalone_cli_does_not_import_the_separate_pycmg_tests_namespace() -> None:
    result = subprocess.run([sys.executable, str(Path(origin.__file__)), "--help"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "prepare" in result.stdout and "compare" in result.stdout
