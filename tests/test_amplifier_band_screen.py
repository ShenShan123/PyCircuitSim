"""The amplifier-band screen must score only the pair-uncancelled current error.

Matched input pairs cancel any current error common to both devices; the
open-loop offset that broke the Miller AC gate is the error *difference* across
the pair's Vds mismatch divided by gm. These tests pin that meaning, and the
fail-closed CLI that keeps a typo from shrinking the screened set.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.screen_amplifier_band import (  # noqa: E402
    PAIR_STEP_V, VDS_STEP_V, band_metrics, main, summarize,
)

VDS = np.arange(0.15, 0.6 + 1e-12, VDS_STEP_V)
GM = np.full(VDS.shape, 5e-6)
GDS = np.full(VDS.shape, 1e-7)
ID = 1e-6 + GDS * VDS


def _metrics(id_nn: np.ndarray, gds_nn: np.ndarray) -> dict:
    return band_metrics(VDS, id_nn, ID, GM, GM, gds_nn, GDS)


def test_common_current_error_cancels_in_the_pair_offset() -> None:
    # A 5% Id error that does not depend on Vds is what a matched pair rejects:
    # it must not register as offset even though the Id error is large.
    m = _metrics(1.05 * 1e-6 + GDS * VDS, GDS)
    pairs = m["pair_offset_v"][np.isfinite(m["pair_offset_v"])]
    assert np.all(m["rel_id"] > 0.03)
    assert np.max(pairs) < 1e-12


def test_gds_error_becomes_input_offset_over_the_pair_step() -> None:
    # A 50% gds error over a 30 mV pair mismatch is 0.5*gds*30 mV of current,
    # i.e. 0.5 * 1e-7 * 0.03 / 5e-6 = 300 µV input-referred.
    gds_nn = 1.5 * GDS
    m = _metrics(1e-6 + gds_nn * VDS, gds_nn)
    pairs = m["pair_offset_v"][np.isfinite(m["pair_offset_v"])]
    np.testing.assert_allclose(pairs, 0.5 * 1e-7 * PAIR_STEP_V / 5e-6, rtol=1e-9)
    np.testing.assert_allclose(m["rel_gds"], 0.5, rtol=1e-9)
    # The last pair_step of the curve has no partner and is not scored.
    assert np.count_nonzero(~np.isfinite(m["pair_offset_v"])) == int(round(PAIR_STEP_V / VDS_STEP_V))


def test_summary_reports_microvolts_and_ignores_unscored_points() -> None:
    gds_nn = 1.5 * GDS
    s = summarize([_metrics(1e-6 + gds_nn * VDS, gds_nn)])
    assert s["pair_offset_uv"]["median"] == pytest.approx(300.0, rel=1e-9)
    assert s["pair_offset_uv"]["n"] == VDS.size - int(round(PAIR_STEP_V / VDS_STEP_V))
    assert s["gds_rel_err_signed_median"] == pytest.approx(0.5, rel=1e-9)


def test_pair_step_must_be_a_grid_multiple() -> None:
    with pytest.raises(ValueError):
        band_metrics(VDS, ID, ID, GM, GM, GDS, GDS, pair_step=0.0123)


@pytest.mark.parametrize("argv", [
    ["--level", "75", "--size", "medium", "--tech", "TSMC9", "--output", "results/x.json"],
    ["--level", "75", "--size", "medium", "--device", "nfet", "--output", "results/x.json"],
    ["--level", "75", "--size", "medium", "--tech", "TSMC5,TSMC5", "--output", "results/x.json"],
    ["--level", "74", "--size", "medium", "--output", "results/x.json"],
    ["--level", "75", "--size", "huge", "--output", "results/x.json"],
    ["--level", "75", "--size", "medium", "--output", "/tmp/outside_results.json"],
    ["--level", "75", "--size", "medium", "--checkpoint-dir", "/nonexistent",
     "--tech", "TSMC5", "--device", "nmos", "--output", "results/x.json"],
])
def test_cli_rejects_invalid_selection_before_running(argv: list) -> None:
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
