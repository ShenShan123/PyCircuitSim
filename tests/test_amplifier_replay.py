"""The forced-OP replay must measure the circuit the solver would solve.

``scripts/replay_amplifier_ac.py`` predicts an NN operating-point move as one
Newton step from the NGSPICE operating point and linearizes AC there. If the
step used different stamps than the DC solver, or the AC linearization ignored
the forced operating point, its attribution would be wrong while looking
plausible. A linear circuit makes both answers exact.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pycircuitsim.parser import Parser  # noqa: E402
from scripts.replay_amplifier_ac import first_order_valid, forced_ac, newton_shift  # noqa: E402


def _circuit(tmp_path: Path, body: str) -> object:
    path = tmp_path / "deck.sp"
    path.write_text(f"* replay contract\n{body}\n.end\n")
    parser = Parser()
    parser.parse_file(str(path))
    return parser.circuit


def test_newton_shift_lands_on_the_exact_linear_solution(tmp_path: Path) -> None:
    circuit = _circuit(tmp_path, "V1 in 0 1\nR1 in mid 1k\nR2 mid 0 3k\nI1 mid 0 1e-4")
    # Exact: (1 - v)/1k = v/3k + 1e-4  ->  v = 0.675 V.
    shift = newton_shift(circuit, {"in": 1.0, "mid": 0.3, "0": 0.0})
    assert shift["mid"] == pytest.approx(0.675 - 0.3, rel=1e-9)
    assert shift["in"] == pytest.approx(0.0, abs=1e-12)  # source-held node never moves
    assert newton_shift(circuit, {"in": 1.0, "mid": 0.675, "0": 0.0})["mid"] == pytest.approx(0, abs=1e-12)


def test_forced_ac_linearizes_the_given_circuit(tmp_path: Path) -> None:
    circuit = _circuit(tmp_path, "V1 in 0 DC=0 AC=1 0\nR1 in out 1k\nC1 out 0 1n")
    frequencies = np.array([1e3, 159154.94309189535, 1e7])
    response = forced_ac(circuit, {"in": 0.0, "out": 0.0, "0": 0.0}, frequencies, "v(out)")
    expected = 1 / (1 + 1j * 2 * math.pi * frequencies * 1e3 * 1e-9)
    np.testing.assert_allclose(response, expected, rtol=1e-9)


def test_a_shift_beyond_the_supply_is_not_first_order() -> None:
    assert first_order_valid(0.2, 0.75)
    assert not first_order_valid(-0.9, 0.75)
    assert not first_order_valid(float("nan"), 0.75)
