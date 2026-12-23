"""Analytic checks on the dynamic prototype. Needs PyChrono (conda) and MoorDyn."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pychrono")
pytest.importorskip("moordyn")
SCRIPT = Path(__file__).parents[1] / "prototypes" / "hinged_row.py"


def run(tmp_path, *args):
    subprocess.run([sys.executable, SCRIPT, *map(str, args)], cwd=tmp_path, check=True, capture_output=True)
    return np.load(next(tmp_path.glob("out_*.npy")))


def test_heave_decay_period(tmp_path):
    d = run(tmp_path, "decay", 1, 5, 0.0005)
    z = d[:, 1] - 0.17
    i = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
    period = np.diff(d[i, 0]).mean()
    wn = np.sqrt(1000 * 9.81 * 6.25 / 500)
    zeta = 1500 / (2 * 500 * wn)
    assert period == pytest.approx(2 * np.pi / (wn * np.sqrt(1 - zeta**2)), rel=0.01)


def test_wind_force_reaches_the_mooring_and_hinges(tmp_path):
    d = run(tmp_path, "wind", 10, 40, 0.005)
    d = d[d[:, 0] > 25]
    assert -d[:, 3].mean() == pytest.approx(10 * 0.5 * 1.225 * 400 * 6.25 * 0.3, rel=0.01)
    assert d[:, 6].mean() == pytest.approx(d[:, 7].mean(), rel=0.02)
