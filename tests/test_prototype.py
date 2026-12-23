"""Checks on the PyChrono prototype, and of fpvsim against it. Needs PyChrono (conda) and MoorDyn."""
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


def test_fpvsim_agrees_with_pychrono_in_waves(tmp_path):
    """Same moored row, wind and waves; true hinges in PyChrono, stiff connectors here."""
    from fpvsim.dynamic import Connector, Hydro, Loads, simulate
    from fpvsim.environment import Waves
    from fpvsim.layout import Array, Line, LineType

    n, duration, dt = 6, 40, 0.002
    ref = run(tmp_path, "wave", n, duration, dt)
    a = Array(n, 1, 2.5, 2.5, 2.5, 2.5, 0.5, 500, 1, 0, 0)
    chain = LineType(9.7 * 9.81 - 9810 * np.pi * 0.02**2, 4e7, 1e6, diameter=0.04)
    x = n * 2.5 / 2
    lines = [Line(f"{i}", (sx * x, sy * 1.25), (sx * (x + 30), sy * 15, 0), 35.5, chain)
             for i, (sx, sy) in enumerate([(-1, 1), (-1, -1), (1, 1), (1, -1)])]
    wind = 0.5 * 1.225 * 400 * 6.25 * 0.3
    zero = np.zeros((1, n))
    r = simulate(a, Hydro(0, 0, 1500, 400), Connector(1e6, 2e3),
                 Loads(zero + wind, zero, zero, np.ones(int(duration / dt)), 0.0), duration, dt,
                 Waves.regular(0.3, 4, 270, 1000), lines, water_level=10, ramp=10, output_every=1)
    late, ref = r.time > 24, ref[ref[:, 0] > 24]      # whole wave periods
    # The reference logs the largest hinge load; each hinge is two connectors here.
    hinge, tension = 2 * r.connector[late], r.tension[late, 0]
    print("hinge mean/max", hinge.mean(), ref[:, 5].mean(), hinge.max(), ref[:, 5].max())
    print("tension mean/max", tension.mean(), ref[:, 4].mean(), tension.max(), ref[:, 4].max())
    assert hinge.mean() == pytest.approx(ref[:, 5].mean(), rel=0.05)
    assert hinge.max() == pytest.approx(ref[:, 5].max(), rel=0.05)
    assert tension.mean() == pytest.approx(ref[:, 4].mean(), rel=0.03)
    assert tension.max() == pytest.approx(ref[:, 4].max(), rel=0.05)
