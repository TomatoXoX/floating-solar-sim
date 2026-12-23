import math

import numpy as np
import pytest
from scipy.optimize import brentq

from fpvsim.layout import Line, LineType, perimeter_mooring
from fpvsim.static import EquilibriumError, mooring_force, solve
from test_layout_and_loads import make_array

CHAIN = LineType(wet_weight=100, stiffness=5e7, breaking_strength=4e5)
BED = dict(north=90, south=90, east=90, west=90)


def make_lines(high=100, factor=1.05, bed=BED, distance=30):
    return perimeter_mooring(make_array(), CHAIN, 2, distance, bed, high, factor)


def test_grounded_line_matches_inextensible_catenary():
    """Textbook: L - X = sqrt(Z^2 + 2 Z a) - a acosh(1 + Z/a), with a = H/w."""
    line = Line("a", (0, 0), (30, 0, 90), 33, LineType(100, 1e11, 1e6))
    a = brentq(lambda a: math.sqrt(100 + 20 * a) - a * math.acosh(1 + 10 / a) - 3, 0.1, 1e4)
    assert math.sqrt(100 + 20 * a) < 33     # part of the line does rest on the bed
    assert mooring_force([line], np.zeros(3), 100)[0] == pytest.approx(100 * a, rel=1e-3)


@pytest.mark.parametrize("load", [(2e4, 0, 0), (0, -2e4, 0), (1.5e4, 9e3, 0), (1e4, 5e3, 2e4)])
@pytest.mark.parametrize("level", [94, 100])
def test_lines_balance_the_load(load, level):
    lines = make_lines()
    eq = solve(lines, np.array(load), level)
    pose = np.array([eq.x, eq.y, math.radians(eq.yaw_deg)])
    assert mooring_force(lines, pose, level) == pytest.approx(-np.array(load), abs=1e-3 * 2.5e4 * 6.5)
    assert eq.x * load[0] + eq.y * load[1] > 0      # moves downwind


def test_opposite_loads_give_mirrored_results():
    lines = make_lines()
    a, b = solve(lines, np.array([2e4, 0, 0]), 100), solve(lines, np.array([-2e4, 0, 0]), 100)
    assert a.x == pytest.approx(-b.x, rel=1e-4)
    assert max(s.tension for s in a.lines) == pytest.approx(max(s.tension for s in b.lines), rel=1e-4)


def test_no_load_stays_centred():
    eq = solve(make_lines(), np.zeros(3), 100)
    assert eq.offset < 1e-3


def test_low_water_increases_drift():
    lines, load = make_lines(), np.array([2e4, 0, 0])
    assert solve(lines, load, 94).offset > solve(lines, load, 100).offset


def test_dry_anchor_is_rejected():
    with pytest.raises(ValueError, match="above water"):
        solve(make_lines(bed={**BED, "north": 95}), np.array([1e4, 0, 0]), 94)


def test_load_nothing_can_resist_raises():
    line = Line("a", (0, 0), (30, 0, 90), 33, CHAIN)
    with pytest.raises(EquilibriumError):
        solve([line, line], np.array([0, 0, 5e6]), 100)


def test_agrees_with_moordyn(tmp_path, monkeypatch):
    """Hold the array where our solver put it; MoorDyn's settled lines must give the same force."""
    moordyn = pytest.importorskip("moordyn")
    monkeypatch.chdir(tmp_path)
    load, level = np.array([1.5e4, 9e3, 0]), 100
    lines = make_lines()
    eq = solve(lines, load, level)
    yaw = math.radians(eq.yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    n = len(lines)
    fair = [(eq.x + c * l.fairlead[0] - s * l.fairlead[1], eq.y + s * l.fairlead[0] + c * l.fairlead[1], 0.0) for l in lines]
    diam = 0.03
    mass = CHAIN.wet_weight / 9.81 + 1000 * math.pi * diam**2 / 4
    points = [(i + 1, "Fixed", l.anchor[0], l.anchor[1], l.anchor[2] - level) for i, l in enumerate(lines)]
    points += [(n + i + 1, "Coupled", *p) for i, p in enumerate(fair)]
    text = ("test\n--- LINE TYPES ---\nName Diam MassDen EA BA/-zeta EI Cd Ca CdAx CaAx\n(-) (m) (kg/m) (N) (N-s/-) (N-m^2) (-) (-) (-) (-)\n"
            f"chain {diam} {mass} {CHAIN.stiffness} -0.8 0 1.2 1.0 0.2 0\n--- POINTS ---\n"
            "ID Type X Y Z M V CdA CA\n(#) (-) (m) (m) (m) (kg) (m^3) (m^2) (-)\n"
            + "".join(" ".join(map(str, p)) + " 0 0 0 0\n" for p in points)
            + "--- LINES ---\nID LineType AttachA AttachB UnstrLen NumSegs Outputs\n(-) (-) (-) (-) (m) (-) (-)\n"
            + "".join(f"{i+1} chain {i+1} {n+i+1} {l.length} 30 -\n" for i, l in enumerate(lines))
            + "--- OPTIONS ---\n0 writeLog\n0.0002 dtM\n1000 rho\n9.81 g\n10 WtrDpth\n3e6 kBot\n3e5 cBot\n2.0 dtIC\n60 TmaxIC\n0.0001 threshIC\n--- end ---\n")
    (tmp_path / "lines.txt").write_text(text)
    system = moordyn.Create("lines.txt")
    x, v = [q for p in fair for q in p], [0.0] * (3 * n)
    moordyn.Init(system, x, v)
    for i in range(500):
        f = moordyn.Step(system, x, v, i * 0.01, 0.01)
    moordyn.Close(system)
    f = np.array(f).reshape(-1, 3)
    assert f[:, :2].sum(0) == pytest.approx(-load[:2], rel=0.03)
    assert np.linalg.norm(f, axis=1).max() == pytest.approx(max(q.tension for q in eq.lines), rel=0.03)
