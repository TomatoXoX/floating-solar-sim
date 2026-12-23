import numpy as np
import pytest

from fpvsim.dynamic import Connector, Hydro, Loads, UnstableError, simulate
from fpvsim.environment import Waves
from fpvsim.layout import LineType, perimeter_mooring
from fpvsim.static import solve
from test_layout_and_loads import make_array

JOINT = Connector(stiffness=2e5, damping=2e3)
WATER = Hydro(added_mass_heave=2000, added_mass_surge=100, damping_heave=1500, damping_surge=400)


def loads(array, steps, fx=0.0, fy=0.0, height=0.0):
    ones = np.ones((array.rows, array.columns))
    return Loads(fx * ones, fy * ones, 0 * ones, np.ones(steps), height)


def run(array, duration, dt=0.005, hydro=WATER, fx=0.0, fy=0.0, joint=JOINT, **kw):
    return simulate(array, hydro, joint, loads(array, int(round(duration / dt)), fx, fy), duration, dt, **kw)


def test_heave_period_includes_added_mass():
    """Watch one float bob through its freeboard after a 2 cm lift."""
    r = run(make_array(columns=1, rows=1), 10, 0.001, ramp=0, initial_heave=0.02, output_every=1)
    z = r.freeboard - (0.5 - 0.08)
    i = np.where((z[:-1] < 0) & (z[1:] >= 0))[0]
    wn = np.sqrt(9810 * 6.25 / 2500)
    zeta = 1500 / (2 * 2500 * wn)
    assert np.diff(r.time[i]).mean() == pytest.approx(2 * np.pi / (wn * np.sqrt(1 - zeta**2)), rel=0.01)


def test_floats_follow_long_waves():
    """A float on a wave much longer than itself keeps its freeboard and takes the wave slope."""
    a = make_array(columns=1, rows=1)
    waves = Waves.regular(0.4, 8, 270, 50)
    r = run(a, 60, waves=waves, ramp=20)
    late = r.time > 40
    assert np.ptp(r.freeboard[late]) < 0.05
    assert r.tilt[late].max() == pytest.approx(np.degrees(waves.k[0] * 0.2), rel=0.15)


@pytest.fixture(scope="module")
def moored():
    a = make_array()
    lt = LineType(100, 5e7, 4e5)
    lines = perimeter_mooring(a, lt, 2, 30, dict(north=90, south=88, east=90, west=91), 100, 1.05)
    return a, lines, run(a, 90, fx=2000.0, fy=700.0, lines=lines, water_level=100)


def test_steady_wind_settles_at_the_static_solution(moored):
    a, lines, r = moored
    eq = solve(lines, np.array([24000.0, 8400.0, 0]), 100)
    late = r.time > 70
    assert r.mooring_force[late].mean(0) == pytest.approx([-24000, -8400], rel=0.01)
    assert r.offset[late].mean(0) == pytest.approx([eq.x, eq.y], abs=0.05)
    assert r.tension[late].mean(0).max() == pytest.approx(max(s.tension for s in eq.lines), rel=0.05)


def test_connectors_carry_the_load_downstream():
    """Row held at its west end: the first joint pair carries everything east of it."""
    a = make_array(columns=6, rows=1)
    lt = LineType(100, 5e7, 4e5)
    west = [l for l in perimeter_mooring(a, lt, 1, 30, dict.fromkeys(("north", "south", "east", "west"), 90.0),
                                         100, 1.05) if l.name.startswith("west")]
    r = run(a, 90, fx=1000.0, lines=west, water_level=100)
    # Horizontal share is exact; the line's downward pull adds a little shear.
    assert r.connector[r.time > 70].mean() == pytest.approx(5 * 1000 / 2, rel=0.1)
    assert r.connector_peak_x.argmax() == 0


def test_peaks_converge_with_time_step():
    a = make_array()
    waves = Waves.regular(0.3, 3, 240, 10)
    p = [run(a, 25, dt, waves=waves, ramp=10).connector_peak_x.max() for dt in (0.005, 0.0025)]
    assert p[0] == pytest.approx(p[1], rel=0.03)


def test_mirrored_waves_give_mirrored_loads():
    a = make_array()
    e = run(a, 20, waves=Waves.regular(0.3, 3, 90, 10), ramp=10).connector_peak_x
    w = run(a, 20, waves=Waves.regular(0.3, 3, 270, 10), ramp=10).connector_peak_x
    assert e == pytest.approx(w[:, ::-1], rel=1e-6)


def test_too_large_a_step_is_refused():
    with pytest.raises(UnstableError, match="too large"):
        run(make_array(), 30, 0.05)


def test_capsize_is_caught():
    a = make_array(columns=1, rows=1)
    with pytest.raises(UnstableError, match="capsized"):
        simulate(a, WATER, JOINT, loads(a, 6000, fy=6000.0, height=3.0), 30, 0.005, ramp=5)
