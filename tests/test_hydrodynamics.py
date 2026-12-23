import numpy as np
import pytest

pytest.importorskip("capytaine")

from fpvsim.dynamic import Connector, Hydro, Loads, simulate
from fpvsim.environment import Waves
from fpvsim.hydrodynamics import check_passive, excitation, radiation, solve_waves
from fpvsim.layout import Array

DEPTH = 20.0


def patch(columns, rows):
    return Array(columns, rows, 2.6, 2.6, 2.5, 2.5, 0.5, 500, 2.6, 12, 0.3)


def test_long_wave_force_tends_to_buoyancy():
    w = Waves.regular(1, 30, 270, 1000)
    x = excitation(patch(1, 1), w.omega[0], 1000, w.direction, 8)
    assert x[2] == pytest.approx(9810 * 6.25, rel=0.03)


def test_damping_matches_radiated_wave_energy():
    """Haskind relation for a symmetric float in deep water, heave:
    B = k / (8 pi rho g cg) * integral of |X(heading)|^2 over all headings."""
    omega = 2 * np.pi / 3
    k, cg = omega**2 / 9.81, 9.81 / omega / 2
    _, b = radiation(patch(1, 1), omega, 1000, 12)
    headings = np.linspace(0, np.pi / 4, 5)      # the square repeats every 45 degrees
    x2 = [abs(excitation(patch(1, 1), omega, 1000, np.array([np.cos(h), np.sin(h)]), 12)[2]) ** 2 for h in headings]
    assert b[2, 2] == pytest.approx(k * 2 * np.pi * np.trapezoid(x2, headings) / (np.pi / 4)
                                    / (8 * np.pi * 9810 * cg), rel=0.03)


def test_neighbours_change_the_coefficients():
    omega = 2 * np.pi / 2.5
    alone, _ = radiation(patch(1, 1), omega, DEPTH, 4)
    together, _ = radiation(patch(3, 3), omega, DEPTH, 4)
    centre = 4 * 6 + 2
    assert together[centre, centre] > 1.2 * alone[2, 2]
    assert abs(together[centre, centre + 6]) > 0.1 * together[centre, centre]


def test_time_domain_matches_frequency_domain():
    """Free floats in a tiny regular wave: every float's tilt against (K - w^2(M+A) - iwB) q = X.

    Tiny, because the time model also has the geometric nonlinearity the linear one leaves out."""
    a = patch(3, 2)
    wave = Waves.regular(0.005, 3, 250, DEPTH)
    w = wave.omega[0]
    body = solve_waves(a, wave, w, panels=4)
    dt, duration = 0.005, 80
    none = np.zeros((2, 3))
    loads = Loads(none, none, none, np.ones(int(duration / dt)), 0)
    r = simulate(a, Hydro(0, 0, 0, 0), Connector(1e-6, 0), loads, duration, dt, wave, ramp=65, body=body, output_every=1)

    m, lx, h = 500, 2.5, 0.5
    mass = np.diag(np.tile([m, m, m] + [m * (lx**2 + h**2) / 12] * 2 + [m * 2 * lx**2 / 12], 6))
    tilt = 9810 * lx**2 * lx**2 / 12 - m * 9.81 * h / 2
    k = np.diag(np.tile([0, 0, 9810 * lx**2, tilt, tilt, 0], 6))
    x = wave.amplitude[0] * body.excitation_for(wave, a)[0][0]
    q = np.linalg.solve(k - w**2 * (mass + body.added_mass) - 1j * w * body.damping, x).reshape(2, 3, 6)
    phase = np.linspace(0, 2 * np.pi, 400)
    turn = np.sqrt((np.multiply.outer(np.exp(-1j * phase), q[..., 3]).real) ** 2
                   + (np.multiply.outer(np.exp(-1j * phase), q[..., 4]).real) ** 2).max(0)
    assert r.tilt_peak == pytest.approx(np.degrees(turn), rel=0.015)
    # Array-mean surge along x, about its slow drift
    late = r.time > 66
    s = r.offset[late, 0] - np.polyval(np.polyfit(r.time[late], r.offset[late, 0], 1), r.time[late])
    assert np.ptp(s) / 2 == pytest.approx(abs(q[..., 0].mean()), rel=0.05)


def test_negative_coefficients_are_refused():
    good, bad = np.diag([1.0, 2.0]), np.diag([-1.0, 2.0])
    assert check_passive(good, good, 1.0) == pytest.approx(good)
    with pytest.raises(ValueError, match="negative"):
        check_passive(bad, good, 1.0)


def test_limits_are_explained():
    wave = Waves.regular(0.1, 2.5, 0, DEPTH)
    with pytest.raises(ValueError, match="too many"):
        solve_waves(patch(20, 20), wave, wave.omega[0])
    with pytest.raises(ValueError, match="too coarse"):
        solve_waves(patch(1, 1), Waves.regular(0.1, 0.8, 0, DEPTH), 2 * np.pi / 0.8)


def test_short_waves_left_out_are_reported():
    with pytest.warns(UserWarning, match="left out"):
        solve_waves(patch(1, 1), Waves.irregular(0.2, 2, 0, DEPTH, 1), 2.5, 5, 3)


def test_cache_returns_the_same_values(tmp_path):
    wave = Waves.irregular(0.2, 2.5, 0, DEPTH, 1)
    first = solve_waves(patch(2, 1), wave, 2.5, 5, 4, tmp_path)
    again = solve_waves(patch(2, 1), wave, 2.5, 5, 4, tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    assert (first.excitation == again.excitation).all() and (first.damping == again.damping).all()
    assert solve_waves(patch(2, 1), wave, 2.4, 5, 4, tmp_path).omega == 2.4
    assert len(list(tmp_path.iterdir())) == 2
