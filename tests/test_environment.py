import numpy as np
import pytest

from fpvsim.environment import Waves, wavenumber, wind_factor


def test_dispersion_limits():
    assert wavenumber(2.0, 1000) == pytest.approx(4 / 9.81, rel=1e-6)             # deep
    assert wavenumber(0.05, 2) == pytest.approx(0.05 / np.sqrt(9.81 * 2), rel=1e-3)  # shallow
    k = wavenumber(1.0, 8)
    assert 9.81 * k * np.tanh(8 * k) == pytest.approx(1.0)


def test_irregular_sea_has_requested_height():
    w = Waves.irregular(0.6, 3, 0, 20, seed=1)
    t = np.arange(0, 3600, 0.1)
    eta = (w.amplitude[:, None] * np.cos(-w.omega[:, None] * t + w.phase[:, None])).sum(0)
    assert 4 * eta.std() == pytest.approx(0.6, rel=0.03)


def test_gusts_have_requested_intensity_and_repeat_with_seed():
    t = np.arange(0, 6000, 0.5)
    u = np.sqrt(wind_factor(t, 20, 0.15, 150, seed=3))
    assert u.mean() == pytest.approx(1, abs=0.02)
    assert u.std() == pytest.approx(0.15, rel=0.1)
    assert (wind_factor(t, 20, 0.15, 150, 3) == wind_factor(t, 20, 0.15, 150, 3)).all()
    assert (wind_factor(t, 20, 0, 150, 3) == 1).all()
