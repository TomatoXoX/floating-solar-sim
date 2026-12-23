import numpy as np
import pytest

from fpvsim.layout import Array, LineType, perimeter_mooring
from fpvsim.loads import WindCoefficients, current_load, wind_force_per_float, wind_lift_per_float, wind_load


def make_array(**kw):
    return Array(**{**dict(columns=4, rows=3, pitch_x=2.6, pitch_y=2.6, float_length_x=2.5, float_length_y=2.5,
                           float_height=0.5, mass=500, panel_area=2.0, panel_tilt_deg=30, side_area=0.4), **kw})


COEFF = WindCoefficients(front=1.2, back=1.5, side=1.0, shelter=(1.0, 0.5))


def test_draft_and_size():
    a = make_array()
    assert a.draft == pytest.approx(0.08)
    assert a.size == pytest.approx((10.3, 7.7))
    assert a.centres().reshape(-1, 2).mean(0) == pytest.approx([0, 0])


@pytest.mark.parametrize("bad", [dict(mass=5000), dict(pitch_x=2.0), dict(rows=0)])
def test_impossible_arrays_are_rejected(bad):
    with pytest.raises(ValueError):
        make_array(**bad)


def test_wind_on_one_float_matches_hand_calculation():
    a = make_array(columns=1, rows=1)
    # q = 0.5 * 1.225 * 20^2 = 245 Pa; frontal area = 2 * sin(30) = 1 m2
    assert wind_load(a, COEFF, 20, 180) == pytest.approx([0, 245 * 1.2, 0])   # from south, pushes north
    assert wind_load(a, COEFF, 20, 0) == pytest.approx([0, -245 * 1.5, 0])
    assert wind_load(a, COEFF, 20, 270) == pytest.approx([245 * 0.4, 0, 0])   # from west, pushes east


def test_shelter_starts_at_the_upwind_edge():
    a = make_array()
    _, south = wind_force_per_float(a, COEFF, 20, 180)
    _, north = wind_force_per_float(a, COEFF, 20, 0)
    assert south[0, 0] == pytest.approx(2 * south[1, 0])
    assert north[-1, 0] == pytest.approx(2 * north[0, 0])
    assert wind_load(a, COEFF, 20, 180)[1] == pytest.approx(4 * (1 + .5 + .5) * 245 * 1.2)


def test_oblique_wind_yaw_moment_from_force_per_float():
    a = make_array()
    fx, fy = wind_force_per_float(a, COEFF, 20, 210)
    c = a.centres()
    assert wind_load(a, COEFF, 20, 210)[2] == pytest.approx(sum(
        c[i, j, 0] * fy[i, j] - c[i, j, 1] * fx[i, j] for i in range(3) for j in range(4)))


def test_current_matches_hand_calculation():
    # q = 500 * 0.5^2 = 125 Pa; edge = 7.7 * 0.08; wetted = 12 * 6.25
    assert current_load(make_array(), 0.5, 90, 1.0, 0.004) == pytest.approx([125 * (7.7 * .08 + .004 * 75), 0, 0])


def test_perimeter_mooring_lengths_follow_high_water_and_bed():
    lt = LineType(100, 1e7, 1e5)
    lines = perimeter_mooring(make_array(), lt, 2, 30, dict(north=90, south=80, east=85, west=85), 110, 1.1)
    by = {l.name: l for l in lines}
    assert len(lines) == 8
    assert by["south-1"].length == pytest.approx(1.1 * np.hypot(30, 30))
    assert by["east-1"].fairlead == pytest.approx((5.15, -7.7 / 4))
    assert by["east-1"].anchor == pytest.approx((35.15, -7.7 / 4, 85))


def test_north_wind_lifts_and_total_is_normal_to_the_panel():
    a = make_array(columns=1, rows=1)    # 30 degree tilt
    _, fy = wind_force_per_float(a, COEFF, 20, 0)
    up = wind_lift_per_float(a, fy)
    assert up[0, 0] > 0
    assert np.hypot(fy, up)[0, 0] == pytest.approx(245 * 1.5 * 2.0)   # q * coefficient * full panel area
    assert wind_lift_per_float(a, -fy)[0, 0] < 0
