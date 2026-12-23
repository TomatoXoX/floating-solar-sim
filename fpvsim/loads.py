"""Steady horizontal wind and current loads on the array."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fpvsim.layout import RHO_WATER, Array

RHO_AIR = 1.225


@dataclass(frozen=True)
class WindCoefficients:
    """Net force coefficients on projected area. Take these from tests or CFD.

    ``shelter`` is the load factor by row, counted from the upwind edge; the last
    value applies to every row further in.
    """

    front: float              # wind from the south, onto the panel face
    back: float               # wind from the north, onto the panel back
    side: float               # wind from east or west
    shelter: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        if min(self.front, self.back, self.side) < 0 or not self.shelter or min(self.shelter) < 0:
            raise ValueError("wind coefficients and shelter factors must not be negative")


def _heading(deg_towards: float) -> np.ndarray:
    a = math.radians(deg_towards)
    v = np.array([math.sin(a), math.cos(a)])
    v[np.abs(v) < 1e-12] = 0.0
    return v


def _resultant(array: Array, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    c = array.centres()
    return np.array([fx.sum(), fy.sum(), (c[..., 0] * fy - c[..., 1] * fx).sum()])


def wind_force_per_float(array: Array, coeff: WindCoefficients, speed: float,
                         from_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Forces (fx, fy) [N], each of shape (rows, columns).

    ``from_deg`` is the compass direction the wind comes from (0 = north). Oblique
    wind is split into components along the array axes; each has its own shelter.
    """
    q = 0.5 * RHO_AIR * speed**2
    ux, uy = _heading(from_deg + 180)
    shelter = np.asarray(coeff.shelter, float)

    def factor(n: int, positive: bool) -> np.ndarray:
        f = shelter[np.minimum(np.arange(n), len(shelter) - 1)]
        return f if positive else f[::-1]

    c_y = coeff.front if uy > 0 else coeff.back
    fx = q * ux * abs(ux) * coeff.side * array.side_area * factor(array.columns, ux > 0)
    fy = q * uy * abs(uy) * c_y * array.frontal_area * factor(array.rows, uy > 0)
    shape = (array.rows, array.columns)
    return np.broadcast_to(fx[None, :], shape), np.broadcast_to(fy[:, None], shape)


def wind_lift_per_float(array: Array, fy: np.ndarray) -> np.ndarray:
    """Vertical wind force (up positive) that goes with the north/south force ``fy``.

    Wind pressure acts at right angles to the panel, so a flatter panel gets more lift. Wind
    from the north gets under the raised edge and lifts; wind from the south presses down.
    """
    if array.panel_tilt_deg == 0:
        return np.zeros_like(fy)
    return -fy / math.tan(math.radians(array.panel_tilt_deg))


def wind_load(array: Array, coeff: WindCoefficients, speed: float, from_deg: float) -> np.ndarray:
    """Resultant (Fx, Fy, Mz) about the array centre."""
    return _resultant(array, *wind_force_per_float(array, coeff, speed, from_deg))


def current_load(array: Array, speed: float, towards_deg: float,
                 drag: float, friction: float) -> np.ndarray:
    """Resultant (Fx, Fy, Mz): form drag on the upstream edge plus skin friction below."""
    u = _heading(towards_deg)
    q = 0.5 * RHO_WATER * speed**2
    edge = np.array([array.size[1], array.size[0]]) * array.draft
    wetted = array.count * array.float_length_x * array.float_length_y
    force = q * u * (np.abs(u) * drag * edge + friction * wetted)
    return np.array([force[0], force[1], 0.0])
