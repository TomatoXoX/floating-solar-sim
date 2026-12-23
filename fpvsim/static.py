"""Static mooring equilibrium of the array, treated as one rigid raft."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from moorpy.Catenary import catenary
from scipy.optimize import root

from fpvsim.layout import Line


class EquilibriumError(RuntimeError):
    """No trustworthy equilibrium was found."""


@dataclass(frozen=True)
class LineState:
    name: str
    tension: float          # at the fairlead, the highest point [N]
    horizontal: float       # [N]
    anchor_uplift: float    # vertical pull on the anchor [N]
    grounded_length: float  # [m]
    utilisation: float      # tension / breaking strength


@dataclass(frozen=True)
class Equilibrium:
    x: float
    y: float
    yaw_deg: float
    residual: float         # remaining force imbalance [N]
    lines: tuple[LineState, ...]

    @property
    def offset(self) -> float:
        return math.hypot(self.x, self.y)


def _line(line: Line, pose: np.ndarray, water_level: float) -> tuple[np.ndarray, np.ndarray, LineState]:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    fx, fy = line.fairlead
    arm = np.array([c * fx - s * fy, s * fx + c * fy])
    span = np.array(line.anchor[:2]) - pose[:2] - arm
    xf = float(np.hypot(*span))
    # The bed is taken as level at the anchor's elevation.
    _, _, _, _, info = catenary(xf, water_level - line.anchor[2], line.length,
                                line.type.stiffness, line.type.wet_weight, CB=0)
    h, v = float(info["HF"]), float(info["VF"])
    force = h * span / xf if xf > 0 else np.zeros(2)
    tension = math.hypot(h, v)
    state = LineState(line.name, tension, h, max(0.0, float(info.get("VA", 0.0))),
                      float(info.get("LBot", 0.0)), tension / line.type.breaking_strength)
    return arm, force, state


def mooring_force(lines: Sequence[Line], pose: np.ndarray, water_level: float) -> np.ndarray:
    """(Fx, Fy, Mz) from all lines, for pose (x, y, yaw in rad)."""
    total = np.zeros(3)
    for line in lines:
        arm, f, _ = _line(line, pose, water_level)
        total += (f[0], f[1], arm[0] * f[1] - arm[1] * f[0])
    return total


def solve(lines: Sequence[Line], load: np.ndarray, water_level: float,
          tolerance: float = 1e-3) -> Equilibrium:
    """Find where the lines balance ``load`` = (Fx, Fy, Mz).

    ``tolerance`` is the accepted imbalance relative to the load. Raises
    :class:`EquilibriumError` rather than return an unbalanced position.
    """
    load = np.asarray(load, float)
    dry = [l.name for l in lines if l.anchor[2] >= water_level]
    if dry:
        raise ValueError(f"anchors above water level {water_level} m: {', '.join(dry)}")
    arm = max(math.hypot(*l.fairlead) for l in lines) or 1.0
    scale = np.array([1.0, 1.0, arm])
    size = max(float(np.linalg.norm(load / scale)), 1.0)

    def residual(q: np.ndarray) -> np.ndarray:
        pose = np.array([q[0], q[1], q[2] / arm])
        return (mooring_force(lines, pose, water_level) + load) / scale / size

    best = None
    for start in _starts(residual, load, lines):
        sol = root(residual, start, method="hybr", options={"xtol": 1e-10})
        error = float(np.linalg.norm(sol.fun))
        if np.isfinite(error) and (best is None or error < best[0]):
            best = (error, sol.x)
        if error <= tolerance:
            break
    if best is None or best[0] > tolerance:
        raise EquilibriumError(
            f"no equilibrium at water level {water_level} m (imbalance {best[0] if best else float('nan'):.1%})")

    error, q = best
    _require_stable(residual, q)
    pose = np.array([q[0], q[1], q[2] / arm])
    return Equilibrium(float(pose[0]), float(pose[1]), math.degrees(pose[2]), error * size,
                       tuple(_line(l, pose, water_level)[2] for l in lines))


def _starts(residual, load, lines):
    """Starting points: where the lines first resist the load downwind, then the origin."""
    force = np.hypot(load[0], load[1])
    if force > 0:
        u = np.array([load[0], load[1], 0.0]) / force
        low, high = 0.0, max(l.length for l in lines)
        for _ in range(40):
            mid = (low + high) / 2
            if residual(u * mid) @ u > 0:
                low = mid
            else:
                high = mid
        yield u * low
        yield u * low * 0.95
    yield np.zeros(3)


def _require_stable(residual, q: np.ndarray, step: float = 1e-3) -> None:
    jac = np.column_stack([(residual(q + step * e) - residual(q - step * e)) / (2 * step) for e in np.eye(3)])
    if np.linalg.eigvals(jac).real.max() >= 0:
        raise EquilibriumError("equilibrium is unstable, or the lines are too slack to hold position")
