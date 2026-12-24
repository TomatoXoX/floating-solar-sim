"""Time-domain motion of a grid of floats joined by flexible connectors.

Each float is a rigid body with six motions. Neighbours are joined at two points per shared
edge by spring-dampers, so they can hinge about the edge. z = 0 is the still water surface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from fpvsim.environment import Waves
from fpvsim.hydrodynamics import WaveBody
from fpvsim.layout import G, RHO_WATER, Array, Line
from fpvsim.mooring_dynamics import MoorDynLines


class UnstableError(RuntimeError):
    """The simulation diverged or would diverge."""


@dataclass(frozen=True)
class Hydro:
    """Per-float coefficients. Constant with frequency and without interaction between floats.

    With a :class:`WaveBody`, added mass must be zero here and the damping is viscous only.
    """

    added_mass_heave: float   # [kg]
    added_mass_surge: float   # [kg]
    damping_heave: float      # [N s/m]
    damping_surge: float      # [N s/m]

    def __post_init__(self) -> None:
        if min(self.added_mass_heave, self.added_mass_surge, self.damping_heave, self.damping_surge) < 0:
            raise ValueError("hydrodynamic coefficients must not be negative")


@dataclass(frozen=True)
class Connector:
    """One of the two joints on each shared edge."""

    stiffness: float                 # [N/m], same in every direction
    damping: float                   # [N s/m]
    breaking_strength: float = math.inf  # [N]

    def __post_init__(self) -> None:
        if self.stiffness <= 0 or self.damping < 0 or self.breaking_strength <= 0:
            raise ValueError("connector stiffness and strength must be positive, damping not negative")


@dataclass(frozen=True)
class Loads:
    """Horizontal loads per float; arrays have shape (rows, columns)."""

    wind_x: np.ndarray
    wind_y: np.ndarray
    wind_z: np.ndarray               # up positive
    wind_factor: np.ndarray          # one value per time step
    wind_height: float               # centre of pressure above the float centre [m]
    current: tuple[float, float] = (0.0, 0.0)  # force per float [N]


@dataclass(frozen=True)
class Track:
    """Motion of every float and line, for the viewer."""

    time: np.ndarray
    position: np.ndarray             # (time, rows, columns, 3) float centre [m]
    rotation: np.ndarray             # (time, rows, columns, 4) quaternion w, x, y, z
    connector: np.ndarray            # (time, rows, columns) largest load on the float's joints [N]
    lines: np.ndarray                # (time, lines, nodes, 3) [m]


@dataclass(frozen=True)
class Result:
    time: np.ndarray
    offset: np.ndarray               # mean array displacement (time, 2) [m]
    tension: np.ndarray              # (time, lines) [N]
    connector: np.ndarray            # largest connector load at each time [N]
    tilt: np.ndarray                 # largest float tilt at each time [deg]
    freeboard: np.ndarray            # smallest deck height above water, at the Gauss points [m]
    mooring_force: np.ndarray        # (time, 2) [N]
    connector_peak_x: np.ndarray     # peak after ramp, joints between columns (rows, columns - 1)
    connector_peak_y: np.ndarray     # peak after ramp, joints between rows (rows - 1, columns)
    tilt_peak: np.ndarray            # (rows, columns) [deg]
    track: Track | None = None


def _rotation(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], -1)


def simulate(array: Array, hydro: Hydro, connector: Connector, loads: Loads, duration: float, dt: float,
             waves: Waves | None = None, lines: Sequence[Line] = (), water_level: float = 0.0,
             ramp: float = 20.0, initial_heave: float = 0.0, output_every: int = 5,
             body: WaveBody | None = None, track_every: int = 0) -> Result:
    """Integrate from rest. Loads grow from zero over ``ramp`` seconds; peaks are taken after that.

    With ``body``, wave forces, added mass and wave damping come from it, including the
    interaction between floats. Buoyancy still follows each float's actual position. ``track_every`` > 0 also records all floats and lines every so many steps.
    """
    steps = int(round(duration / dt))
    if steps < 1 or not 0 <= ramp < duration:
        raise ValueError("duration must be longer than the ramp")
    if len(loads.wind_factor) < steps:
        raise ValueError("wind_factor needs one value per time step")
    lx, ly, h, m = array.float_length_x, array.float_length_y, array.float_height, array.mass
    area = lx * ly

    # Mass. Heave added mass is spread evenly over the float, which gives the tilting part.
    mass = m + np.array([hydro.added_mass_surge, hydro.added_mass_surge, hydro.added_mass_heave])
    inertia = np.array([m * (ly**2 + h**2) + hydro.added_mass_heave * ly**2,
                        m * (lx**2 + h**2) + hydro.added_mass_heave * lx**2,
                        (m + hydro.added_mass_surge) * (lx**2 + ly**2)]) / 12
    _check_step(array, hydro, connector, mass, inertia, dt)
    if body is not None:
        if hydro.added_mass_heave or hydro.added_mass_surge:
            raise ValueError("added mass is given twice: in hydro and in body")
        dry = np.tile(np.concatenate([mass, inertia]), array.count)
        if body.added_mass.shape != (len(dry), len(dry)):
            raise ValueError("body was computed for a different array")
        inverse_mass = np.linalg.inv(np.diag(dry) + body.added_mass)
        fastest = np.abs(np.linalg.eigvals(inverse_mass @ body.damping)).max()
        if dt * fastest > 0.1:       # small next to the margin in _check_step
            raise UnstableError(f"time step {dt} s is too large for the wave damping; use {0.1 / fastest:.2g} s or less")

    # Water loads act at four Gauss points under the float: exact for heave and tilt stiffness.
    gx, gy = lx / (2 * math.sqrt(3)), ly / (2 * math.sqrt(3))
    gauss = np.array([[gx, gy, -h / 2], [gx, -gy, -h / 2], [-gx, gy, -h / 2], [-gx, -gy, -h / 2]])
    px, py, wx, wy = array.pitch_x / 2, array.pitch_y / 2, 0.4 * lx, 0.4 * ly
    joint_x = np.array([[px, wy, 0], [px, -wy, 0]])      # on the west float; mirrored on the east one
    joint_y = np.array([[wx, py, 0], [-wx, py, 0]])      # on the south float
    flip_x, flip_y = np.array([-1, 1, 1]), np.array([1, -1, 1])

    centres = array.centres()
    shape = (array.rows, array.columns)
    pos = np.concatenate([centres, np.full((*shape, 1), h / 2 - array.draft + initial_heave)], -1)
    start = pos.copy()
    vel, spin = np.zeros((*shape, 3)), np.zeros((*shape, 3))
    quat = np.zeros((*shape, 4))
    quat[..., 0] = 1.0

    fair_index, fair_local = _attach(array, lines)
    row, col = fair_index[:, 0], fair_index[:, 1]
    mooring = MoorDynLines(lines, water_level, pos[row, col] + fair_local) if len(lines) else None
    line_force = np.zeros((len(lines), 3))
    sea = _Sea(waves, array) if waves is not None else None
    push = body.excitation_for(waves, array)[0] if body is not None and waves is not None else None

    log: list[tuple] = []
    track: list[tuple] = []
    peak_x = np.zeros((array.rows, max(array.columns - 1, 0)))
    peak_y = np.zeros((max(array.rows - 1, 0), array.columns))
    peak_tilt = np.zeros(shape)
    wind_arm = np.array([0.0, 0.0, loads.wind_height])
    wind = np.stack([loads.wind_x, loads.wind_y, loads.wind_z], -1)

    try:
        for i in range(steps):
            t = i * dt
            grow = min(1.0, t / ramp) if ramp > 0 else 1.0
            rot = _rotation(quat)

            def arm(points: np.ndarray, r: np.ndarray = rot) -> np.ndarray:
                return np.einsum("...ij,pj->...pi", r, points)

            # Water
            r = arm(gauss)
            p = pos[..., None, :] + r
            v = vel[..., None, :] + _cross(spin[..., None, :], r)
            if sea:
                eta, uw, ww, au, aw = (grow * q for q in sea.at(p, pos, t))
            else:
                eta = ww = aw = np.zeros((*shape, 4))
                uw = au = np.zeros((*shape, 4, 2))
            depth = eta - p[..., 2]          # incident wave only
            if body is not None:             # wave pressure and inertia are in the solved forces instead
                aw, au = np.zeros_like(aw), np.zeros_like(au)
            f = np.empty_like(p)
            wet = np.clip(depth if body is None else -p[..., 2], 0, h)
            touching = depth > 0         # no damping or wave push on a corner lifted clear of the water
            f[..., 2] = (RHO_WATER * G * area * wet + touching * (
                hydro.added_mass_heave * aw - hydro.damping_heave * (v[..., 2] - ww))) / 4
            f[..., :2] = touching[..., None] * (
                -hydro.damping_surge * (v[..., :2] - uw)
                + (RHO_WATER * area * wet + hydro.added_mass_surge)[..., None] * au) / 4
            force = f.sum(-2)
            moment = _cross(r, f).sum(-2)
            if body is not None:
                water = -body.damping @ np.concatenate([vel, spin], -1).ravel()
                if push is not None:
                    drift = (pos - start)[..., :2].mean((0, 1)) @ waves.direction
                    water += grow * ((waves.amplitude * np.exp(1j * (waves.k * drift - waves.omega * t + waves.phase)))
                                     @ push).real
                water = water.reshape(*shape, 6)
                force += water[..., :3]
                moment += water[..., 3:]

            # Weight, wind, current
            force[..., 2] -= m * G
            gust = grow * loads.wind_factor[i] * wind
            force += gust
            moment += _cross(np.broadcast_to(rot @ wind_arm, gust.shape), gust)
            force[..., 0] += grow * loads.current[0]
            force[..., 1] += grow * loads.current[1]

            # Connectors
            fx = _join(connector, arm(joint_x), arm(joint_x * flip_x), pos, vel, spin, force, moment, axis=1)
            fy = _join(connector, arm(joint_y), arm(joint_y * flip_y), pos, vel, spin, force, moment, axis=0)

            # Mooring
            if mooring:
                fr = np.einsum("nij,nj->ni", rot[row, col], fair_local)
                line_force = mooring.step(pos[row, col] + fr, vel[row, col] + _cross(spin[row, col], fr), t, dt)
                np.add.at(force, (row, col), line_force)
                np.add.at(moment, (row, col), _cross(fr, line_force))

            if track_every and i % track_every == 0:
                nodes = mooring.nodes() if mooring else np.zeros((0, 2, 3))
                track.append((t, pos.astype("f4"), quat.astype("f4"), _per_float(fx, fy, shape), nodes))

            if t >= ramp or i % output_every == 0:
                tilt = np.degrees(np.arccos(np.clip(rot[..., 2, 2], -1, 1)))
                if t >= ramp:
                    if fx.size:
                        np.maximum(peak_x, fx.max(-1), out=peak_x)
                    if fy.size:
                        np.maximum(peak_y, fy.max(-1), out=peak_y)
                    np.maximum(peak_tilt, tilt, out=peak_tilt)
                if i % output_every == 0:
                    log.append((t, *(pos - start)[..., :2].mean((0, 1)), max(fx.max(initial=0), fy.max(initial=0)),
                                tilt.max(), (h - depth).min(), *line_force[:, :2].sum(0),
                                *np.linalg.norm(line_force, axis=1)))
                    if not np.isfinite(force).all() or tilt.max() > 80:
                        raise UnstableError(f"floats capsized or the solution diverged at t = {t:.2f} s")

            # Semi-implicit Euler: new speeds first, then positions from the new speeds
            if body is None:
                vel += dt * force / mass
                spin += dt * moment / inertia
            else:
                rate = (inverse_mass @ np.concatenate([force, moment], -1).ravel()).reshape(*shape, 6)
                vel += dt * rate[..., :3]
                spin += dt * rate[..., 3:]
            pos += dt * vel
            w, u = quat[..., :1], quat[..., 1:]
            dq = np.concatenate([-(spin * u).sum(-1, keepdims=True), w * spin + _cross(spin, u)], -1)
            quat += 0.5 * dt * dq
            quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    finally:
        if mooring:
            mooring.close()

    a = np.array(log)
    return Result(a[:, 0], a[:, 1:3], a[:, 8:], a[:, 3], a[:, 4], a[:, 5], a[:, 6:8], peak_x, peak_y, peak_tilt,
                  Track(*(np.array(c) for c in zip(*track))) if track else None)


def _per_float(fx: np.ndarray, fy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Largest load among the joints touching each float, from loads between columns and between rows."""
    out = np.zeros(shape, "f4")
    if fx.size:
        x = fx if fx.ndim == 2 else fx.max(-1)
        np.maximum(out[:, :-1], x, out=out[:, :-1])
        np.maximum(out[:, 1:], x, out=out[:, 1:])
    if fy.size:
        y = fy if fy.ndim == 2 else fy.max(-1)
        np.maximum(out[:-1], y, out=out[:-1])
        np.maximum(out[1:], y, out=out[1:])
    return out


def _join(c: Connector, ra, rb, pos, vel, spin, force, moment, axis: int) -> np.ndarray:
    """Add connector forces between neighbours along ``axis``; return their magnitudes."""
    a = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
    b = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
    ra, rb = ra[a], rb[b]
    gap = pos[b][..., None, :] + rb - pos[a][..., None, :] - ra
    rate = (vel[b][..., None, :] + _cross(spin[b][..., None, :], rb)
            - vel[a][..., None, :] - _cross(spin[a][..., None, :], ra))
    f = c.stiffness * gap + c.damping * rate
    force[a] += f.sum(-2)
    force[b] -= f.sum(-2)
    moment[a] += _cross(ra, f).sum(-2)
    moment[b] -= _cross(rb, f).sum(-2)
    return np.linalg.norm(f, axis=-1)


def _attach(array: Array, lines: Sequence[Line]) -> tuple[np.ndarray, np.ndarray]:
    """Nearest float to each fairlead, and the attachment point on it at the waterline."""
    index, local = [], []
    centres = array.centres()
    half = np.array([array.float_length_x, array.float_length_y]) / 2
    for line in lines:
        d = np.array(line.fairlead) - centres
        i = np.unravel_index(np.argmin((d**2).sum(-1)), d.shape[:2])
        index.append(i)
        local.append([*np.clip(d[i], -half, half), array.draft - array.float_height / 2])
    return np.array(index, int).reshape(-1, 2), np.array(local, float).reshape(-1, 3)


def _check_step(array, hydro, connector, mass, inertia, dt) -> None:
    """Refuse unstable time steps. Uses an upper bound on the stiffest motion; accuracy still
    needs a convergence check with a smaller step."""
    joints = 2 * ((array.columns > 1) + (array.rows > 1)) * 2   # joints on an interior float
    reach = (array.pitch_x**2 + array.pitch_y**2) / 4
    water = RHO_WATER * G * array.float_length_x * array.float_length_y
    span = max(array.float_length_x, array.float_length_y) ** 2 / 12
    i_min = min(inertia)
    # 2x: neighbours moving in opposition double the effective stiffness.
    k = (2 * joints * connector.stiffness * (1 / min(mass) + reach / i_min)
         + max(water / mass[2], water * span / i_min))
    c = (2 * joints * connector.damping * (1 / min(mass) + reach / i_min)
         + max(hydro.damping_heave / mass[2], hydro.damping_heave * span / i_min, hydro.damping_surge / mass[0]))
    # Semi-implicit Euler with lagged damping is stable for c dt + k dt^2 / 2 < 2.
    limit = 0.9 * (-c + math.sqrt(c**2 + 4 * k)) / k
    if dt > limit:
        raise UnstableError(f"time step {dt} s is too large; use {limit:.2g} s or less, or softer connectors")


class _Sea:
    """Fast wave evaluation at the Gauss points.

    The spatial phase is rebuilt only when floats have moved relative to each other; the array's
    common drift is applied exactly at every step.
    """

    def __init__(self, waves: Waves, array: Array) -> None:
        self.w = waves
        self.d = waves.direction
        self.reference: np.ndarray | None = None
        # Average over the quarter of the float each point stands for: short waves cancel out.
        part = (np.sinc(waves.k * self.d[0] * array.float_length_x / 4 / np.pi)
                * np.sinc(waves.k * self.d[1] * array.float_length_y / 4 / np.pi))
        self.a = waves.amplitude * part * np.exp(-waves.k * array.draft)
        # Relative movement allowed before a rebuild: 0.05 rad of phase at a typical wavenumber.
        self.tolerance = 0.05 / math.sqrt(np.average(waves.k**2, weights=waves.amplitude**2))

    def at(self, points: np.ndarray, pos: np.ndarray, t: float):
        w = self.w
        s = pos[..., :2] @ self.d
        if self.reference is None or np.abs(s - self.reference - (s - self.reference).mean()).max() > self.tolerance:
            self.reference = s.copy()
            phase = (points[..., :2] @ self.d).reshape(-1, 1) * w.k
            self.table = np.concatenate([np.cos(phase), -np.sin(phase)], 1)
        drift = (s - self.reference).mean()
        c = self.a * np.exp(1j * (w.k * drift - w.omega * t + w.phase))
        along = 1 / np.tanh(w.k * w.depth)
        # Columns: elevation, along-wave speed, vertical speed, along-wave and vertical acceleration
        c = np.stack([c, c * w.omega * along, -1j * c * w.omega,
                      -1j * c * w.omega**2 * along, -c * w.omega**2], -1)
        q = self.table @ np.concatenate([c.real, c.imag])   # real part of the complex product
        eta, u, wz, au, aw = q.T.reshape(5, *points.shape[:-1])
        return eta, u[..., None] * self.d, wz, au[..., None] * self.d, aw
