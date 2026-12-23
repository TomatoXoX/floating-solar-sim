"""Added mass, radiation damping and wave forces from the Capytaine boundary element solver.

All floats are solved together, so neighbours shelter and push each other. Values are linear:
small waves and small motions about the undisplaced layout.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from fpvsim.environment import Waves, wavenumber
from fpvsim.layout import G, RHO_WATER, Array

DOFS = ("Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw")
MAX_PANELS = 5000          # about 1 GB of memory
# Panels per wavelength. A coarser mesh on a thin float gives false resonances, not just rounding error.
MIN_PANELS_RADIATION = 16
MIN_PANELS_EXCITATION = 8


@dataclass(frozen=True)
class WaveBody:
    """Coupled coefficients. Order: float by float (west to east, then north), six motions each."""

    omega: float               # frequency of added_mass and damping [rad/s]
    added_mass: np.ndarray     # (6n, 6n)
    damping: np.ndarray        # (6n, 6n)
    excitation_omega: np.ndarray   # (m,)
    excitation: np.ndarray     # (m, 6n) complex, per metre of wave amplitude, relative to the wave at each float

    def excitation_for(self, waves: Waves, array: Array) -> tuple[np.ndarray, float]:
        """Complex force (component, 6n) for each wave component, referred to the array centre.

        Also returns the share of wave energy too short for the mesh, which is left out.
        """
        w, table = waves.omega, self.excitation
        if len(self.excitation_omega) == 1:
            x = np.repeat(table, len(w), 0)
            inside = np.isclose(w, self.excitation_omega[0])
        else:
            x = np.stack([np.interp(w, self.excitation_omega, c.real) + 1j * np.interp(w, self.excitation_omega, c.imag)
                          for c in table.T], -1)
            inside = (w >= self.excitation_omega[0] - 1e-9) & (w <= self.excitation_omega[-1] + 1e-9)
        along = (array.centres().reshape(-1, 2) @ waves.direction).repeat(6)
        energy = waves.amplitude**2
        return x * inside[:, None] * np.exp(1j * np.outer(waves.k, along)), float(energy[~inside].sum() / energy.sum())


def solve_waves(array: Array, waves: Waves, omega: float, panels: int = 8, frequencies: int = 14,
                cache: Path | None = None) -> WaveBody:
    """Coefficients at ``omega`` and wave forces across the frequencies in ``waves``.

    ``panels`` is the number of mesh panels along each float edge, packed towards the corners.
    For a thin float in a 2.5 s wave, 5 gives heave forces about 5% high, 8 about 2% and 12 about
    0.5%. Waves too short for the mesh are left out, with a warning if they hold over 5% of the energy.
    """
    size = panels * (panels + 4)
    if array.count * size > MAX_PANELS:
        raise ValueError(f"{array.count} floats is too many for coupled wave analysis with {panels} panels per edge "
                         f"(limit {MAX_PANELS // size}); use a smaller patch, or hydro.method 'constant'")
    if panels < 2 or frequencies < 2:
        raise ValueError("panels and frequencies must be at least 2")
    panel = max(array.float_length_x, array.float_length_y) / panels
    needed = math.ceil(MIN_PANELS_RADIATION * panel * panels * wavenumber(omega, waves.depth) / (2 * math.pi) - 1e-9)
    if panels < needed:
        raise ValueError(f"mesh too coarse for a {2 * math.pi / omega:.2f} s wave; use at least {needed} panels")
    k_max = 2 * math.pi / (MIN_PANELS_EXCITATION * panel)
    top = math.sqrt(G * k_max * math.tanh(k_max * waves.depth))
    lost = float((waves.amplitude**2)[waves.omega > top].sum() / (waves.amplitude**2).sum())
    if lost > 0.05:
        warnings.warn(f"{lost:.0%} of the wave energy is too short for the mesh and is left out; increase panels",
                      stacklevel=2)
    if len(waves.omega) == 1:
        grid = waves.omega.copy()
    else:
        grid = np.linspace(waves.omega.min(), min(waves.omega.max(), top), frequencies)

    path = None
    if cache is not None:
        key = json.dumps([2, asdict(array), waves.depth, waves.direction.tolist(), omega, grid.tolist(), panels])
        path = cache / f"{hashlib.sha256(key.encode()).hexdigest()[:20]}.npz"
        if path.exists():
            with np.load(path) as d:
                return WaveBody(omega, d["a"], d["b"], grid, d["x"])

    a, b = radiation(array, omega, waves.depth, panels)
    b = check_passive(a, b, omega)
    x = np.stack([excitation(array, w, waves.depth, waves.direction, panels) for w in grid])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, a=a, b=b, x=x)
    return WaveBody(omega, a, b, grid, x)


def check_passive(a: np.ndarray, b: np.ndarray, omega: float) -> np.ndarray:
    """Refuse coefficients that would feed energy into a time simulation; return cleaned damping.

    The usual cause is a mesh that is too coarse. Resonance of water between floats can also make
    added mass negative; that is real at one frequency, but cannot be used as a constant in time.
    """
    ea = np.linalg.eigvalsh(a)
    eb, vectors = np.linalg.eigh(b)
    if ea[0] < -1e-3 * ea[-1] or eb[0] < -0.02 * eb[-1]:
        raise ValueError(f"added mass or damping is negative at a {2 * math.pi / omega:.2f} s period, so it cannot be "
                         "used in time; use more panels, or a longer wave period if that does not help")
    return (vectors * np.clip(eb, 0, None)) @ vectors.T      # removes slight negative mesh noise


def radiation(array: Array, omega: float, depth: float, panels: int) -> tuple[np.ndarray, np.ndarray]:
    """Added mass and damping matrices (6n, 6n) at one frequency."""
    import capytaine as cpt

    body, names = _body(array, panels)
    problems = [cpt.RadiationProblem(body=body, radiating_dof=d, omega=omega, water_depth=_depth(omega, depth),
                                     rho=RHO_WATER) for d in names]
    results = _solver().solve_all(problems, keep_details=False, progress_bar=False)
    a = np.array([[r.added_masses[d] for d in names] for r in results])
    b = np.array([[r.radiation_dampings[d] for d in names] for r in results])
    return (a + a.T) / 2, (b + b.T) / 2      # symmetric in theory; removes mesh noise


def excitation(array: Array, omega: float, depth: float, direction: np.ndarray, panels: int) -> np.ndarray:
    """Complex wave force (6n,) per metre, with each float's own wave phase taken out."""
    import capytaine as cpt
    from capytaine.bem.airy_waves import froude_krylov_force

    body, names = _body(array, panels)
    problem = cpt.DiffractionProblem(body=body, omega=omega, wave_direction=math.atan2(direction[1], direction[0]),
                                     water_depth=_depth(omega, depth), rho=RHO_WATER)
    scattered = _solver().solve(problem, keep_details=False).forces
    incident = froude_krylov_force(problem)
    along = (array.centres().reshape(-1, 2) @ direction).repeat(6)
    return np.array([scattered[d] + incident[d] for d in names]) * np.exp(-1j * wavenumber(omega, depth) * along)


def _solver():
    import capytaine as cpt

    logging.getLogger("capytaine").setLevel(logging.ERROR)
    return cpt.BEMSolver()


def _depth(omega: float, depth: float) -> float:
    """Treat water deeper than two thirds of a wavelength as infinitely deep: much faster."""
    return math.inf if wavenumber(omega, depth) * depth > 4 else depth


def _body(array: Array, panels: int):
    import capytaine as cpt

    bodies, names = [], []
    vertices, faces = _hull(array.float_length_x, array.float_length_y, array.draft, panels)
    z = array.float_height / 2 - array.draft      # float centre, where forces and motions are referred to
    for i, (x, y) in enumerate(array.centres().reshape(-1, 2)):
        mesh = cpt.Mesh(vertices=vertices + (x, y, 0), faces=faces)
        centre = (float(x), float(y), z)
        bodies.append(cpt.FloatingBody(mesh=mesh, name=f"f{i}", center_of_mass=centre,
                                       dofs=cpt.rigid_body_dofs(rotation_center=centre)))
        names += [f"f{i}__{d}" if array.count > 1 else d for d in DOFS]
    return (bodies[0].join_bodies(*bodies[1:]) if len(bodies) > 1 else bodies[0]), names


def _hull(lx: float, ly: float, draft: float, panels: int) -> tuple[np.ndarray, np.ndarray]:
    """Bottom and sides of a box, with panels packed towards the edges where the flow changes fastest."""
    s = -np.cos(np.linspace(0, np.pi, panels + 1)) / 2
    vertices: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []

    def quad(*points: tuple[float, float, float]) -> None:
        faces.append(list(range(len(vertices), len(vertices) + 4)))
        vertices.extend(points)

    for a, b in zip(s[:-1], s[1:]):
        for c, d in zip(s[:-1], s[1:]):
            quad((a * lx, c * ly, -draft), (a * lx, d * ly, -draft), (b * lx, d * ly, -draft), (b * lx, c * ly, -draft))
        for y, (p, q) in ((-ly / 2, (a, b)), (ly / 2, (b, a))):
            quad((p * lx, y, -draft), (q * lx, y, -draft), (q * lx, y, 0), (p * lx, y, 0))
        for x, (p, q) in ((lx / 2, (a, b)), (-lx / 2, (b, a))):
            quad((x, p * ly, -draft), (x, q * ly, -draft), (x, q * ly, 0), (x, p * ly, 0))
    return np.array(vertices), np.array(faces)
