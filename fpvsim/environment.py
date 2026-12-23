"""Time-varying wind and waves."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from fpvsim.layout import G


def wavenumber(omega: float, depth: float) -> float:
    """Linear dispersion relation: omega^2 = g k tanh(k depth)."""
    deep = omega**2 / G
    return brentq(lambda k: G * k * math.tanh(k * depth) - omega**2, deep * 0.999, deep + omega / math.sqrt(G * depth))


@dataclass(frozen=True)
class Waves:
    """Sum of small-amplitude waves travelling in one direction."""

    amplitude: np.ndarray   # [m]
    omega: np.ndarray       # [rad/s]
    phase: np.ndarray
    k: np.ndarray           # wavenumber [rad/m]
    direction: np.ndarray   # unit vector of travel
    depth: float

    @classmethod
    def regular(cls, height: float, period: float, from_deg: float, depth: float) -> "Waves":
        return cls._make(np.array([height / 2]), np.array([2 * np.pi / period]), np.zeros(1), from_deg, depth)

    @classmethod
    def irregular(cls, height: float, period: float, from_deg: float, depth: float, seed: int,
                  gamma: float = 3.3, components: int = 80) -> "Waves":
        """JONSWAP sea with significant height ``height`` and peak period ``period``.

        Components carry equal energy at unequal frequencies, so the record does not repeat.
        """
        fp = 1 / period
        f = np.linspace(0.5 * fp, 4 * fp, 4000)
        sigma = np.where(f <= fp, 0.07, 0.09)
        spectrum = f**-5.0 * np.exp(-1.25 * (fp / f) ** 4) * gamma ** np.exp(-((f - fp) ** 2) / (2 * (sigma * fp) ** 2))
        energy = np.cumsum(spectrum)
        middle = (np.arange(components) + 0.5) / components
        rng = np.random.default_rng(seed)
        freq = np.interp(middle, energy / energy[-1], f)
        amplitude = np.full(components, math.sqrt(2 / components) * height / 4)
        return cls._make(amplitude, 2 * np.pi * freq, rng.uniform(0, 2 * np.pi, components), from_deg, depth)

    @classmethod
    def _make(cls, amplitude, omega, phase, from_deg, depth):
        if depth <= 0:
            raise ValueError("water depth must be positive")
        a = math.radians(from_deg + 180)
        k = np.array([wavenumber(w, depth) for w in omega])
        return cls(amplitude, omega, phase, k, np.array([math.sin(a), math.cos(a)]), depth)


def wind_factor(times: np.ndarray, mean: float, intensity: float, length_scale: float,
                seed: int, components: int = 400) -> np.ndarray:
    """Wind pressure relative to the mean-speed pressure, (U(t) / mean)^2.

    Kaimal spectrum, the same gust everywhere on the array at once. That is
    conservative for mooring load on a large array.
    """
    if intensity == 0 or mean == 0:
        return np.ones_like(times)
    f = np.geomspace(1e-3, 2.0, components + 1)
    centre = np.sqrt(f[1:] * f[:-1])
    n = centre * length_scale / mean
    variance = (4 * length_scale / mean) / (1 + 6 * n) ** (5 / 3) * np.diff(f)
    amplitude = np.sqrt(2 * variance / variance.sum()) * intensity
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, components)
    u = np.ones_like(times)
    for a, fc, p in zip(amplitude, centre, phase):
        u += a * np.cos(2 * np.pi * fc * times + p)
    return np.clip(u, 0, None) ** 2
