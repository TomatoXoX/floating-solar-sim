"""Run a static mooring study over wind directions and water levels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from fpvsim.layout import Array, Line, LineType, perimeter_mooring
from fpvsim.loads import WindCoefficients, current_load, wind_load
from fpvsim.static import EquilibriumError, solve


@dataclass(frozen=True)
class Study:
    array: Array
    lines: list[Line]
    wind: WindCoefficients
    wind_speed: float
    wind_directions: list[float]
    water_levels: list[float]
    current_speed: float
    current_drag: float
    current_friction: float
    minimum_safety_factor: float
    maximum_offset: float


def read_config(path: str | Path) -> dict[str, Any]:
    return _numbers(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_study(path: str | Path) -> Study:
    return build_study(read_config(path))


def _numbers(value: Any) -> Any:
    """PyYAML reads ``5.0e7`` (no sign in the exponent) as text; turn it into a number."""
    if isinstance(value, dict):
        return {k: _numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def build_study(cfg: dict[str, Any]) -> Study:
    array = Array(**cfg["array"])
    levels = [float(v) for v in cfg["water_levels"]]
    wind = dict(cfg["wind"])
    speed, directions = float(wind.pop("speed")), [float(d) for d in wind.pop("directions")]
    if not levels or not directions:
        raise ValueError("water_levels and wind.directions must not be empty")
    wind["shelter"] = tuple(wind.get("shelter", (1.0,)))
    mooring = dict(cfg["mooring"])
    lines = perimeter_mooring(array, LineType(**mooring.pop("line_type")), high_water=max(levels), **mooring)
    return Study(array, lines, WindCoefficients(**wind), speed, directions, levels,
                 **{f"current_{k}": float(v) for k, v in cfg["current"].items()},
                 **{k: float(v) for k, v in cfg["criteria"].items()})


def run_study(study: Study) -> pd.DataFrame:
    """One row per water level and wind direction. Current runs with the wind.

    A case without an equilibrium is kept, with ``passes`` false and the reason in ``error``.
    """
    rows = []
    for level in study.water_levels:
        for direction in study.wind_directions:
            wind = wind_load(study.array, study.wind, study.wind_speed, direction)
            current = current_load(study.array, study.current_speed, direction + 180,
                                   study.current_drag, study.current_friction)
            row: dict[str, Any] = {
                "water_level_m": level, "wind_from_deg": direction,
                "wind_force_N": float(np.hypot(*wind[:2])), "current_force_N": float(np.hypot(*current[:2])),
                "passes": False, "error": "",
            }
            try:
                eq = solve(study.lines, wind + current, level)
            except EquilibriumError as exc:
                row["error"] = str(exc)
            else:
                worst = max(eq.lines, key=lambda s: s.utilisation)
                sf = 1 / worst.utilisation
                row |= {
                    "offset_m": eq.offset, "yaw_deg": eq.yaw_deg, "worst_line": worst.name,
                    "max_tension_N": worst.tension, "safety_factor": sf,
                    "max_anchor_uplift_N": max(s.anchor_uplift for s in eq.lines),
                    "passes": sf >= study.minimum_safety_factor and eq.offset <= study.maximum_offset,
                }
            rows.append(row)
    return pd.DataFrame(rows)
