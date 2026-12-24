"""Run the time-domain simulation described in a study file."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fpvsim.dynamic import Connector, Hydro, Loads, Result, simulate
from fpvsim.environment import Waves, wind_factor
from fpvsim.hydrodynamics import WaveBody, solve_waves
from fpvsim.layout import LineType
from fpvsim.loads import current_load, wind_force_per_float, wind_lift_per_float
from fpvsim.study import Study, build_study, read_config


@dataclass(frozen=True)
class DynamicStudy:
    base: Study
    hydro: Hydro
    connector: Connector
    waves: Waves | None
    body: WaveBody | None
    wind_from_deg: float
    wind_height: float
    turbulence_intensity: float
    turbulence_length: float
    water_level: float
    duration: float
    ramp: float
    time_step: float
    seed: int


CACHE = Path.home() / ".cache" / "fpvsim"     # solved wave coefficients; safe to delete


def load_dynamic_study(path: str | Path) -> DynamicStudy:
    return build_dynamic_study(read_config(path))


def build_dynamic_study(cfg: dict[str, Any]) -> DynamicStudy:
    if "dynamic" not in cfg:
        raise ValueError("the study file has no 'dynamic' section")
    base = build_study(cfg)
    d = dict(cfg["dynamic"])
    level, seed = float(d.pop("water_level")), int(d.pop("seed"))
    wave = dict(d.pop("waves", None) or {})
    waves = None
    if wave:
        kind = wave.pop("type")
        depth = level - float(np.mean([l.anchor[2] for l in base.lines]))
        if kind == "irregular":
            waves = Waves.irregular(depth=depth, seed=seed, **wave)
        elif kind == "regular":
            waves = Waves.regular(depth=depth, **wave)
        else:
            raise ValueError(f"waves.type must be 'regular' or 'irregular', not {kind!r}")
    hydro, body = dict(d.pop("hydro")), None
    method = hydro.pop("method", "constant")
    if method == "capytaine":
        if waves is None:
            raise ValueError("hydro.method 'capytaine' needs waves")
        panels = int(hydro.pop("panels", 8))
        body = solve_waves(base.array, waves, 2 * np.pi / float(cfg["dynamic"]["waves"]["period"]), panels, cache=CACHE)
        hydro |= dict(added_mass_heave=0.0, added_mass_surge=0.0)
    elif method != "constant":
        raise ValueError(f"hydro.method must be 'constant' or 'capytaine', not {method!r}")
    return DynamicStudy(base, Hydro(**hydro), Connector(**d.pop("connector")), waves, body,
                        water_level=level, seed=seed, **{k: float(v) for k, v in d.items()})


def run_dynamic_study(study: DynamicStudy, time_step: float | None = None, track_step: float = 0) -> Result:
    """``track_step`` > 0 also records the motion of every float at about that interval [s]."""
    dt = time_step or study.time_step
    b, a = study.base, study.base.array
    wind_x, wind_y = wind_force_per_float(a, b.wind, b.wind_speed, study.wind_from_deg)
    # Offset seeds keep gust and wave phases independent.
    gust = wind_factor(np.arange(int(round(study.duration / dt))) * dt, b.wind_speed,
                       study.turbulence_intensity, study.turbulence_length, study.seed + 1)
    current = current_load(a, b.current_speed, study.wind_from_deg + 180, b.current_drag, b.current_friction)
    loads = Loads(wind_x, wind_y, wind_lift_per_float(a, wind_y), gust, study.wind_height,
                  (current[0] / a.count, current[1] / a.count))
    return simulate(a, study.hydro, study.connector, loads, study.duration, dt, study.waves, b.lines,
                    study.water_level, study.ramp, output_every=max(1, round(0.05 / dt)), body=study.body,
                    track_every=max(1, round(track_step / dt)) if track_step else 0)


def summarise(study: DynamicStudy, r: Result) -> dict[str, float]:
    """Peaks after the ramp."""
    late = r.time >= study.ramp
    line_types: list[LineType] = [l.type for l in study.base.lines]
    tension = r.tension[late].max(0)
    connector = max(r.connector_peak_x.max(initial=0), r.connector_peak_y.max(initial=0))
    return {
        "peak_line_tension_N": float(tension.max()),
        "line_safety_factor": float(min(t.breaking_strength / v for t, v in zip(line_types, tension))),
        "peak_connector_load_N": float(connector),
        "connector_safety_factor": float(study.connector.breaking_strength / connector) if connector else float("inf"),
        "peak_offset_m": float(np.hypot(*r.offset[late].T).max()),
        "peak_tilt_deg": float(r.tilt_peak.max()),
        "minimum_freeboard_m": float(r.freeboard[late].min()),
    }


def history(study: DynamicStudy, r: Result) -> pd.DataFrame:
    data = {"time_s": r.time, "offset_x_m": r.offset[:, 0], "offset_y_m": r.offset[:, 1],
            "max_connector_N": r.connector, "max_tilt_deg": r.tilt, "min_freeboard_m": r.freeboard}
    data |= {f"tension_{l.name}_N": r.tension[:, i] for i, l in enumerate(study.base.lines)}
    return pd.DataFrame(data)
