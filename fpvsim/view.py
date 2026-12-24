"""Write a simulation as one web page with an interactive 3D view. The page needs no internet."""
from __future__ import annotations

import base64
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from fpvsim.dynamic import Result, _per_float
from fpvsim.dynamic_study import DynamicStudy, summarise

WEB = Path(__file__).parent / "web"
MAX_POSES = 6_000_000        # floats x frames; about 110 MB


def check_size(study: DynamicStudy, step: float = 0.1) -> None:
    poses = study.base.array.count * study.duration / step
    if poses > MAX_POSES:
        longest = MAX_POSES * step / study.base.array.count
        raise ValueError(f"{study.duration:g} s is too long to view for this array; use --duration {longest:.0f} or less")


def _pack(values: np.ndarray) -> dict[str, Any]:
    """16-bit integers with one scale per channel (last axis)."""
    flat = values.reshape(-1, values.shape[-1])
    scale = np.maximum(np.abs(flat).max(0, initial=0), 1e-9) / 32767
    data = np.round(flat / scale).astype("<i2")
    return {"scale": scale.tolist(), "data": base64.b64encode(data.tobytes()).decode()}


def page_data(study: DynamicStudy, result: Result, name: str) -> dict[str, Any]:
    if result.track is None:
        raise ValueError("run the study with track_step to view it")
    a, t, base = study.base.array, result.track, study.base
    shape = (len(t.time), a.count)
    home = np.concatenate([a.centres(), np.full((a.rows, a.columns, 1), a.float_height / 2 - a.draft)], -1).reshape(-1, 3)
    quat = t.rotation.reshape(*shape, 4)
    quat = quat * np.where(quat[..., :1] < 0, -1, 1)          # w can then be rebuilt from x, y, z
    floats = np.concatenate([t.position.reshape(*shape, 3) - home, quat[..., 1:],
                             t.connector.reshape(*shape, 1)], -1)
    sea = None
    if study.waves is not None:
        w = study.waves
        sea = dict(amplitude=w.amplitude.tolist(), omega=w.omega.tolist(), k=w.k.tolist(), phase=w.phase.tolist(),
                   direction=w.direction.tolist())
    d = study.wind_from_deg
    return dict(
        name=name, rows=a.rows, columns=a.columns, home=home.round(4).tolist(),
        size=[a.float_length_x, a.float_length_y, a.float_height], panel_area=a.panel_area,
        panel_tilt=math.radians(a.panel_tilt_deg), ramp=study.ramp, wind_from=d, wind_speed=base.wind_speed,
        waves=sea, required=base.minimum_safety_factor, max_offset=base.maximum_offset,
        connector_strength=study.connector.breaking_strength if math.isfinite(study.connector.breaking_strength) else None,
        frames=t.time.round(4).tolist(), floats=_pack(floats),
        connector_peak=_per_float(result.connector_peak_x, result.connector_peak_y, (a.rows, a.columns)).ravel().round(1).tolist(),
        tilt_peak=result.tilt_peak.ravel().round(3).tolist(),
        lines=dict(names=[l.name for l in base.lines], strength=[l.type.breaking_strength for l in base.lines],
                   nodes=int(t.lines.shape[2]), **_pack(t.lines)),
        history=dict(time=result.time.round(4).tolist(), tension=_pack(result.tension),
                     connector=result.connector.round(1).tolist(), tilt=result.tilt.round(3).tolist(),
                     offset=np.hypot(*result.offset.T).round(4).tolist(), freeboard=result.freeboard.round(4).tolist()),
        summary=summarise(study, result) if base.lines else None)


def write_page(path: Path, study: DynamicStudy, result: Result, name: str) -> None:
    data = json.dumps(page_data(study, result, name), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    page = (WEB / "view.html").read_text(encoding="utf-8")
    for key, value in (("@TITLE@", html.escape(name)), ("@THREE@", (WEB / "three.min.js").read_text(encoding="utf-8")),
                       ("@DATA@", data)):
        page = page.replace(key, value, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
