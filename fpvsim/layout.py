"""Array and mooring geometry."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RHO_WATER = 1000.0
G = 9.81


@dataclass(frozen=True)
class Array:
    """Rectangular grid of identical floats, centred on the origin.

    Columns run west to east and rows south to north. Panels tilt towards south
    (or north, which gives the same frontal area).
    """

    columns: int
    rows: int
    pitch_x: float          # centre-to-centre spacing [m]
    pitch_y: float
    float_length_x: float   # one float [m]
    float_length_y: float
    float_height: float
    mass: float             # float + panel + ballast [kg]
    panel_area: float       # per float [m2]
    panel_tilt_deg: float
    side_area: float        # area facing east/west wind, per float [m2]

    def __post_init__(self) -> None:
        if self.columns < 1 or self.rows < 1:
            raise ValueError("columns and rows must be at least 1")
        for name in ("float_length_x", "float_length_y", "float_height", "mass", "panel_area"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.pitch_x < self.float_length_x or self.pitch_y < self.float_length_y:
            raise ValueError("floats overlap: pitch is smaller than float length")
        if not 0 <= self.panel_tilt_deg <= 90 or self.side_area < 0:
            raise ValueError("panel_tilt_deg must be 0-90 and side_area not negative")
        if self.draft >= self.float_height:
            raise ValueError(f"float sinks: draft {self.draft:.2f} m >= height {self.float_height:.2f} m")

    @property
    def count(self) -> int:
        return self.columns * self.rows

    @property
    def draft(self) -> float:
        """Draft from float weight alone; mooring line weight is not included."""
        return self.mass / (RHO_WATER * self.float_length_x * self.float_length_y)

    @property
    def size(self) -> tuple[float, float]:
        """Outer dimensions (x, y) [m]."""
        return ((self.columns - 1) * self.pitch_x + self.float_length_x,
                (self.rows - 1) * self.pitch_y + self.float_length_y)

    @property
    def frontal_area(self) -> float:
        """Panel area seen by north/south wind, per float [m2]."""
        return self.panel_area * math.sin(math.radians(self.panel_tilt_deg))

    def centres(self) -> np.ndarray:
        """Float centres, shape (rows, columns, 2)."""
        x = (np.arange(self.columns) - (self.columns - 1) / 2) * self.pitch_x
        y = (np.arange(self.rows) - (self.rows - 1) / 2) * self.pitch_y
        return np.stack(np.meshgrid(x, y), axis=-1)


@dataclass(frozen=True)
class LineType:
    wet_weight: float         # [N/m]
    stiffness: float          # EA [N]
    breaking_strength: float  # MBL [N]
    diameter: float = 0.03    # volume-equivalent [m]; only used for dynamic lines

    def __post_init__(self) -> None:
        if min(self.wet_weight, self.stiffness, self.breaking_strength, self.diameter) <= 0:
            raise ValueError("line properties must be positive (buoyant lines are not supported)")


@dataclass(frozen=True)
class Line:
    name: str
    fairlead: tuple[float, float]       # on the undisplaced array [m]
    anchor: tuple[float, float, float]  # x, y, bed elevation [m]
    length: float                       # unstretched [m]
    type: LineType


_SIDES = {"east": (1, 0), "west": (-1, 0), "north": (0, 1), "south": (0, -1)}


def perimeter_mooring(array: Array, line_type: LineType, lines_per_side: int, anchor_distance: float,
                      bed_elevation: dict[str, float], high_water: float, length_factor: float) -> list[Line]:
    """Evenly spaced lines, perpendicular to each side.

    Lengths are ``length_factor`` times the straight anchor-to-fairlead distance at
    high water, so that rising water cannot leave a line too short.
    """
    if lines_per_side < 1 or anchor_distance <= 0:
        raise ValueError("lines_per_side and anchor_distance must be positive")
    if length_factor < 1:
        raise ValueError("length_factor below 1 pretensions every line at high water")
    if set(bed_elevation) != set(_SIDES):
        raise ValueError(f"bed_elevation needs exactly these sides: {', '.join(_SIDES)}")
    half = np.array(array.size) / 2
    lines = []
    for side, normal in _SIDES.items():
        n = np.array(normal, float)
        along = np.array([abs(n[1]), abs(n[0])])
        for i in range(lines_per_side):
            fairlead = n * half + along * half * ((2 * i + 1) / lines_per_side - 1)
            anchor = fairlead + n * anchor_distance
            bed = bed_elevation[side]
            length = length_factor * math.hypot(anchor_distance, high_water - bed)
            lines.append(Line(f"{side}-{i + 1}", (float(fairlead[0]), float(fairlead[1])),
                              (float(anchor[0]), float(anchor[1]), float(bed)), length, line_type))
    return lines
