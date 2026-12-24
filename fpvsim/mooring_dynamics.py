"""Dynamic mooring lines through MoorDyn."""
from __future__ import annotations

import ctypes
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

from fpvsim.layout import G, RHO_WATER, Line


class _Silence:
    """Send the process's standard output to nowhere: MoorDyn prints every step, whatever its verbosity."""

    def __init__(self) -> None:
        sys.stdout.flush()
        self._saved: int | None = os.dup(1)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 1)
        os.close(null)

    def end(self) -> None:
        if self._saved is not None:
            libc = ctypes.cdll.msvcrt if os.name == "nt" else ctypes.CDLL(None)
            libc.fflush(None)       # drop what C++ still has buffered before restoring
            os.dup2(self._saved, 1)
            os.close(self._saved)
            self._saved = None


class MoorDynLines:
    """Lines driven at their fairleads.

    MoorDyn is given a flat bed, so lines anchored at different elevations go in
    separate MoorDyn systems, each with its own depth. z = 0 is the still water surface.
    """

    def __init__(self, lines: Sequence[Line], water_level: float, positions: np.ndarray, segments: int = 15) -> None:
        import moordyn

        self._md = moordyn
        self._systems: list = []
        self._tmp = tempfile.TemporaryDirectory(prefix="fpvsim-")
        groups: dict[float, list[int]] = defaultdict(list)
        for i, line in enumerate(lines):
            if line.anchor[2] >= water_level:
                raise ValueError(f"anchor {line.name} is above water level {water_level} m")
            groups[line.anchor[2]].append(i)
        self._silence = _Silence()
        try:
            for bed, index in groups.items():
                path = Path(self._tmp.name) / f"system{len(self._systems)}.txt"
                path.write_text(_input([lines[i] for i in index], water_level - bed, positions[index], segments))
                system = moordyn.Create(str(path))
                self._systems.append((system, np.array(index)))
                moordyn.SetVerbosity(system, moordyn.LEVEL_ERR)
                moordyn.Init(system, positions[index].ravel().tolist(), [0.0] * (3 * len(index)))
        except BaseException:
            self.close()
            raise

    def step(self, positions: np.ndarray, velocities: np.ndarray, t: float, dt: float) -> np.ndarray:
        """Forces on the array at each fairlead, shape (lines, 3)."""
        out = np.empty_like(positions)
        for system, index in self._systems:
            f = self._md.Step(system, positions[index].ravel().tolist(), velocities[index].ravel().tolist(), t, dt)
            out[index] = np.reshape(f, (-1, 3))
        return out

    def nodes(self) -> np.ndarray:
        """Shape of every line from anchor to fairlead, (lines, nodes, 3)."""
        out: dict[int, list] = {}
        for system, index in self._systems:
            for j, i in enumerate(index):
                line = self._md.GetLine(system, j + 1)
                out[i] = [self._md.GetLineNodePos(line, n) for n in range(self._md.GetLineNumberNodes(line))]
        return np.array([out[i] for i in range(len(out))], "f4")

    def close(self) -> None:
        for system, _ in self._systems:
            self._md.Close(system)
        self._systems = []
        self._silence.end()
        self._tmp.cleanup()


def _input(lines: Sequence[Line], depth: float, fairleads: np.ndarray, segments: int) -> str:
    n = len(lines)
    types = {t: i + 1 for i, t in enumerate(dict.fromkeys(l.type for l in lines))}
    dt, type_rows = 1.0, []
    for t, i in types.items():
        volume = math.pi * t.diameter**2 / 4
        mass = t.wet_weight / G + RHO_WATER * volume
        shortest = min(l.length for l in lines if l.type == t) / segments
        dt = min(dt, 0.4 / (2 / shortest * math.sqrt(t.stiffness / mass)))
        type_rows.append(f"type{i} {t.diameter} {mass} {t.stiffness} -0.5 0 1.2 1.0 0.2 0.0")
    points = [f"{i + 1} Fixed {l.anchor[0]} {l.anchor[1]} {-depth} 0 0 0 0" for i, l in enumerate(lines)]
    points += [f"{n + i + 1} Coupled {p[0]} {p[1]} {p[2]} 0 0 0 0" for i, p in enumerate(fairleads)]
    rows = [f"{i + 1} type{types[l.type]} {i + 1} {n + i + 1} {l.length} {segments} -" for i, l in enumerate(lines)]
    return "\n".join([
        "fpvsim", "--- LINE TYPES ---", "Name Diam MassDen EA BA/-zeta EI Cd Ca CdAx CaAx",
        "(-) (m) (kg/m) (N) (N-s/-) (N-m^2) (-) (-) (-) (-)", *type_rows,
        "--- POINTS ---", "ID Type X Y Z M V CdA CA", "(#) (-) (m) (m) (m) (kg) (m^3) (m^2) (-)", *points,
        "--- LINES ---", "ID LineType AttachA AttachB UnstrLen NumSegs Outputs", "(-) (-) (-) (-) (m) (-) (-)", *rows,
        "--- OPTIONS ---", "0 writeLog", f"{dt:.3g} dtM", f"{RHO_WATER} rho", f"{G} g", f"{depth} WtrDpth",
        "3e6 kBot", "3e5 cBot", "2.0 dtIC", "60 TmaxIC", "0.001 threshIC", "--- end ---", ""])
