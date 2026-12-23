# floating-solar-sim

Simulation of moored floating solar arrays, for reservoirs and lakes first.

**Status:** early research code. Static results are checked against hand calculations and
MoorDyn, not against measurements. Do not use it alone for design.

## What works
- `fpvsim`: static mooring study over wind directions and water levels. Reports line tension,
  safety factor, anchor uplift and array offset for each case.
- `prototypes/hinged_row.py`: time-domain row of hinged floats with waves, wind and MoorDyn lines.

## Use
    pip install -e ".[test]"
    fpvsim examples/reservoir.yaml -o results/reservoir.csv
    pytest

The exit code is 1 if any case fails the criteria. All values in the example are illustrative.
The prototype also needs PyChrono: `conda install -c conda-forge pychrono=10`. Its tests are
skipped without it.

## Conventions
SI units. x = east, y = north. Wind directions are compass directions the wind comes **from**.
Water and bed levels are elevations on the same datum. Current runs with the wind.
Line lengths are `length_factor` times the straight distance at the highest water level.

## Limits of the static model
- The array is one rigid raft, so load sharing between lines is idealised and connector loads are not given.
- Wind load is horizontal only: no uplift, overturning or gust dynamics.
- Oblique wind is split into components along the array axes. This gives lower totals at diagonal
  angles than some tests may show; check it against your wind data.
- No waves. The vertical pull of the lines does not change the draft.
- The bed is level around each anchor, with no seabed friction.

See [docs/BRAINSTORM.md](docs/BRAINSTORM.md) for the options considered and the roadmap.
