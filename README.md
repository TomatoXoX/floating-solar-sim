# floating-solar-sim

Simulation of moored floating solar arrays, for reservoirs and lakes first.

**Status:** early research code. Checked against hand calculations, MoorDyn and PyChrono, but
not against measurements. Do not use it alone for design.

## What works
- `fpvsim static`: mooring check over wind directions and water levels. Reports line tension,
  safety factor, anchor uplift and array offset.
- `fpvsim dynamic`: time-domain motion of every float, joined by flexible connectors, with regular
  or irregular waves, gusts and MoorDyn lines. Reports peak line and connector loads, offset, tilt
  and freeboard.
- `prototypes/hinged_row.py`: a PyChrono model of one hinged row, kept as an independent reference.

## Use
    pip install -e ".[test]"
    fpvsim static examples/reservoir.yaml -o results/static.csv
    fpvsim dynamic examples/reservoir.yaml --check-step -o results/dynamic.csv
    pytest

The exit code is 1 if a criterion is not met. All values in the example are illustrative.
Always use `--check-step` on a new case: it repeats the run with half the time step and shows how
far the peaks move. 1000 floats with 24 lines run at roughly real time on one core.

The reference model needs PyChrono: `conda install -c conda-forge pychrono=10`. Its tests are
skipped without it.

## Conventions
SI units. x = east, y = north. Wind directions are compass directions the wind comes **from**.
Water and bed levels are elevations on the same datum. Current runs with the wind.
Wave directions are also where waves come **from**.
Line lengths are `length_factor` times the straight distance at the highest water level.

## Limits of the static model
- The array is one rigid raft, so load sharing between lines is idealised and connector loads are not given.
- Wind load is horizontal only: no uplift, overturning or gust dynamics.
- Oblique wind is split into components along the array axes. This gives lower totals at diagonal
  angles than some tests may show; check it against your wind data.
- No waves. The vertical pull of the lines does not change the draft.
- The bed is level around each anchor, with no seabed friction.

## Limits of the dynamic model
- Added mass and damping are constants you supply. Floats do not shelter each other from waves,
  so inner floats see the full wave; there is no radiation, diffraction or drift force.
- Waves are linear and travel in one direction. Overtopping is not modelled; watch the freeboard.
- Gusts hit the whole array at once, which overstates mooring load on large arrays.
- Wind lift follows from pressure normal to the panel. Coefficients do not change with tilt.
- Connectors are equally stiff in every direction, with no slack or friction. Floats are rigid.
- The centre of gravity is at the float's centre; panel height is not included in its inertia.
- One short run is not a peak estimate. Use long runs with several seeds.

See [docs/BRAINSTORM.md](docs/BRAINSTORM.md) for the options considered and the roadmap.
