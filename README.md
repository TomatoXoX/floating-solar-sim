# floating-solar-sim

Simulation of moored floating solar arrays, for reservoirs and lakes first.

**Status:** early research code. Checked against hand calculations, MoorDyn, PyChrono and
OpenFAST's HydroDyn, but not against measurements. Do not use it alone for design.

## What works
- `fpvsim static`: mooring check over wind directions and water levels. Reports line tension,
  safety factor, anchor uplift and array offset.
- `fpvsim dynamic`: time-domain motion of every float, joined by flexible connectors, with regular
  or irregular waves, gusts and MoorDyn lines. Reports peak line and connector loads, offset, tilt
  and freeboard.
- `fpvsim view`: runs the same simulation and opens it as an interactive 3D page in your browser.
- Wave forces, added mass and wave damping for patches of floats, solved together with Capytaine, so
  floats shelter and push each other. Set `hydro: {method: capytaine}`; see `examples/patch.yaml`.
- `fpvsim hydro`: added mass and damping of a middle float, to use as constants for large arrays.
- `prototypes/hinged_row.py`: a PyChrono model of one hinged row, kept as an independent reference.

## Use
    pip install -e ".[test]"
    fpvsim static examples/reservoir.yaml -o results/static.csv
    fpvsim dynamic examples/reservoir.yaml --check-step -o results/dynamic.csv
    fpvsim dynamic examples/patch.yaml
    fpvsim view examples/patch.yaml
    fpvsim hydro examples/reservoir.yaml
    pytest

The exit code is 1 if a criterion is not met. All values in the example are illustrative.
Always use `--check-step` on a new case: it repeats the run with half the time step and shows how
far the peaks move. 1000 floats with 24 lines run at roughly real time on one core.

### Viewing a simulation
`fpvsim view study.yaml` writes one file, `results/<study>.html`, and opens it. It needs no other
software or internet, so you can send it to others. Press Play, drag to turn, scroll to zoom, click a
float for its numbers, and click the chart to move in time. "Go to worst moment" jumps to the peak of
the charted load. Use `--duration 60` for a shorter run and `--no-open` to only write the file.
The water shows the incoming waves only, not how the floats disturb them. 1000 floats for 60 s give
about 14 MB.

The first Capytaine run of a case takes minutes on one core; results are kept in `~/.cache/fpvsim`.
Patches are limited by memory: 52 floats at the default mesh of 8 panels per float edge.
**Mesh matters.** On thin floats a coarse mesh gives false resonances. fpvsim refuses meshes below 16
panels per wavelength, but still repeat important cases with more panels.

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
- With `method: constant`, added mass and damping are values you supply. Floats do not shelter each
  other, so inner floats see the full wave. On `examples/patch.yaml` (80 s), constants from
  `fpvsim hydro` gave 45% higher peak connector load and 18% higher line tension than `capytaine`.
- With `method: capytaine`, added mass and damping are held at their values for the peak wave period.
  For free 2.5 m floats in a 2.5 s irregular sea this changed heave by up to 11% and overstated tilt
  by 15-65% compared with frequency-dependent values. Wave forces do vary with frequency.
- Water forces are linear, for small waves and motions. There is no wave drift force.
- Waves are linear and travel in one direction. Overtopping is not modelled; watch the freeboard.
- Gusts hit the whole array at once, which overstates mooring load on large arrays.
- Wind lift follows from pressure normal to the panel. Coefficients do not change with tilt.
- Connectors are equally stiff in every direction, with no slack or friction. Floats are rigid.
- The centre of gravity is at the float's centre; panel height is not included in its inertia.
- One short run is not a peak estimate. Use long runs with several seeds.

See [docs/BRAINSTORM.md](docs/BRAINSTORM.md) for the options considered and the roadmap.
