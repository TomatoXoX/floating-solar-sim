# floating-solar-sim

Simulation of moored floating solar arrays, for reservoirs and lakes first.

**Status:** early research code. Checked against hand calculations, MoorDyn, PyChrono and
OpenFAST's HydroDyn, but not against measurements. Do not use it alone for design.

![The 3D viewer at the worst moment of the 25-float example](docs/viewer.jpg)

## Quick start
You need Python 3.10 or newer and Git.

**1. Install** (once):

    git clone https://github.com/TomatoXoX/floating-solar-sim
    cd floating-solar-sim
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -e .

In a new terminal later, go to the folder and run only the `activate` line again.

**2. See a simulation:**

    fpvsim view examples/patch.yaml

This simulates 25 floats in wind and waves, then opens a 3D page in your browser. The first run takes
a few minutes. Later runs are faster because the wave coefficients are saved.

**3. Make it yours:** copy an example, edit it in any text editor, and run it again.

    cp examples/patch.yaml my_site.yaml        # Windows: copy examples\patch.yaml my_site.yaml
    fpvsim view my_site.yaml

## Which command to use
| I want to | Command |
|---|---|
| Size mooring lines for all wind directions and water levels | `fpvsim static my_site.yaml` |
| Get peak loads in waves and gusts | `fpvsim dynamic my_site.yaml` |
| Watch the motion in 3D | `fpvsim view my_site.yaml` |
| Get wave coefficients for a large array | `fpvsim hydro my_site.yaml` |

Useful options (`fpvsim <command> --help` lists them all):
- `-o results/run.csv` saves the results of `static` or `dynamic` as a table for Excel.
- `--check-step` (dynamic) repeats the run with half the time step and shows how far the peaks move.
  Use it on every new case; if peaks move by more than a few percent, use a smaller `time_step`.
- `--duration 60` (view) runs a shorter simulation. It must be longer than `ramp`.
- `--no-open` (view) writes the page without opening it.

A sensible order for a new site: `static` to size the mooring, `view` on a small patch to see that it
behaves, then `dynamic --check-step` for the numbers.

## Which example to start from
| | `examples/patch.yaml` | `examples/reservoir.yaml` |
|---|---|---|
| Size | 25 floats (up to 52) | 1000 floats |
| Wave forces | Solved with Capytaine; floats shelter each other | Constants you supply |
| Best for | Connector loads and motion | Mooring of a whole array |

## What to change in the study file
Every value has its unit beside it. All values in the examples are illustrative, not a design.

| Section | Set this first |
|---|---|
| `array` | `columns`, `rows`, float size, `mass`, `panel_tilt_deg` |
| `wind` | `speed` at panel height; `front`, `back` and `side` coefficients |
| `water_levels` | Lowest, normal and highest level, as elevations |
| `mooring` | `lines_per_side`, `anchor_distance`, `bed_elevation`, `breaking_strength` |
| `criteria` | Required safety factor and largest allowed offset |
| `dynamic` | `wind_from_deg`, `water_level`, `duration`, `seed` |
| `dynamic: waves` | `height`, `period`, `from_deg` |
| `dynamic: connector` | `stiffness` and `breaking_strength` of your real connector |

## Reading the results
- **Safety factor** is strength divided by peak load. Below `minimum_safety_factor` the case fails.
- **Offset** is how far the whole array has moved. It fails above `maximum_offset`.
- **Freeboard** is the deck height above the water. Zero or less means water reaches the deck. This does
  not fail a case, so check it yourself.
- `static` and `dynamic` end with a pass or fail message.
- Peaks are taken after `ramp`, while loads are no longer building up. One short run is not a peak
  estimate: use 3600 s or more and several `seed` values.

## Using the 3D viewer
- **Play** starts it. The chart below is the timeline: click it to move in time.
- **Drag** to turn, **scroll** to zoom, **right-drag** to move. Keys: Space plays, arrows step.
- **Go to worst moment** jumps to the peak of the charted load and, for connector load and tilt, marks the float.
- **Click a float** for its tilt, loads and movement.
- **Mooring lines turn red** when they are below the required safety factor.
- **Enlarge motion** exaggerates movement so it is easier to see. The numbers do not change.

Each page is one file in `results/` that works offline, so you can send it to others. The water shows
the incoming waves only, not how the floats disturb them. 1000 floats for 60 s give about 14 MB.

## If something goes wrong
| Message | What to do |
|---|---|
| `fpvsim: command not found` | Run the `activate` line from the quick start again |
| `time step ... is too large` | Lower `time_step` to the value it suggests |
| `mesh too coarse for a ... s wave` | Raise `panels` under `hydro` to the number it gives |
| `... floats is too many for coupled wave analysis` | Use fewer floats, or `method: constant` as in `reservoir.yaml` |
| `... s is too long to view` | Add `--duration` with the value it suggests |
| `floats capsized or the solution diverged` | Try a smaller `time_step`; if it persists, check loads and mooring |
| `SyntaxWarning` from MoorPy | Harmless; it appears once after installing |

## Wave coefficients and mesh
With `hydro: {method: capytaine}`, wave forces, added mass and wave damping are solved for all floats
together. Results are kept in `~/.cache/fpvsim`, which is safe to delete. Patches are limited by memory:
52 floats at the default mesh of 8 panels per float edge.

**Mesh matters.** On thin floats a coarse mesh gives false resonances. fpvsim refuses meshes below 16
panels per wavelength, but still repeat important cases with more panels.

For larger arrays, `fpvsim hydro` prints the values of a middle float to use as constants.

## For developers
    pip install -e ".[test]"
    pytest

The exit code of `static` and `dynamic` is 1 if a criterion is not met. `prototypes/` holds the
independent checks: a hinged row in PyChrono (`conda install -c conda-forge pychrono=10`; its tests are
skipped without it) and a wave force comparison with OpenFAST.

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
