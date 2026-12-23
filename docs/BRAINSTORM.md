# Floating solar time-domain simulation: brainstorm

Status: exploration, December 2026. Nothing here is a validated design tool.

## Goal
Simulate a moored array of connected solar floats under wind, waves, current and
changing water level. Outputs: motions, connector loads, mooring tensions, and later energy yield.

## Finding
Searches found no maintained open-source structural/hydrodynamic simulator made for FPV.
Repos with FPV in the name cover yield, temperature or siting. General marine tools fill the gap.

## Options
| Option | Strength | Problem | Verdict |
|---|---|---|---|
| A. PyChrono + MoorDyn + our own FPV loads | Python, joints and moorings exist, prototype ran | We write and validate the hydrodynamics and wind | **Recommended** |
| B. SEA-Stack v1.3 (Chrono + potential flow + MoorDyn) | Hydrodynamics and irregular waves exist, MIT | Young; joints through C++; wind not mentioned in README | Benchmark; reconsider later |
| C. OpenFAST 5 | Mature | ElastoDyn moves one rigid platform; no panel wind | Benchmark for a single raft |
| D. DualSPHysics + Chrono + MoorDyn+ | Overtopping, slamming; published FPV validation | Particle CFD, too heavy for whole plants | Reference for a few floats |
| E. WEC-Sim | Mature multibody | Needs MATLAB/Simulink | Skip |

HydroChrono was archived in May 2026; SEA-Stack appears under the same organisation. pywecsim describes itself
as an unofficial AI-written reimplementation of WEC-Sim, so do not rely on it unchecked.

## Building blocks for option A
| Need | Tool | Licence |
|---|---|---|
| Bodies, hinges, time stepping | PyChrono 10 (conda-forge) | BSD-3 |
| Dynamic mooring | MoorDyn 2.7 | BSD-3 |
| Static mooring, first sizing | MoorPy 1.3 | BSD-3 |
| Added mass, radiation, diffraction | Capytaine 3.1 | Apache-2.0 per PyPI |
| Wind coefficients | Published tests first; PVade for CFD | PVade BSD-3 |
| Energy yield | pvlib | BSD-3 |

## Prototype results (prototypes/hinged_row.py)
One row of 2.5 m floats, 500 kg each, 20 m/s wind, 0.15 m amplitude / 4 s waves, 10 m depth,
four chain lines. One CPU core. Coefficients are assumed.

| Check | Result |
|---|---|
| Heave decay period, one float | 0.5718 s vs 0.5727 s theory (dt 0.0005 s) |
| Mean mooring force vs applied wind, 10 floats | 4595 N vs 4594 N |
| First hinge mean load vs statics, 40 floats | 20084 N vs 20078 N (dt 0.005 s) |

| Peak, 10 floats | dt 0.01 s | 0.005 s | 0.0025 s |
|---|---|---|---|
| Line tension (N) | 22986 | 5570 | 5144 |
| Hinge load (N) | 30288 | 8126 | 7480 |

Lessons:
1. dt = 0.01 s gives false tension spikes, even in calm water. Peaks still move about 8% between
   0.005 and 0.0025 s, so they are not converged. Every study needs a time-step check.
2. Solver choice matters. 40 floats at dt 0.005 s: SparseQR 1.36x real time, SparseLU 0.38x, same loads.
   160 floats with SparseLU: about 1.2x real time, measured over only 2 s.

Not covered: added mass, radiation, diffraction, irregular waves, current, wind gusts or uplift,
2D grids, connector flexibility, float-to-float contact, comparison with experiments.

## Wave force check against OpenFAST 5 (prototypes/openfast_hydrodyn_check.py)
Free 2.5 m floats in a regular 2.5 s, 0.05 m wave. fpvsim's motion is prescribed to HydroDyn, using
the same Capytaine coefficients, so this checks conventions, phases and coupling, not Capytaine itself.

| Largest difference, as a share of the wave force | Force | Moment |
|---|---|---|
| One float | 4.0% | 0.9% |
| Two floats, 1.5 m apart | 5.4% | 3.2% |

Wave forces are identical. The rest comes from HydroDyn rebuilding radiation from a table that ends
at 8.5-10 rad/s.

Lesson: the panel size must suit the draft as well as the wavelength. With an 8 cm draft, false
resonances appeared near 5.9, 7 and 8.5 rad/s for 6, 8 and 12 panels per edge.

## Hard problems
1. **Thin floats.** Added mass can exceed the float's own mass and needs implicit handling.
2. **Grid connections.** Rigid hinges in both directions form closed loops. Use flexible connectors.
3. **Plant scale.** Do not simulate every float. Simulate a detailed patch; represent the rest as
   larger equivalent rafts. Fast BEM interaction for thousands of floats is unrealistic.
4. **Wind.** Edge rows take more load than sheltered interior rows; coefficients must vary by position.
5. **Validation.** No open dataset found yet. Best lead: 1:13 pontoon array tests, rigid and hinged,
   https://doi.org/10.3390/en16135198 (full paper not read; host blocked).

## Proposed structure
    fpvsim/layout      floats, panels, connectors, mooring layout
    fpvsim/loads       hydrostatics, waves, current, wind
    fpvsim/solvers     static (MoorPy), dynamic (Chrono + MoorDyn)
    fpvsim/study       cases and parallel runs, from the OpenFAST toolbox
    fpvsim/post        statistics, plots, yield
    tests              analytic checks as automated tests

First target: reservoirs and lakes.

Change from option A: flexible connectors remove the rigid joints, so all floats are now advanced
together in NumPy instead of PyChrono. This needs no conda install and handles 1000 floats at about
real time. PyChrono stays as the independent reference; both agree within about 1% on hinge loads
and line tension for a moored row in waves.

## Milestones
1. **Done:** Analytic checks as tests; layout model; static mooring over wind directions and water levels.
2. **Done:** Dynamic 2D patch with flexible connectors, regular and irregular waves, gusts.
3. **Done:** Added mass, radiation and wave forces from Capytaine; one and two rafts compared with OpenFAST.
   Next refinement: frequency-dependent damping (memory effect) in the time simulation.
4. Compare with published tank tests. Until this passes, results are for research only.
5. Equivalent-raft model for whole plants, then GUI and energy yield.
