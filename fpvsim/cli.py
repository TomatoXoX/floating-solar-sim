"""Command line: ``fpvsim static``, ``fpvsim dynamic``, ``fpvsim view`` and ``fpvsim hydro``, each with a study file."""
from __future__ import annotations

import argparse
import sys
import webbrowser
from dataclasses import replace
from pathlib import Path

import numpy as np

from fpvsim.dynamic_study import CACHE, build_dynamic_study, history, load_dynamic_study, run_dynamic_study, summarise
from fpvsim.hydrodynamics import solve_waves
from fpvsim.dynamic import UnstableError
from fpvsim.view import check_size, write_page
from fpvsim.study import load_study, read_config, run_study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Moored floating solar array simulation")
    commands = parser.add_subparsers(dest="command", required=True)
    static = commands.add_parser("static", help="mooring check over wind directions and water levels")
    dynamic = commands.add_parser("dynamic", help="time-domain simulation with waves and gusts")
    view = commands.add_parser("view", help="run the time-domain simulation and open a 3D view of it in the browser")
    view.add_argument("study", type=Path)
    view.add_argument("-o", "--output", type=Path, help="page to write (default: results/<study name>.html)")
    view.add_argument("--duration", type=float, help="simulate this many seconds instead of the study's duration")
    view.add_argument("--no-open", action="store_true", help="write the page without opening it")
    hydro = commands.add_parser("hydro", help="added mass and damping of a middle float in a small patch, from Capytaine")
    hydro.add_argument("study", type=Path)
    hydro.add_argument("--patch", type=int, default=5, help="floats along each side of the patch (default 5)")
    hydro.add_argument("--panels", type=int, default=8, help="mesh panels along each float edge (default 8)")
    for command in (static, dynamic):
        command.add_argument("study", type=Path)
        command.add_argument("-o", "--output", type=Path, help="write results to this CSV file")
    dynamic.add_argument("--check-step", action="store_true",
                         help="repeat with half the time step and report how much the peaks change")
    args = parser.parse_args(argv)
    if args.command == "hydro":
        return _hydro(args)
    if args.command == "view":
        return _view(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    return _static(args) if args.command == "static" else _dynamic(args)


def _view(args: argparse.Namespace) -> int:
    try:
        study = load_dynamic_study(args.study)
        if args.duration:
            study = replace(study, duration=args.duration)
        check_size(study)
        print(f"Simulating {study.base.array.count} floats for {study.duration:g} s. Large arrays take minutes...", flush=True)
        result = run_dynamic_study(study, track_step=0.1)
    except (OSError, ValueError, UnstableError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    page = args.output or Path("results") / f"{args.study.stem}.html"
    write_page(page, study, result, args.study.stem)
    print(f"Wrote {page} ({page.stat().st_size / 1e6:.0f} MB). Open it in any browser; it needs no internet.")
    if not args.no_open:
        webbrowser.open(page.resolve().as_uri())
    return 0


def _hydro(args: argparse.Namespace) -> int:
    cfg = read_config(args.study)
    unused = dict(added_mass_heave=0, added_mass_surge=0, damping_heave=0, damping_surge=0)
    study = build_dynamic_study({**cfg, "dynamic": {**cfg["dynamic"], "hydro": unused}})
    if study.waves is None:
        raise SystemExit("the study has no waves")
    n = args.patch
    patch = replace(study.base.array, columns=n, rows=n)
    period = float(cfg["dynamic"]["waves"]["period"])
    body = solve_waves(patch, study.waves, 2 * np.pi / period, args.panels, cache=CACHE)
    middle = 6 * (n * n // 2)
    print(f"Middle float of a {n} x {n} patch, wave period {period:g} s:")
    for name, unit, matrix in (("added_mass", "kg", body.added_mass), ("damping", "N s/m", body.damping)):
        for direction, i in (("heave", 2), ("surge", 0)):
            print(f"  {name + '_' + direction + ':':20s}{matrix[middle + i, middle + i]:9.0f}   # {unit}")
    print("Constants leave out sheltering between floats, so loads can come out high. Compare a patch with\n"
          "method: capytaine before relying on them.")
    return 0


def _dynamic(args: argparse.Namespace) -> int:
    study = load_dynamic_study(args.study)
    result = run_dynamic_study(study)
    summary = summarise(study, result)
    if args.output:
        history(study, result).to_csv(args.output, index=False)
    half = summarise(study, run_dynamic_study(study, study.time_step / 2)) if args.check_step else None

    print(f"{study.base.array.count} floats, {study.duration:g} s, time step {study.time_step:g} s")
    for name, value in summary.items():
        change = f"   ({half[name] / value - 1:+.1%} with half the step)" if half and value else ""
        print(f"  {name:26s}{value:12.2f}{change}")
    ok = (summary["line_safety_factor"] >= study.base.minimum_safety_factor
          and summary["connector_safety_factor"] >= study.base.minimum_safety_factor
          and summary["peak_offset_m"] <= study.base.maximum_offset)
    print("pass" if ok else "FAIL: a criterion is not met")
    return 0 if ok else 1


def _static(args: argparse.Namespace) -> int:
    study = load_study(args.study)
    results = run_study(study)
    if args.output:
        results.to_csv(args.output, index=False)

    a = study.array
    print(f"{a.count} floats, {a.size[0]:.1f} x {a.size[1]:.1f} m, draft {a.draft:.3f} m, {len(study.lines)} lines")
    solved = results[results.error == ""]
    if len(solved):
        worst = solved.loc[solved.groupby("water_level_m").safety_factor.idxmin()]
        columns = ["water_level_m", "wind_from_deg", "worst_line", "max_tension_N", "safety_factor",
                   "offset_m", "max_anchor_uplift_N", "passes"]
        print("\nLowest safety factor at each water level:")
        print(worst[columns].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"\nLargest offset: {solved.offset_m.max():.2f} m")
    for row in results[results.error != ""].itertuples():
        print(f"NOT SOLVED: level {row.water_level_m} m, wind {row.wind_from_deg} deg: {row.error}")
    failed = int((~results.passes.astype(bool)).sum())
    print(f"\n{len(results) - failed} of {len(results)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
