"""Command line: ``fpvsim static study.yaml`` and ``fpvsim dynamic study.yaml``."""
from __future__ import annotations

import argparse
from pathlib import Path

from fpvsim.dynamic_study import history, load_dynamic_study, run_dynamic_study, summarise
from fpvsim.study import load_study, run_study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Moored floating solar array simulation")
    commands = parser.add_subparsers(dest="command", required=True)
    static = commands.add_parser("static", help="mooring check over wind directions and water levels")
    dynamic = commands.add_parser("dynamic", help="time-domain simulation with waves and gusts")
    for command in (static, dynamic):
        command.add_argument("study", type=Path)
        command.add_argument("-o", "--output", type=Path, help="write results to this CSV file")
    dynamic.add_argument("--check-step", action="store_true",
                         help="repeat with half the time step and report how much the peaks change")
    args = parser.parse_args(argv)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    return _static(args) if args.command == "static" else _dynamic(args)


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
