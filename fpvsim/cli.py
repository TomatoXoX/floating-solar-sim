"""Command line: ``fpvsim study.yaml -o results.csv``."""
from __future__ import annotations

import argparse
from pathlib import Path

from fpvsim.study import load_study, run_study


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Static mooring study of a floating solar array")
    parser.add_argument("study", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="write every case to this CSV file")
    args = parser.parse_args(argv)

    study = load_study(args.study)
    results = run_study(study)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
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
