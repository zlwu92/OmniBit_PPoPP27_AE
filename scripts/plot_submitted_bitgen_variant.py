#!/usr/bin/env python3
"""Redraw Overall panels with current AE data and submitted BitGen values."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plots.framework import collect_overall, plot_overall, require_overall_coverage, write_overall_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("runtime", "compile"), default="runtime")
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "reference/data/figure13.csv")
    parser.add_argument("--bitgen-scale", type=float, default=1.0,
                        help="explicit debug-only multiplier for submitted BitGen values")
    parser.add_argument("--output-name", default="submitted_bitgen",
                        help="separate results/figures subdirectory name")
    args = parser.parse_args()

    sources = [
        ROOT / f"results/single_batch/{args.mode}/multi_regex_overall_perf_10pct_log2.csv",
        *(ROOT / f"results/overall/{args.mode}/multi_regex_overall_perf_{pct}pct_log2.csv"
          for pct in (30, 60, 100)),
    ]
    data = collect_overall(sources)
    with args.reference.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["system"] == "bitgen":
                data[int(row["target_pct"])][row["app"]]["bitgen"] = (
                    float(row["throughput_gbps"]) * args.bitgen_scale
                )

    require_overall_coverage(data, (10, 30, 60, 100))
    result_dir = ROOT / "results" / args.output_name / args.mode
    figure_dir = ROOT / "figures" / args.output_name / args.mode
    write_overall_data(data, result_dir, policy="ae_current")
    plot_overall(data, figure_dir, policy="ae_current")
    print(result_dir)
    print(figure_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
