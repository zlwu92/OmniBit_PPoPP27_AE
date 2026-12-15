#!/usr/bin/env python3
"""Collect one unified Overall CSV and regenerate all available panels."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plots.framework import (collect_overall, native_single_batch_means, plot_overall,
                             require_overall_coverage, write_overall_data)


def _preference(values: list[str]) -> dict[str, Path]:
    output = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--prefer-source must be SYSTEM=CSV")
        system, path = value.split("=", 1)
        output[system.strip()] = Path(path.strip())
    return output


def _configuration_preference(values: list[str]) -> dict[tuple[str, str], str]:
    output = {}
    for value in values:
        target, configuration = value.split("=", 1)
        system, app = target.split(":", 1)
        output[(system.strip(), app.strip())] = configuration.strip()
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+",
                        help="explicit per-host result CSV file(s)")
    parser.add_argument("--output-dir", type=Path, default=Path("figures/overall"))
    parser.add_argument("--data-dir", type=Path,
                        help="write same-stem CSV snapshots for generated PDFs")
    parser.add_argument("--policy", choices=("ae_current", "submitted_figure",
                                              "paper_text_current_plotter"),
                        default="ae_current")
    parser.add_argument("--prefer-source", action="append", default=[],
                        help="resolve duplicate systems as SYSTEM=CSV")
    parser.add_argument("--prefer-configuration", action="append", default=[],
                        help="resolve in-file variants as SYSTEM:APP=CONFIGURATION")
    parser.add_argument("--require-percentages", default="",
                        help="comma-separated panels that must have all 50 points")
    parser.add_argument("--single-batch-native", action="append", default=[],
                        help="replace a 10%% system with SYSTEM=native CSV; all shards are averaged")
    args = parser.parse_args()
    sources = args.results[0] if len(args.results) == 1 else args.results
    data = collect_overall(sources, _preference(args.prefer_source),
                           _configuration_preference(args.prefer_configuration))
    for value in args.single_batch_native:
        if "=" not in value:
            raise ValueError("--single-batch-native must be SYSTEM=CSV")
        system, raw_path = value.split("=", 1)
        system = system.strip()
        means = native_single_batch_means(Path(raw_path.strip()))
        for app, throughput in means.items():
            data.setdefault(10, {}).setdefault(app, {})[system] = throughput
    required = [int(value) for value in args.require_percentages.split(",") if value.strip()]
    if required:
        require_overall_coverage(data, required)
    if args.data_dir:
        for output in write_overall_data(data, args.data_dir, policy=args.policy):
            print(args.data_dir / output)
    outputs = plot_overall(data, args.output_dir, policy=args.policy)
    for output in outputs:
        print(args.output_dir / output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
