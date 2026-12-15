#!/usr/bin/env python3
"""Merge partial runs from one host into one stable, ordered result CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plots.framework import APP_ORDER, SYSTEMS

RESULT_FIELDS = [
    "job_id", "experiment", "system", "configuration", "app", "target_pct",
    "input_bytes", "throughput_gbps", "memory_gb", "match_count",
    "successful_stages", "failed_stages", "status", "raw_log", "command",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--systems", required=True,
                        help="comma-separated systems required in the output")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    required = [value.strip() for value in args.systems.split(",") if value.strip()]
    unknown = set(required) - set(SYSTEMS)
    if unknown:
        raise ValueError(f"unknown systems: {sorted(unknown)}")

    rows: dict[tuple[str, str, int], dict[str, str]] = {}
    for path in args.inputs:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row.get("status") != "ok" or row.get("system") not in required:
                    continue
                if not row.get("successful_stages") and row.get("target_pct") == "10":
                    row["successful_stages"] = "10;20;30;40;50;60;70;80;90;100"
                row.setdefault("failed_stages", "")
                key = (row["system"], row["app"], int(row["target_pct"]))
                rows[key] = row

    missing = [(system, app) for system in required for app in APP_ORDER
               if (system, app, 10) not in rows]
    if missing:
        raise RuntimeError(f"missing single-batch rows: {missing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for system in SYSTEMS:
            if system not in required:
                continue
            for app in APP_ORDER:
                writer.writerow(rows[(system, app, 10)])
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
