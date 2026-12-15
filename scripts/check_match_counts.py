#!/usr/bin/env python3
"""Compare OmniBit and icgrep match counts in an AE summary CSV.

This is deliberately a diagnostic check: a mismatch is recorded in the output
but does not make an otherwise completed performance experiment fail.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def _counts(rows: list[dict[str, str]], system: str) -> list[str]:
    values = []
    for row in rows:
        if row.get("system", "").lower() != system:
            continue
        if row.get("status", "").lower() not in {"ok", "success", "pass"}:
            continue
        value = (row.get("match_count") or "").strip()
        if value:
            values.append(value)
    return sorted(set(values))


def check(summary: Path, output: Path) -> int:
    with summary.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row.get("app", ""), row.get("target_pct", ""))].append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["app", "target_pct", "omnibit_counts", "icgrep_counts", "status"]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (app, pct), grouped in sorted(groups.items()):
            omni = _counts(grouped, "omnibit")
            grep = _counts(grouped, "icgrep")
            status = "missing" if not omni or not grep else ("match" if omni == grep else "mismatch")
            writer.writerow({
                "app": app, "target_pct": pct,
                "omnibit_counts": ";".join(omni),
                "icgrep_counts": ";".join(grep), "status": status,
            })
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return check(args.summary, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
