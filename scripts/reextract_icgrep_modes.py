#!/usr/bin/env python3
"""Recover explicit icgrep runtime/compile panels from retained native logs.

This is only needed for historical runs made before the AE matrix encoded the
icgrep timing mode as an explicit job configuration.  Fresh reviewer runs use
the same mode-aware native runner for both single- and multi-batch experiments.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

from plots.framework import APP_ORDER


PCTS = (30, 60, 100)
SYSTEM_COLUMNS = ("omnibit", "bitgen", "ngap", "hyperscan", "icgrep")


def _last(pattern: str, text: str) -> float | None:
    values = re.findall(pattern, text)
    return float(values[-1]) if values else None


def _duration_ms(log: Path, mode: str) -> float | None:
    text = log.read_text(encoding="utf-8", errors="replace")
    if mode == "compile":
        return _last(r"compileTime:\s*([\d.]+)\s*ms", text)
    return _last(r"(?<!compile)(?<!pre)(?<!post)Time:\s*([\d.]+)\s*ms", text)


def _gbps(input_bytes: int, duration_ms: float) -> float:
    # Match BitGen/scripts/run_icgrep.py exactly: MiB / ms * 1024 -> MB/s,
    # followed by the AE's native MB/s -> GB/s conversion.
    input_mib = input_bytes / 1024.0 / 1024.0
    return input_mib / duration_ms * 1024.0 / 1000.0


def recover(run_dir: Path, source_dir: Path, output_root: Path,
            input_bytes: int) -> None:
    source: dict[int, list[dict[str, str]]] = {}
    for pct in PCTS:
        path = source_dir / f"multi_regex_overall_perf_{pct}pct_log2.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(APP_ORDER):
            raise RuntimeError(f"expected ten apps in {path}, found {len(rows)}")
        source[pct] = rows

    recovered: dict[str, dict[tuple[str, int], float]] = {
        "runtime": {}, "compile": {},
    }
    for mode in recovered:
        for app in APP_ORDER:
            for pct in PCTS:
                log = (run_dir / "work/overall/icgrep" / app /
                       f"cumulative-{pct}" / "native.log")
                duration = _duration_ms(log, mode)
                if duration is None:
                    if app == "Yara" and pct == 100:
                        # The retained producer and a fresh original-tree check
                        # both fail on this ruleset.  The submitted plot carries
                        # the successful 60% point forward; keep that policy
                        # explicit instead of treating it as a new measurement.
                        recovered[mode][(app, pct)] = recovered[mode][(app, 60)]
                        continue
                    raise RuntimeError(f"{mode} timing missing in {log}")
                recovered[mode][(app, pct)] = _gbps(input_bytes, duration)

    for mode, values in recovered.items():
        output_dir = output_root / mode
        output_dir.mkdir(parents=True, exist_ok=True)
        for pct in PCTS:
            output = output_dir / f"multi_regex_overall_perf_{pct}pct_log2.csv"
            with output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=("app", "pct", *SYSTEM_COLUMNS),
                    lineterminator="\n",
                )
                writer.writeheader()
                for row in source[pct]:
                    copied = dict(row)
                    copied["icgrep"] = f"{values[(row['app'], pct)]:.12g}"
                    writer.writerow(copied)
            print(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input-bytes", type=int, default=100_000_000)
    args = parser.parse_args()
    recover(args.run_dir, args.source_dir, args.output_root, args.input_bytes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
