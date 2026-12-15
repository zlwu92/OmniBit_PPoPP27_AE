"""Merge resumable AE result fragments into one stable CSV per system."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from plots.framework import APP_ORDER


KEY_FIELDS = ("system", "configuration", "app", "target_pct", "input_bytes")


def merge(system: str, inputs: list[Path], output: Path) -> None:
    rows: dict[tuple[str, ...], dict[str, str]] = {}
    header: list[str] | None = None
    for path in inputs:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV header missing: {path}")
            if header is None:
                header = reader.fieldnames
            elif reader.fieldnames != header:
                raise ValueError(f"CSV header mismatch: {path}")
            for row in reader:
                if row["system"] != system:
                    continue
                # Older Brill runs predate explicit x5/x10 job labels. Preserve
                # their measured input size while normalizing the merged view.
                if (system == "omnibit" and row["app"] == "Brill"
                        and row["configuration"] == "default"):
                    row["configuration"] = (
                        "x5" if int(row["input_bytes"]) == 50_000_000 else "x10"
                    )
                key = tuple(row[field] for field in KEY_FIELDS)
                rows[key] = row
    if header is None:
        raise ValueError("no input CSV files")
    if not rows:
        raise ValueError(f"no rows for system {system}")
    app_rank = {app: index for index, app in enumerate(APP_ORDER)}
    ordered = sorted(
        rows.values(),
        key=lambda row: (
            app_rank.get(row["app"], len(app_rank)),
            row["configuration"],
            int(row["target_pct"]),
            int(row["input_bytes"]),
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(ordered)
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    merge(args.system, args.inputs, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
