#!/usr/bin/env python3
"""Compare BitGen single-batch results from submission, original, and AE."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re
import statistics

from scripts.overall_runner import load_result_csv


ALIASES = {"DS": "Dotstar", "Pro": "Protomata", "Bro217": "Bro",
           "EM": "ExactMatch", "Ran1": "Ranges1"}
ORDER = ("Brill", "CAV", "Dotstar", "Protomata", "Snort", "Yara",
         "Bro", "ExactMatch", "Ranges1", "TCP")


def _name(value: str) -> str:
    return ALIASES.get(value, value)


def _native(path: Path) -> tuple[dict[str, float], dict[str, int], dict[str, dict[int, float]]]:
    values: dict[str, dict[int, float]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get("throughput", "")
            if value == "":
                continue
            match = re.search(r"(\d+)pct", row.get("sampled", ""))
            if not match:
                continue
            values[_name(row["app_name"])][int(match.group(1))] = float(value) / 1000.0
    return ({app: statistics.mean(rows.values()) for app, rows in values.items()},
            {app: len(rows) for app, rows in values.items()}, dict(values))


def _ae(path: Path) -> dict[str, float]:
    output = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row.get("system") == "bitgen" and row.get("target_pct") == "10"
                    and row.get("status") == "ok"):
                output[_name(row["app"])] = float(row["throughput_gbps"])
    return output


def _ae_stages(run_dir: Path) -> dict[str, dict[int, float]]:
    output = {}
    root = run_dir / "work/overall/bitgen"
    for app in ORDER:
        path = root / app / "result-10.csv"
        payload = load_result_csv(path)
        output[app] = {
            int(row["stage_pct"]): (float(row["throughput_gbps"])
                                    if row.get("status") == "ok" else 0.0)
            for row in payload["stages"]
        }
    return output


def _delta(value: float, reference: float) -> float:
    return (value / reference - 1.0) * 100.0 if reference else float("nan")


def _stage_value(app: str, value: float) -> str:
    if app == "Protomata" and value == 0.0:
        return "0.000000 (timeout)"
    return f"{value:.6f}"


def _stage_delta(value: float, reference: float) -> str:
    return f"{_delta(value, reference):+.1f}%" if reference else "—"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submitted", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--ae", type=Path, required=True)
    parser.add_argument("--ae-run-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path,
                        help="replace the detailed BitGen block in the unified report")
    args = parser.parse_args()
    submitted, submitted_counts, submitted_stages = _native(args.submitted)
    original, original_counts, original_stages = _native(args.original)
    ae = _ae(args.ae)
    ae_stages = _ae_stages(args.ae_run_dir)
    missing = {label: [app for app in ORDER if app not in values] for label, values in
               (("提交版", submitted), ("原版重跑", original), ("AE", ae))}
    missing = {key: value for key, value in missing.items() if value}
    if missing:
        raise RuntimeError(f"missing applications: {missing}")

    fields = ["app", "submitted_gbps", "original_gbps", "ae_gbps",
              "original_vs_submitted_pct", "ae_vs_original_pct", "ae_vs_submitted_pct",
              "submitted_rows", "original_rows"]
    rows = []
    for app in ORDER:
        rows.append({
            "app": app,
            "submitted_gbps": f"{submitted[app]:.9g}",
            "original_gbps": f"{original[app]:.9g}",
            "ae_gbps": f"{ae[app]:.9g}",
            "original_vs_submitted_pct": f"{_delta(original[app], submitted[app]):.3f}",
            "ae_vs_original_pct": f"{_delta(ae[app], original[app]):.3f}",
            "ae_vs_submitted_pct": f"{_delta(ae[app], submitted[app]):.3f}",
            "submitted_rows": submitted_counts[app],
            "original_rows": original_counts[app],
        })
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)

    lines = [
        "# BitGen single-batch 三方对齐", "",
        "口径：每个应用十个独立 10% shard，100 MB 输入，吞吐按十行算术平均；",
        "Protomata 超时 shard 在原生产逻辑中以 0 计入分母。", "",
        "| 应用 | 提交版 | 原版重跑 | AE | 原版/提交版 | AE/原版 | AE/提交版 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['app']} | {float(row['submitted_gbps']):.6f} | "
            f"{float(row['original_gbps']):.6f} | {float(row['ae_gbps']):.6f} | "
            f"{float(row['original_vs_submitted_pct']):+.1f}% | "
            f"{float(row['ae_vs_original_pct']):+.1f}% | "
            f"{float(row['ae_vs_submitted_pct']):+.1f}% |"
        )
    for app in ORDER:
        lines += ["", f"## {app}", "",
                  "| Shard | 提交版 | 原版重跑 | AE | AE/原版 | AE/提交版 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for pct in range(10, 101, 10):
            old = submitted_stages[app][pct]
            current = original_stages[app][pct]
            artifact = ae_stages[app][pct]
            lines.append(
                f"| {pct}% | {_stage_value(app, old)} | "
                f"{_stage_value(app, current)} | {_stage_value(app, artifact)} | "
                f"{_stage_delta(artifact, current)} | {_stage_delta(artifact, old)} |"
            )
    lines += ["", "原始逐项数值及行数见同名 CSV。", ""]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    if args.validation_report:
        begin = "<!-- BEGIN BITGEN SINGLE-BATCH DETAIL -->"
        end = "<!-- END BITGEN SINGLE-BATCH DETAIL -->"
        target = args.validation_report.read_text(encoding="utf-8")
        block = begin + "\n\n" + "\n".join(lines) + "\n" + end
        if begin in target and end in target:
            target = target.split(begin, 1)[0].rstrip() + "\n\n" + block + "\n" + target.split(end, 1)[1].lstrip()
        else:
            target = target.rstrip() + "\n\n" + block + "\n"
        args.validation_report.write_text(target, encoding="utf-8")
    print(args.csv); print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
