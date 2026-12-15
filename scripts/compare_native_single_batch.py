#!/usr/bin/env python3
"""Compare one native single-batch baseline across submission, original, and AE."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import re
import statistics

from scripts.overall_runner import load_result_csv


ALIASES = {"Bro217": "Bro", "DS": "Dotstar", "Pro": "Protomata",
           "EM": "ExactMatch", "Ran1": "Ranges1"}
ORDER = ("Brill", "CAV", "Dotstar", "Protomata", "Snort", "Yara",
         "Bro", "ExactMatch", "Ranges1", "TCP")


def _name(value: str) -> str:
    return ALIASES.get(value.strip(), value.strip())


def _native(path: Path):
    by_pct: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_app: dict[str, list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            match = re.fullmatch(r"(\d+)pct", row.get("sampled", "").strip())
            if not match or not row.get("throughput"):
                continue
            app = _name(row["app_name"])
            value = float(row["throughput"]) / 1000.0
            by_pct[app][int(match.group(1))].append(value)
            by_app[app].append(value)
    stages = {app: {pct: statistics.mean(values) for pct, values in pcts.items()}
              for app, pcts in by_pct.items()}
    means = {app: statistics.mean(values) for app, values in by_app.items()}
    counts = {app: len(values) for app, values in by_app.items()}
    return stages, means, counts


def _ae(summary: Path, run_dir: Path, system: str):
    means = {}
    with summary.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row.get("system") == system and row.get("target_pct") == "10"
                    and row.get("status") == "ok"):
                means[_name(row["app"])] = float(row["throughput_gbps"])
    stages = {}
    for app in ORDER:
        payload = load_result_csv(
            run_dir / "work/overall" / system / app / "result-10.csv"
        )
        stages[app] = {
            int(row["stage_pct"]): (float(row["throughput_gbps"])
                                    if row.get("status") == "ok" else float("nan"))
            for row in payload["stages"]
        }
    return stages, means


def _delta(value: float, reference: float) -> str:
    if not (math.isfinite(value) and math.isfinite(reference)) or reference == 0:
        return "—"
    return f"{(value / reference - 1.0) * 100:+.1f}%"


def _value(value: float) -> str:
    return f"{value:.6f}" if math.isfinite(value) else "—"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=("hyperscan", "ngap"), required=True)
    parser.add_argument("--submitted", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--ae", type=Path, required=True)
    parser.add_argument("--ae-run-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    args = parser.parse_args()

    submitted_stages, submitted, submitted_counts = _native(args.submitted)
    original_stages, original, original_counts = _native(args.original)
    ae_stages, ae = _ae(args.ae, args.ae_run_dir, args.system)
    sources = (("submitted", submitted), ("original", original), ("ae", ae))
    missing = {label: [app for app in ORDER if app not in values]
               for label, values in sources}
    missing = {label: apps for label, apps in missing.items() if apps}
    if missing:
        raise RuntimeError(f"missing applications: {missing}")

    fields = ("app", "submitted_gbps", "original_gbps", "ae_gbps",
              "original_vs_submitted_pct", "ae_vs_original_pct",
              "ae_vs_submitted_pct", "submitted_rows", "original_rows")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for app in ORDER:
            writer.writerow({
                "app": app,
                "submitted_gbps": f"{submitted[app]:.9g}",
                "original_gbps": f"{original[app]:.9g}",
                "ae_gbps": f"{ae[app]:.9g}",
                "original_vs_submitted_pct": _delta(original[app], submitted[app]).rstrip("%"),
                "ae_vs_original_pct": _delta(ae[app], original[app]).rstrip("%"),
                "ae_vs_submitted_pct": _delta(ae[app], submitted[app]).rstrip("%"),
                "submitted_rows": submitted_counts[app],
                "original_rows": original_counts[app],
            })

    title = "Hyperscan" if args.system == "hyperscan" else "ngAP"
    lines = [f"## {title}：single-batch 三方对齐", "",
             "单位为 GB/s。主表为每个 app 的独立 shard 算术平均；后续表保留每个 pct。", "",
             "| App | 投稿版 | 原版最新 | AE 最新 | 原版/投稿 | AE/原版 | AE/投稿 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for app in ORDER:
        lines.append(
            f"| {app} | {submitted[app]:.6f} | {original[app]:.6f} | {ae[app]:.6f} | "
            f"{_delta(original[app], submitted[app])} | "
            f"{_delta(ae[app], original[app])} | {_delta(ae[app], submitted[app])} |"
        )
    summary_lines = [
        "单位为 GB/s；三列均按每个 app 的独立 shard 作算术平均。", "",
        "| App | 投稿版 | 原版最新版 | AE 最新版 | 原版/投稿 | AE/原版 | AE/投稿 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for app in ORDER:
        summary_lines.append(
            f"| {app} | {submitted[app]:.6f} | {original[app]:.6f} | {ae[app]:.6f} | "
            f"{_delta(original[app], submitted[app])} | "
            f"{_delta(ae[app], original[app])} | {_delta(ae[app], submitted[app])} |"
        )
    for app in ORDER:
        lines += ["", f"### {app}", "",
                  "| Shard | 投稿版 | 原版最新 | AE 最新 | AE/原版 | AE/投稿 |",
                  "|---:|---:|---:|---:|---:|---:|"]
        for pct in range(10, 101, 10):
            old = submitted_stages.get(app, {}).get(pct, float("nan"))
            current = original_stages.get(app, {}).get(pct, float("nan"))
            artifact = ae_stages.get(app, {}).get(pct, float("nan"))
            lines.append(
                f"| {pct}% | {_value(old)} | {_value(current)} | {_value(artifact)} | "
                f"{_delta(artifact, current)} | {_delta(artifact, old)} |"
            )
    lines += ["", f"原始均值及行数见 `{args.csv.name}`。", ""]

    begin = f"<!-- BEGIN {args.system.upper()} SINGLE-BATCH DETAIL -->"
    end = f"<!-- END {args.system.upper()} SINGLE-BATCH DETAIL -->"
    report = args.validation_report.read_text(encoding="utf-8")
    block = begin + "\n\n" + "\n".join(lines) + "\n" + end
    if begin not in report or end not in report:
        raise RuntimeError(f"detail markers missing for {args.system}")
    report = (report.split(begin, 1)[0].rstrip() + "\n\n" + block + "\n" +
              report.split(end, 1)[1].lstrip())
    summary_begin = f"<!-- BEGIN {args.system.upper()} SUMMARY -->"
    summary_end = f"<!-- END {args.system.upper()} SUMMARY -->"
    summary_block = summary_begin + "\n\n" + "\n".join(summary_lines) + "\n\n" + summary_end
    if summary_begin not in report or summary_end not in report:
        raise RuntimeError(f"summary markers missing for {args.system}")
    report = (report.split(summary_begin, 1)[0].rstrip() + "\n\n" + summary_block +
              "\n\n" + report.split(summary_end, 1)[1].lstrip())
    args.validation_report.write_text(report, encoding="utf-8")
    print(args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
