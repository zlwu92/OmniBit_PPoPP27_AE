#!/usr/bin/env python3
"""Generate the shard-level submitted/original/AE OmniBit comparison."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from scripts.overall_runner import load_result_csv


APPS = ("Brill", "CAV", "Dotstar", "Protomata", "Snort", "Yara",
        "Bro", "ExactMatch", "Ranges1", "TCP")
ALIASES = {"DS": "Dotstar", "Pro": "Protomata", "EM": "ExactMatch",
           "Ran1": "Ranges1", "Bro217": "Bro"}
PCTS = tuple(range(10, 101, 10))


def csv_stages(path: Path) -> dict[str, dict[int, float]]:
    result = {app: {} for app in APPS}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("row_type") != "stage" or row.get("status") != "OK":
                continue
            app = ALIASES.get(row["app_name"], row["app_name"])
            if app in result:
                result[app][int(row["stage_pct"])] = float(row["throughput"])
    return result


def ae_stages(run_dirs: list[Path]) -> tuple[dict[str, dict[int, float]], dict[int, float]]:
    ordinary = {app: {} for app in APPS}
    x10: dict[int, float] = {}
    for run_dir in run_dirs:
        for path in run_dir.glob("work/overall/omnibit/*/result-10.csv"):
            payload = load_result_csv(path)
            app = ALIASES.get(payload["app"], payload["app"])
            values = {int(row["stage_pct"]): float(row["throughput_gbps"])
                      for row in payload["stages"] if row["status"] == "ok"}
            if path.parent.name == "Brill-x10":
                x10 = values
            elif app in ordinary:
                ordinary[app] = values
    return ordinary, x10


def mean(values: dict[int, float]) -> float:
    return sum(values.values()) / len(values) if values else math.nan


def cell(values: dict[int, float], pct: int) -> str:
    return f"{values[pct]:.6f}" if pct in values else "—"


def delta(new: float, old: float) -> str:
    return f"{(new / old - 1) * 100:+.1f}%" if old > 0 and new > 0 else "—"


def mean_cell(values: dict[int, float]) -> str:
    return f"{mean(values):.6f} ({len(values)}/10)" if values else "—"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submitted", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--ae-run", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    submitted = csv_stages(args.submitted)
    original = csv_stages(args.original)
    ae, ae_x10 = ae_stages(args.ae_run)
    lines = [
        "# OmniBit single-batch：hyliu3090 AE / 提交版 / 原版逐 shard 对比", "",
        "三列主数据分别来自论文提交 CSV、hyliu3090 原版 `run_configs.py` 重跑、",
        "以及当前 AE。吞吐量单位为 GB/s。除 Brill 外，三者输入均为 x10；",
        "Brill 提交版为 x4，原版与 AE 主比较为 x5，AE 另列 x10，不能跨规模直接归因。", "",
        "## 按 app 汇总", "",
        "| App | 提交版均值 (成功数) | 原版均值 (成功数) | AE 均值 (成功数) | AE vs 原版 | AE vs 提交 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for app in APPS:
        lines.append(f"| {app} | {mean_cell(submitted[app])} | {mean_cell(original[app])} | "
                     f"{mean_cell(ae[app])} | {delta(mean(ae[app]), mean(original[app]))} | "
                     f"{delta(mean(ae[app]), mean(submitted[app]))} |")
    lines += ["", f"AE Brill x10：**{mean_cell(ae_x10)}**。", ""]

    for app in APPS:
        lines += [f"## {app}", ""]
        if app == "Brill":
            lines += [
                "| Shard | 提交版 x4 | 原版 x5 | AE x5 | AE x10 | AE x5 vs 原版 | AE x5 vs 提交 |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for pct in PCTS:
                lines.append(f"| {pct}% | {cell(submitted[app], pct)} | {cell(original[app], pct)} | "
                             f"{cell(ae[app], pct)} | {cell(ae_x10, pct)} | "
                             f"{delta(ae[app].get(pct, math.nan), original[app].get(pct, math.nan))} | "
                             f"{delta(ae[app].get(pct, math.nan), submitted[app].get(pct, math.nan))} |")
        else:
            lines += [
                "| Shard | 提交版 | 原版重跑 | AE | AE vs 原版 | AE vs 提交 |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
            for pct in PCTS:
                lines.append(f"| {pct}% | {cell(submitted[app], pct)} | {cell(original[app], pct)} | "
                             f"{cell(ae[app], pct)} | "
                             f"{delta(ae[app].get(pct, math.nan), original[app].get(pct, math.nan))} | "
                             f"{delta(ae[app].get(pct, math.nan), submitted[app].get(pct, math.nan))} |")
        lines.append("")

    lines += [
        "## 调用与数据来源", "",
        "AE 与当前原版最终都调用 `run_omnibit.py --run_100pct`：Brill 使用",
        "`--use_mem_reuse --cc_adaptive_mode use_model`，其他应用使用",
        "`--cc_adaptive_mode None`，并共同启用 rewrite、rebalance、adaptive CC。",
        "命令路径因 AE sandbox 不同而不逐字符相同，但核心参数和聚合语义一致。", "",
        f"- 提交版：`{args.submitted}`", f"- hyliu3090 原版：`{args.original}`",
        *[f"- AE run：`{path}`" for path in args.ae_run], "",
        "结论：调用口径已经对齐，但数值并非全部复现。尤其 Protomata 即使失败 shard",
        "模式一致，AE 与原版仍有明显吞吐差异，应作为后续定点诊断对象。", "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
