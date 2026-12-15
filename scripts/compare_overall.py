#!/usr/bin/env python3
"""Compare fresh cumulative AE results with the submitted Figure 13 inputs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plots.framework import (
    APP_ORDER, SYSTEMS, _paper_value, collect_overall, require_overall_coverage,
)

ALIASES = {"Bro217": "Bro", "DS": "Dotstar", "Pro": "Protomata",
           "EM": "ExactMatch", "Ran1": "Ranges1"}


def _app(value: str) -> str:
    value = value.strip()
    return ALIASES.get(value, value)


def _preference(values: list[str]) -> dict[str, Path]:
    output = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--prefer-source must be SYSTEM=CSV")
        system, path = value.split("=", 1)
        output[system.strip()] = Path(path.strip())
    return output


def _native(path: Path, percentages: tuple[int, ...]) -> dict[int, dict[str, float]]:
    values: dict[tuple[int, str], list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                pct = int(row["sampled"].strip().lower().removesuffix("pct"))
                if pct in percentages:
                    values[(pct, _app(row["app_name"]))].append(
                        float(row["throughput"]) / 1000.0
                    )
            except (KeyError, TypeError, ValueError):
                continue
    result: dict[int, dict[str, float]] = defaultdict(dict)
    for (pct, app), items in values.items():
        result[pct][app] = statistics.mean(items)
    return dict(result)


def _omnibit(path: Path, percentages: tuple[int, ...]) -> dict[int, dict[str, float]]:
    direct: dict[tuple[int, str], list[float]] = defaultdict(list)
    fallback: dict[tuple[int, str], list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                value = float(row["throughput"])
            except (KeyError, TypeError, ValueError):
                continue
            kind = row.get("row_type", "").strip()
            if kind == "overall":
                try:
                    pct = int(float(row["stage_pct"]))
                except (TypeError, ValueError):
                    continue
                if pct in percentages:
                    direct[(pct, _app(row["app_name"]))].append(value)
            elif kind == "overall_final":
                try:
                    pct = int(float(row["target_pct"]))
                except (TypeError, ValueError):
                    continue
                if pct in percentages:
                    fallback[(pct, _app(row["app_name"]))].append(value)
    result: dict[int, dict[str, float]] = defaultdict(dict)
    for pct in percentages:
        for app in APP_ORDER:
            items = direct.get((pct, app), []) + fallback.get((pct, app), [])
            if items:
                result[pct][app] = max(items)
    return dict(result)


def _references(root: Path, percentages: tuple[int, ...]) -> dict[int, dict[str, dict[str, float]]]:
    per_system = {
        "omnibit": _omnibit(root / "omnibit.csv", percentages),
        "bitgen": _native(root / "bitgen.csv", percentages),
        "ngap": _native(root / "ngap.csv", percentages),
        "hyperscan": _native(root / "hyperscan.csv", percentages),
        "icgrep": _native(root / "icgrep.csv", percentages),
    }
    return {
        pct: {app: {system: per_system[system][pct][app] for system in SYSTEMS}
              for app in APP_ORDER}
        for pct in percentages
    }


def _delta(new: float, old: float) -> float:
    return (new / old - 1.0) * 100.0 if old else float("nan")


def _gmean(values: list[float]) -> float:
    valid = [value for value in values if value > 0 and math.isfinite(value)]
    return math.exp(sum(math.log(value) for value in valid) / len(valid))


def _detail_lines(rows: list[dict[str, object]]) -> list[str]:
    """Render all 150 comparison points, grouped by baseline work."""
    output = ["#### 逐 work、逐 pct、逐应用完整明细", "",
              "绝对吞吐单位为 GB/s；归一化值均以同一应用、同一 pct 的 icgrep 为 1。"]
    for system in SYSTEMS:
        output += ["", f"##### {system}", "",
                   "| Pct | App | 投稿 GB/s | AE GB/s | 绝对差异 | 投稿归一化 | AE 归一化 | 归一化差异 |",
                   "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["system"] != system:
                continue
            output.append(
                f"| {row['target_pct']}% | {row['app']} | "
                f"{float(row['paper_gbps']):.6f} | {float(row['ae_gbps']):.6f} | "
                f"{float(row['absolute_delta_pct']):+.2f}% | "
                f"{float(row['paper_normalized']):.6f} | "
                f"{float(row['ae_normalized']):.6f} | "
                f"{float(row['normalized_delta_pct']):+.2f}% |"
            )
    return output


def _update_validation_report(path: Path, generated: list[str], mode: str) -> None:
    tag = mode.upper()
    begin = f"<!-- BEGIN MULTI-BATCH {tag} GENERATED COMPARISON -->"
    end = f"<!-- END MULTI-BATCH {tag} GENERATED COMPARISON -->"
    block = begin + "\n\n" + "\n".join(generated) + "\n\n" + end
    text = path.read_text(encoding="utf-8")
    if begin in text and end in text:
        text = (text.split(begin, 1)[0].rstrip() + "\n\n" + block + "\n\n" +
                text.split(end, 1)[1].lstrip())
    else:
        anchor = "#### 结论与差异解释"
        if anchor not in text:
            raise RuntimeError(f"multi-batch insertion anchor missing in {path}")
        before, after = text.split(anchor, 1)
        text = before.rstrip() + "\n\n" + block + "\n\n" + anchor + after
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae", nargs="+", type=Path, required=True)
    parser.add_argument("--prefer-source", action="append", default=[])
    parser.add_argument("--reference-dir", type=Path,
                        default=ROOT / "reference/data/overall")
    parser.add_argument("--percentages", default="30,60,100")
    parser.add_argument("--policy", choices=("submitted_figure", "paper_text_current_plotter"),
                        default="submitted_figure")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path,
                        help="update the full-detail block in the consolidated report")
    parser.add_argument("--mode", choices=("runtime", "compile"), required=True)
    args = parser.parse_args()

    percentages = tuple(int(value) for value in args.percentages.split(",") if value.strip())
    fresh = collect_overall(args.ae, _preference(args.prefer_source))
    require_overall_coverage(fresh, percentages)
    paper = _references(args.reference_dir, percentages)

    rows = []
    for pct in percentages:
        for app in APP_ORDER:
            paper_base = paper[pct][app]["icgrep"]
            fresh_base = fresh[pct][app]["icgrep"]
            for system in SYSTEMS:
                old = paper[pct][app][system]
                new = fresh[pct][app][system]
                old_norm = _paper_value(system, app, pct, old, args.policy) / paper_base
                new_norm = _paper_value(system, app, pct, new, args.policy) / fresh_base
                rows.append({
                    "target_pct": pct, "app": app, "system": system,
                    "paper_gbps": f"{old:.9g}", "ae_gbps": f"{new:.9g}",
                    "absolute_delta_pct": f"{_delta(new, old):.3f}",
                    "paper_normalized": f"{old_norm:.9g}",
                    "ae_normalized": f"{new_norm:.9g}",
                    "normalized_delta_pct": f"{_delta(new_norm, old_norm):.3f}",
                    "plot_policy": args.policy,
                })

    fields = list(rows[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)

    lines = [
        f"# Cumulative Overall 与提交数据对齐报告（icgrep {args.mode}）", "",
        f"比较 30/60/100% 的 150 个点；绘图口径为 `{args.policy}`。", "",
        "## 分 target、系统差异", "",
        "| Target | 系统 | 绝对吞吐平均差异 | 最大差异 | Gmean 论文 | Gmean AE | Gmean 差异 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for pct in percentages:
        for system in SYSTEMS:
            selected = [row for row in rows
                        if row["target_pct"] == pct and row["system"] == system]
            absolute = [abs(float(row["absolute_delta_pct"])) for row in selected]
            old_g = _gmean([float(row["paper_normalized"]) for row in selected])
            new_g = _gmean([float(row["ae_normalized"]) for row in selected])
            lines.append(
                f"| {pct}% | {system} | {statistics.mean(absolute):.2f}% | "
                f"{max(absolute):.2f}% | {old_g:.3f} | {new_g:.3f} | "
                f"{_delta(new_g, old_g):+.2f}% |"
            )
    largest = sorted(rows, key=lambda row: abs(float(row["absolute_delta_pct"])), reverse=True)
    lines += ["", "## 最大绝对吞吐差异", "",
              "| Target | 应用 | 系统 | 论文 GB/s | AE GB/s | 差异 |",
              "|---:|---|---|---:|---:|---:|"]
    for row in largest[:20]:
        lines.append(
            f"| {row['target_pct']}% | {row['app']} | {row['system']} | "
            f"{float(row['paper_gbps']):.6g} | {float(row['ae_gbps']):.6g} | "
            f"{float(row['absolute_delta_pct']):+.2f}% |"
        )
    lines += [
        "", "## 已知历史口径", "",
        "提交 Figure 13 的 30/60/100% 面板不缩放 OmniBit/Brill；论文正文及后期",
        "plotter 将其乘 0.5。BitGen/Protomata 的 50/100/100 因子仅用于绘图派生值，",
        "raw AE CSV 保留 1 MB 实测吞吐。逐点数据见 `paper-data-comparison.csv`。", "",
    ]
    details = _detail_lines(rows)
    lines += details
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    if args.validation_report:
        embedded = [line.replace("## ", "#### ", 1)
                    if line.startswith("## ") else line for line in lines[2:]]
        title = ("#### icgrep runtime 主结果"
                 if args.mode == "runtime"
                 else "#### icgrep compile 诊断结果（不是最终执行吞吐）")
        embedded.insert(0, title)
        embedded.insert(1, "")
        _update_validation_report(args.validation_report, embedded, args.mode)
    print(args.output); print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
