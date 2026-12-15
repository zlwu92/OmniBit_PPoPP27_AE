#!/usr/bin/env python3
"""Compare fresh AE Figure 13a data with the accepted plot inputs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from plots.framework import APP_ORDER, SYSTEMS


APP_NAMES = {
    "Bro217": "Bro", "Dotstar": "Dotstar", "DS": "Dotstar",
    "Protomata": "Protomata", "Pro": "Protomata",
    "ExactMatch": "ExactMatch", "EM": "ExactMatch",
    "Ranges1": "Ranges1", "Ran1": "Ranges1",
}


def _name(value: str) -> str:
    return APP_NAMES.get(value.strip(), value.strip())


def _mean(values: dict[str, list[float]]) -> dict[str, float]:
    return {app: statistics.mean(items) for app, items in values.items() if items}


def _native(path: Path, sampled: str | None = None) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if sampled is not None and row.get("sampled", "").strip().lower() != sampled:
                continue
            try:
                values[_name(row["app_name"])].append(float(row["throughput"]) / 1000.0)
            except (KeyError, TypeError, ValueError):
                continue
    return _mean(values)


def _native_counts(path: Path) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("throughput"):
                counts[_name(row["app_name"])] += 1
    return dict(counts)


def _omnibit(path: Path) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("row_type") != "stage" or row.get("target_pct") != "100":
                continue
            if row.get("status", "").upper() not in {"OK", "SUCCESS"}:
                continue
            try:
                values[_name(row["app_name"])].append(float(row["throughput"]))
            except (KeyError, TypeError, ValueError):
                continue
    return _mean(values)


def _ae(paths: list[Path], omnibit_brill_configuration: str,
        icgrep_configuration: str) -> dict[str, dict[str, float]]:
    output: dict[str, dict[str, float]] = defaultdict(dict)
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                # Final plotting CSV: one app per row and one column per system.
                if "app" in row and all(system in row for system in SYSTEMS):
                    app = _name(row["app"])
                    for system in SYSTEMS:
                        try:
                            output[system][app] = float(row[system])
                        except (TypeError, ValueError):
                            pass
                    continue
                if (row.get("system") == "omnibit" and _name(row.get("app", "")) == "Brill"
                        and row.get("configuration") != omnibit_brill_configuration):
                    continue
                if (row.get("system") == "icgrep"
                        and row.get("configuration") != icgrep_configuration):
                    continue
                if row.get("status") == "ok" and row.get("target_pct") == "10":
                    output[row["system"]][_name(row["app"])] = float(row["throughput_gbps"])
    return dict(output)


def _plot_value(system: str, app: str, value: float) -> float:
    return value * 0.5 if system == "omnibit" and app == "Brill" else value


def _pct(new: float, old: float) -> float:
    return (new / old - 1.0) * 100.0 if old else float("nan")


def _gmean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae", nargs="+", type=Path, required=True)
    parser.add_argument("--paper-omnibit", type=Path, required=True)
    parser.add_argument("--paper-bitgen", type=Path, required=True)
    parser.add_argument("--paper-hyperscan", type=Path, required=True)
    parser.add_argument("--paper-icgrep", type=Path, required=True)
    parser.add_argument("--paper-ngap", type=Path, required=True,
                        help="accepted plot's accumulative ngAP CSV")
    parser.add_argument("--paper-ngap-single", type=Path,
                        help="original independent-shard ngAP CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--omnibit-brill-configuration", default="x10")
    parser.add_argument("--icgrep-configuration", choices=("runtime", "compile"),
                        default="runtime")
    args = parser.parse_args()

    fresh = _ae(args.ae, args.omnibit_brill_configuration,
                args.icgrep_configuration)
    paper = {
        "omnibit": _omnibit(args.paper_omnibit),
        "bitgen": _native(args.paper_bitgen),
        "ngap": _native(args.paper_ngap, "10pct"),
        "hyperscan": _native(args.paper_hyperscan),
        "icgrep": _native(args.paper_icgrep),
    }
    ngap_single = _native(args.paper_ngap_single) if args.paper_ngap_single else {}
    icgrep_counts = _native_counts(args.paper_icgrep)
    missing = [(system, app) for system in SYSTEMS for app in APP_ORDER
               if app not in fresh.get(system, {}) or app not in paper.get(system, {})]
    if missing:
        raise RuntimeError(f"missing comparison points: {missing}")

    fields = ["app", "system", "paper_gbps", "ae_gbps", "absolute_delta_pct",
              "paper_normalized", "ae_normalized", "normalized_delta_pct"]
    rows = []
    for app in APP_ORDER:
        paper_base = paper["icgrep"][app]
        fresh_base = fresh["icgrep"][app]
        for system in SYSTEMS:
            old = paper[system][app]
            new = fresh[system][app]
            old_norm = _plot_value(system, app, old) / paper_base
            new_norm = _plot_value(system, app, new) / fresh_base
            rows.append({
                "app": app, "system": system,
                "paper_gbps": f"{old:.9g}", "ae_gbps": f"{new:.9g}",
                "absolute_delta_pct": f"{_pct(new, old):.3f}",
                "paper_normalized": f"{old_norm:.9g}",
                "ae_normalized": f"{new_norm:.9g}",
                "normalized_delta_pct": f"{_pct(new_norm, old_norm):.3f}",
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)

    by_system = defaultdict(list)
    by_system_absolute = defaultdict(list)
    for row in rows:
        by_system[row["system"]].append(abs(float(row["normalized_delta_pct"])))
        by_system_absolute[row["system"]].append(abs(float(row["absolute_delta_pct"])))
    lines = [
        f"# 实验一与论文绘图数据对齐报告（icgrep {args.icgrep_configuration}）", "",
        "比较对象是论文 Figure 13a 绘图脚本实际读取的数据；数值比较沿用其",
        "Brill/OmniBit 0.5 缩放和按 icgrep 归一化规则。", "",
        "| 系统 | 绝对吞吐平均差异 | 绝对吞吐最大差异 | 归一化柱高平均差异 | 归一化柱高最大差异 |",
        "|---|---:|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        values = by_system[system]
        absolute = by_system_absolute[system]
        lines.append(
            f"| {system} | {statistics.mean(absolute):.2f}% | {max(absolute):.2f}% | "
            f"{statistics.mean(values):.2f}% | {max(values):.2f}% |"
        )
    lines += ["", "## Figure 13a 几何平均柱高", "",
              "| 系统 | 论文 | AE | 差异 |", "|---|---:|---:|---:|"]
    for system in SYSTEMS:
        system_rows = [row for row in rows if row["system"] == system]
        old = _gmean([float(row["paper_normalized"]) for row in system_rows])
        new = _gmean([float(row["ae_normalized"]) for row in system_rows])
        lines.append(f"| {system} | {old:.3f} | {new:.3f} | {_pct(new, old):+.2f}% |")
    largest = sorted(rows, key=lambda row: abs(float(row["absolute_delta_pct"])), reverse=True)
    lines += ["", "## 最大绝对吞吐差异", "",
              "| 应用 | 系统 | 论文 (GB/s) | AE (GB/s) | 差异 |", "|---|---|---:|---:|---:|"]
    for row in largest[:10]:
        lines.append(
            f"| {row['app']} | {row['system']} | {float(row['paper_gbps']):.6g} | "
            f"{float(row['ae_gbps']):.6g} | {float(row['absolute_delta_pct']):+.2f}% |"
        )
    if ngap_single:
        deltas = [abs(_pct(fresh["ngap"][app], ngap_single[app])) for app in APP_ORDER]
        lines += ["", "## ngAP 口径", "",
                  "提交图的 10% ngAP 柱读取 1 MB cumulative CSV；AE 按原版",
                  "single-batch producer 运行十个独立 5 MB shard。相对原版 single-batch",
                  f"数据，AE 的平均绝对差异为 {statistics.mean(deltas):.2f}%，最大为 {max(deltas):.2f}%。"]
    duplicates = {app: count for app, count in icgrep_counts.items() if count != 10}
    if duplicates:
        detail = "、".join(f"{app}={count} 行" for app, count in duplicates.items())
        lines += ["", "## icgrep 历史追加行", "",
                  "论文 plotter 对提交 CSV 的全部行直接求平均；该文件不是每个应用恰好十行，",
                  f"其中 {detail}。这些历史追加/调试行会改变 icgrep 分母并放大所有系统的",
                  "归一化柱高差异。AE 结果每个应用固定十个独立 shard，不复制这些追加行。"]
    lines += ["", f"逐应用数值见 `{args.output.name}`。", ""]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(args.output); print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
