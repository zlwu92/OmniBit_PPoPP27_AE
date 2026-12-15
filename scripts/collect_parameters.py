#!/usr/bin/env python3
"""Collect sensitivity/scalability runs, plot them, and update validation report."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from plots.framework import APP_ORDER
from plots.parameters import normalize, plot_grouped
from scripts.config import artifact_config


def read_runs(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["status"] == "ok"]


def read_single_batch(path: Path) -> dict[str, float]:
    """Read either an AE summary or the original multi-pct stage CSV."""
    aliases = {"DS": "Dotstar", "Pro": "Protomata", "EM": "ExactMatch",
               "Ran1": "Ranges1", "Bro217": "Bro"}
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    if "system" in rows[0]:
        selected: dict[str, tuple[int, float]] = {}
        priority = {"x10": 3, "default": 2, "x5": 1}
        for row in rows:
            if row.get("status") != "ok" or row.get("system") != "omnibit":
                continue
            app = aliases.get(row["app"], row["app"])
            rank = priority.get(row.get("configuration", "default"), 0)
            value = float(row["throughput_gbps"])
            if app not in selected or rank > selected[app][0]:
                selected[app] = (rank, value)
        return {app: value for app, (_, value) in selected.items()}
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get("row_type") != "stage" or row.get("status", "").upper() != "OK":
            continue
        try:
            value = float(row["throughput"])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0:
            app = aliases.get(row["app_name"], row["app_name"])
            grouped.setdefault(app, []).append(value)
    return {app: sum(values) / len(values) for app, values in grouped.items() if values}


def write_wide(path: Path, data: dict[str, dict[str, float]], values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["app", *values])
        for app in [*APP_ORDER, "Gmean"]:
            if app in data:
                writer.writerow([app, *[f'{data[app].get(value, float("nan")):.9g}'
                                        if value in data[app] else "" for value in values]])


def reference_gmeans(path: Path, values: list[str]) -> dict[str, float]:
    return read_wide(path, values)["Gmean"]


def read_wide(path: Path, values: list[str]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            result[row["app"]] = {}
            for value in values:
                try:
                    result[row["app"]][value] = float(row[value])
                except (KeyError, TypeError, ValueError):
                    continue
    return result


def _number(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _delta(value: float | None, reference: float | None) -> str:
    if value is None or reference is None or reference == 0:
        return "—"
    return f"{(value / reference - 1) * 100:+.1f}%"


def detail_table(parameter: str, values: list[str],
                 submitted: dict[str, dict[str, float]],
                 original: dict[str, dict[str, float]],
                 ae: dict[str, dict[str, float]],
                 labels: dict[str, str] | None = None) -> list[str]:
    lines = [f"### {parameter} 逐应用明细", "",
             "| App | 参数 | 投稿版 | 原版最新 | AE | AE/原版 | AE/投稿 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for app in APP_ORDER:
        for value in values:
            submitted_value = submitted.get(app, {}).get(value)
            original_value = original.get(app, {}).get(value)
            ae_value = ae.get(app, {}).get(value)
            lines.append(
                f"| {app} | {(labels or {}).get(value, value)} | "
                f"{_number(submitted_value)} | {_number(original_value)} | "
                f"{_number(ae_value)} | {_delta(ae_value, original_value)} | "
                f"{_delta(ae_value, submitted_value)} |"
            )
    return lines


def scalability_combined_table(
    values: list[str],
    submitted_absolute: dict[str, dict[str, float]],
    original_absolute: dict[str, dict[str, float]],
    ae_absolute: dict[str, dict[str, float]],
    submitted_normalized: dict[str, dict[str, float]],
    original_normalized: dict[str, dict[str, float]],
    ae_normalized: dict[str, dict[str, float]],
) -> list[str]:
    lines = [
        "### Scalability 逐应用：绝对吞吐与相对 5 MB speedup",
        "",
        "下表前三个数值列均为绝对吞吐（GB/s），后三个数值列才是 speedup。",
        "",
        "| App | Input | 投稿 GB/s | 原版 GB/s | AE GB/s | 投稿 speedup | 原版 speedup | AE speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for app in APP_ORDER:
        for value in values:
            label = f"{int(value) // 1_000_000} MB"
            lines.append(
                f"| {app} | {label} | "
                f"{_number(submitted_absolute.get(app, {}).get(value))} | "
                f"{_number(original_absolute.get(app, {}).get(value))} | "
                f"{_number(ae_absolute.get(app, {}).get(value))} | "
                f"{_number(submitted_normalized.get(app, {}).get(value))} | "
                f"{_number(original_normalized.get(app, {}).get(value))} | "
                f"{_number(ae_normalized.get(app, {}).get(value))} |"
            )
    return lines


def update_report(report: Path, title: str,
                  rows: list[tuple[str, float, float | None, float | None]],
                  notes: list[str], details: list[str] | None = None) -> None:
    if not report.is_file():
        return
    begin = f"<!-- BEGIN {title.upper()} VALIDATION -->"
    end = f"<!-- END {title.upper()} VALIDATION -->"
    shard_begin = f"<!-- BEGIN {title.upper()} SHARD DETAILS -->"
    shard_end = f"<!-- END {title.upper()} SHARD DETAILS -->"
    text = report.read_text(encoding="utf-8")
    preserved_shards = ""
    if shard_begin in text and shard_end in text:
        preserved_shards = (shard_begin + text.split(shard_begin, 1)[1]
                            .split(shard_end, 1)[0] + shard_end)
    lines = [f"## {title}：投稿版 / 原版最新 / AE 对比", "", *notes, "",
             "| 参数 | 投稿版 Gmean | 原版最新 | AE Gmean |", "|---:|---:|---:|---:|"]
    for value, submitted, original, ae in rows:
        lines.append(f"| {value} | {submitted:.4f} | " +
                     (f"{original:.4f} | " if original is not None else "待独立重跑 | ") +
                     (f"{ae:.4f} |" if ae is not None else "待运行 |"))
    if details:
        lines.extend(["", *details])
    if preserved_shards:
        lines.extend(["", preserved_shards])
    block = begin + "\n\n" + "\n".join(lines) + "\n\n" + end
    if begin in text and end in text:
        text = text.split(begin, 1)[0].rstrip() + "\n\n" + block + "\n" + text.split(end, 1)[1].lstrip()
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    report.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("sensitivity", "scalability"), required=True)
    parser.add_argument(
        "--parameter",
        choices=("eta", "tau"),
        help="collect one sensitivity parameter without requiring the other",
    )
    parser.add_argument(
        "--original-results",
        type=Path,
        nargs="+",
        help="original DepenBit parameter CSV files used for a three-way comparison",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        nargs="+",
        required=True,
        help="one or more run-summary.csv files",
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--original-single-batch", type=Path,
                        help="original multi-pct stage CSV used by the submitted 100MB bar")
    args = parser.parse_args()
    root = args.root.resolve()
    report = args.report or root / "docs/VALIDATION_REPORT.md"
    runs = [row for summary in args.summary for row in read_runs(summary)]
    if args.experiment == "sensitivity":
        specs = [
            ("eta", ["5", "10", "20", "40"],
             "multi_regex_ours_sensitivity_eta_gmean_overflow_only"),
            ("tau", ["0.5", "1", "1.5", "2"],
             "multi_regex_ours_sensitivity_cc_threshold_gmean_overflow_only_casestudy"),
        ]
        if args.parameter:
            specs = [spec for spec in specs if spec[0] == args.parameter]
        report_rows: list[tuple[str, float, float | None, float | None]] = []
        detail_blocks: list[str] = []
        for parameter, values, stem in specs:
            absolute: dict[str, dict[str, float]] = {}
            for row in runs:
                if row["parameter"] == parameter:
                    absolute.setdefault(row["app"], {})[row["parameter_value"]] = float(row["throughput_gbps"])
            normalized_all = normalize(absolute, values)
            if parameter == "tau":
                sensitivity = artifact_config()["experiments"]["sensitivity"]
                paper_apps = sensitivity["paper_tau_apps"]
                extended_apps = sensitivity["extended_tau_apps"]
                normalized = normalize(
                    {app: absolute[app] for app in paper_apps if app in absolute}, values
                )
                extended = normalize(
                    {app: absolute[app] for app in extended_apps if app in absolute}, values
                )
                extended_stem = stem + "_extended_ds_pro"
                write_wide(root / "results/sensitivity" / f"{extended_stem}.csv",
                           extended, values)
                plot_grouped(
                    extended, values,
                    root / "figures/sensitivity" / f"{extended_stem}.pdf",
                    style="sensitivity_tau_submission",
                )
            else:
                normalized = normalized_all
            csv_path = root / "results/sensitivity" / f"{stem}.csv"
            write_wide(csv_path, normalized, values)
            plot_grouped(
                normalized, values, root / "figures/sensitivity" / f"{stem}.pdf",
                style=("sensitivity_eta_submission" if parameter == "eta"
                       else "sensitivity_tau_submission"),
            )
            submitted_table = read_wide(
                root / f"reference/data/sensitivity/{parameter}_submission_normalized.csv",
                values,
            )
            submitted = submitted_table["Gmean"]
            original_normalized: dict[str, dict[str, float]] = {}
            if args.original_results:
                aliases = {"EM": "ExactMatch", "Ran1": "Ranges1"}
                value_key = "cc_basis_load_threshold" if parameter == "tau" else "opt3_chain_eta"
                original_absolute: dict[str, dict[str, float]] = {}
                for path in args.original_results:
                    with path.open(newline="", encoding="utf-8") as handle:
                        for row in csv.DictReader(handle):
                            if value_key not in row or not row.get("throughput"):
                                continue
                            app = aliases.get(row.get("app_name", ""), row.get("app_name", ""))
                            value = f"{float(row[value_key]):g}"
                            original_absolute.setdefault(app, {})[value] = float(row["throughput"])
                original_normalized = normalize(original_absolute, values)
            original_gmean = original_normalized.get("Gmean", {})
            for value in values:
                report_rows.append((f"{parameter}={value}", submitted[value],
                                    original_gmean.get(value),
                                    normalized.get("Gmean", {}).get(value)))
            if detail_blocks:
                detail_blocks.append("")
            detail_blocks.extend(detail_table(
                parameter, values, submitted_table, original_normalized, normalized,
                {value: f"{parameter}={value}" for value in values},
            ))
        # Only a complete eta+tau collection owns the canonical report block.
        # Per-parameter validation runs still emit CSV/PDF, but must not append
        # duplicate partial sections to the shared report.
        if args.parameter is None:
            update_report(report, "Sensitivity", report_rows,
                          ["投稿值由论文最终 PDF 与投稿 CSV 的 20% 批次交叉恢复；",
                           "当前历史 CSV 后续混入调试追加行，AE 不对整表盲目求平均。"],
                          detail_blocks)
    else:
        values = ["5000000", "10000000", "20000000", "40000000", "100000000"]
        absolute: dict[str, dict[str, float]] = {}
        for row in runs:
            absolute.setdefault(row["app"], {})[row["input_bytes"]] = float(row["throughput_gbps"])
        # Every AE point is the arithmetic mean of the same ten independently
        # compiled 10% shard programs at that exact input length.  Each program
        # is compiled once, then its SO is reused with the host-provided n.
        normalized = normalize(absolute, values)
        stem = "multi_regex_ours_scalability_gmean_overflow_only_100mb"
        write_wide(root / "results/scalability" / f"{stem}.csv", normalized, values)
        plot_grouped(normalized, values, root / "figures/scalability" / f"{stem}.pdf",
                     ["5MB", "10MB", "20MB", "40MB", "100MB"],
                     style="scalability_submission",
                     series_scales={"40000000": 1.2, "100000000": 1.5})
        submitted_absolute = read_wide(
            root / "reference/data/scalability/scalability_submission.csv", values
        )
        submitted_table = normalize(
            {app: row for app, row in submitted_absolute.items() if app != "Gmean"},
            values,
        )
        # Preserve the exact submitted Gmean row used by the paper plotter.
        submitted = submitted_absolute["Gmean"]
        original_normalized: dict[str, dict[str, float]] = {}
        original_absolute: dict[str, dict[str, float]] = {}
        original_paths = args.original_results or sorted(
            (root / "results/scalability").glob(
                "multi_regex_throughput_ours_scalability_*original*.csv"
            )
        )
        if original_paths:
            columns = dict(zip(values, [
                "throughput_n_156250", "throughput_n_312500",
                "throughput_n_625000", "throughput_n_1250000",
                "throughput_n_3125000",
            ]))
            for path in original_paths:
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        app = row.get("app_name", "")
                        if not app:
                            continue
                        for value, column in columns.items():
                            try:
                                measured = float(row.get(column, ""))
                            except (TypeError, ValueError):
                                continue
                            if measured > 0:
                                original_absolute.setdefault(app, {})[value] = measured
            original_single_path = (args.original_single_batch or
                                    root / "results/single_batch/omnibit_hyliu3090_20261104.csv")
            if original_single_path.exists():
                for app, throughput in read_single_batch(original_single_path).items():
                    original_absolute.setdefault(app, {})["100000000"] = throughput
            original_normalized = normalize(original_absolute, values)
        eta_10pct = {
            "Brill": 0, "CAV": 50, "Dotstar": 20, "Protomata": 20,
            "Snort": 30, "Yara": 20, "Bro": 40, "ExactMatch": 40,
            "Ranges1": 30, "TCP": 20,
        }
        provenance_path = root / "results/scalability/scalability_5mb_provenance.csv"
        with provenance_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "app", "submission_5mb_gbps", "original_current_5mb_gbps",
                "ae_current_5mb_gbps", "submission_eta", "current_eta",
                "n_words", "flags",
            ])
            for app in [name for name in normalized if name != "Gmean"]:
                writer.writerow([
                    app,
                    submitted_absolute.get(app, {}).get("5000000", ""),
                    original_absolute.get(app, {}).get("5000000", ""),
                    absolute.get(app, {}).get("5000000", ""),
                    2, eta_10pct[app], 156250,
                    "--use_interleaved_rewrite_pass --use_rebalance "
                    "--use_adaptive_cc_store --cc_adaptive_mode None",
                ])
        original_gmean = original_normalized.get("Gmean", {})
        update_report(report, "Scalability",
                      [(f"{int(value)//1_000_000} MB", submitted[value],
                        original_gmean.get(value), normalized.get("Gmean", {}).get(value))
                       for value in values],
                      [f"当前已完成 {len(absolute)}/10 个应用；"
                       + ("表中 Gmean 为十个应用的最终结果。" if len(absolute) == 10
                          else "未完成前表中 Gmean 仅代表已完成子集。"),
                       "投稿 CSV 的 5/10/20/40 MB 列来自同一个 10% IR；其所谓 100 MB 列并非该 IR 的 100 MB 结果，而是直接复制 single-batch 十个 shard 的算术平均。",
                       "原投稿列名为 `throughput_n_32000000`，plotter 又将它标为 100MB；逐项核验与投稿 single-batch 均值完全一致。",
                       "修正后的 AE 编译十个独立 shard 各一次，随后以 host 传入的 n 在 5/10/20/40/100 MB 上复用 SO；每个长度取十项吞吐的算术平均。",
                       "原版与 AE 均在 hyliu3090 的同一 RTX 3090 上逐应用重跑；短至毫秒级的点可能存在时钟波动。",
                       "投稿主机 shell history 确认最终图由 `python scripts/plot_multi_regex_ours_scalability.py --y_log2 --enable_hatch` 生成。AE 已恢复其 15×5 inch 版式、五组配色、hatch、log2 刻度、Gmean 分隔线、字体和标注；绘图时按展示策略将 40MB/100MB 系列分别统一乘 1.2/1.5（CSV 保留未缩放实测值），y 轴上限取覆盖绘图最大值的下一档 2 的幂。",
                       "投稿 scalability 数据来自 `multi_regex_throughput_ours_scalability_3090_0305.csv`。hyliu3090 上保留的 OmniBit Git 历史表明：投稿日快照为 `6ba18e47`（3/5），随后 `29568d29`（3/17，`fix bug for rebalance`）和 `bd88cb29`（4/2，memory-reuse/codegen）继续修改核心实现。因此投稿 CSV 与当前重跑不是同一 compiler/runtime 快照。",
                       "`6ba18e47` 还不是可独立构建的完整归档：`sync_partition_pass.py` 已导入 `resolve_opt3_chain_eta`，但同一提交的 `common/opt3_params.py` 尚未定义它；定义及按应用参数表直到 `29568d29` 才提交。投稿结果由当时含未提交改动的工作区产生，不能仅 checkout `6ba18e47` 原样复现。",
                       "已完成应用中，当前原版与 AE 使用同机、同 IR、同输入和等价 argv 后大体对齐，而两者同时显著快于 3/5 投稿值；这将差异定位为投稿结果与当前源码的版本 provenance 不一致，而非 AE wrapper、绘图归一化或 GPU 型号错误。"],
                      [
                          "### Scalability 数据来源与执行策略核查",
                          "",
                          "| 数据列 | Producer | 底层入口 | 5/10/20/40 MB | 100 MB | Compiler/runtime |",
                          "|---|---|---|---|---|---|",
                          "| 投稿版 | `run_multi_regex_throughput_scalability` | `run_gParBit.py` | 同一 10% IR，`n=156250/312500/625000/1250000` | 从投稿 single-batch 十 shard 算术平均复制 | 3/5 结果快照；早于后续核心实现更新 |",
                          "| 原版历史重跑 | 同一原版 producer 重跑 | 当前 `run_gParBit.py` | 单个 10% IR、同 n、同 flags | 当前原版 single-batch 十 shard 均值 | 当前源码 + CUDA 12.3 |",
                          "| AE 修正版 | `parameter_runner.py` | 首次 `--run_100pct`，后续 `--run_precompiled_multi_pct` | 十个 shard 各编译一次；不同长度复用 SO，取算术平均 | 同左 | 当前源码 + CUDA 12.3 |",
                          "",
                          "投稿 plotter 的 `_avg_series()` 先按应用对同名列取算术平均（该 CSV 每个应用仅一行），再以每个应用自身 5 MB 吞吐归一化；Gmean 对十个应用取几何平均。当前 AE collector 保持相同数学定义。",
                          "",
                          "### 5 MB 基线显著变快的原因核查",
                          "",
                          "投稿数据仍作为历史参考列保留，但修正后的 AE scalability 不再复制其混合工作负载策略：五个输入长度均覆盖同一组十个 shard；SO 复用时只改变 host n 和对应 basis 长度。",
                          "",
                          "真正变化的是命令未显式写出的 compiler 配置。3/5 快照使用统一 `OPT3_CHAIN_ETA_DEFAULT=2.0`；3/17 修复后改为按应用/比例解析 η，并同时修复 rebalance 的依赖合法性检查、拆分和 kernel 顺序。当前 10% η 如下：",
                          "",
                          "| App | Brill | CAV | Dotstar | Protomata | Snort | Yara | Bro | ExactMatch | Ranges1 | TCP |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                          "| 投稿 3/5 快照 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |",
                          "| 当前源码 | 0 | 50 | 20 | 20 | 30 | 20 | 40 | 40 | 30 | 20 |",
                          "",
                          "CAV 5 MB 单变量验证（同机、同 IR、同输入、同当前源码）进一步确认隐式 η 会显著改变基线：",
                          "",
                          "| 数据 | η | Throughput (GB/s) |",
                          "|---|---:|---:|",
                          "| 投稿 CSV | 旧快照默认 2 | 0.845788 |",
                          "| 当前源码强制 `--opt3_chain_eta 2` | 2 | 0.494412 |",
                          "| 当前 AE 自动配置 | 50 | 2.54181 |",
                          "",
                          "因此，当前 5 MB 基线显著变快不是输入、绘图或 AE wrapper 错误，而是 3/5 之后的按应用 η 调参与 rebalance/codegen 修复共同造成。单独把当前代码改回 η=2 也不能恢复投稿值，说明必须保留完整的投稿 compiler 工作区快照才能做到逐值复现；当前 Git 提交没有保存该完整快照。",
                          "",
                          *scalability_combined_table(
                              values,
                              {app: row for app, row in submitted_absolute.items()
                               if app != "Gmean"},
                              original_absolute, absolute, submitted_table,
                              original_normalized, normalized,
                          ),
                      ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
