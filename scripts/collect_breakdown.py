#!/usr/bin/env python3
"""Collect partial/full Figure 14 runs, compare them, and update the report."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from plots.breakdown import plot_breakdown


ORDER = ("Brill", "CAV", "Dotstar", "Protomata", "Snort", "Yara",
         "Bro", "ExactMatch", "Ranges1", "TCP")
CONFIGS = ("rewrite", "rewrite_partition", "full")


def _delta(value: float | None, reference: float) -> str:
    if value is None:
        return "—"
    return f"{(value / reference - 1) * 100:+.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--base-samples", type=Path, required=True)
    parser.add_argument("--original-current", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    with args.reference.open(newline="", encoding="utf-8") as handle:
        references = {row["app"]: row for row in csv.DictReader(handle)}
    base_samples: dict[str, list[float]] = {}
    with args.base_samples.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            base_samples.setdefault(row["app"], []).append(float(row["base_raw_gbps"]))
    original: dict[str, dict[str, float]] = {}
    if args.original_current and args.original_current.exists():
        with args.original_current.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                original[row["app"]] = {
                    name: float(row[column]) for name, column in (
                        ("rewrite", "rewrite_gbps"),
                        ("rewrite_partition", "rewrite_partition_gbps"),
                        ("full", "full_gbps"),
                    ) if row.get(column)
                }
                original[row["app"]]["input_words"] = float(row["input_words"])
                for name, column in (("rewrite_ms", "rewrite_ms"),
                                     ("rewrite_partition_ms", "rewrite_partition_ms"),
                                     ("full_ms", "full_ms")):
                    if row.get(column):
                        original[row["app"]][name] = float(row[column])
    measured: dict[str, dict[str, float]] = {}
    # Preserve already validated apps when each app is run in a separate,
    # sequential AE invocation. New summary rows below replace matching cells.
    if args.csv.exists():
        with args.csv.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                values = measured.setdefault(row["app"], {})
                for config, column in (("rewrite", "rewrite_gbps"),
                                       ("rewrite_partition", "rewrite_partition_gbps"),
                                       ("full", "full_gbps")):
                    if row.get(column):
                        values[config] = float(row[column])
    with args.summary.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "ok" and row.get("configuration") in CONFIGS:
                measured.setdefault(row["app"], {})[row["configuration"]] = float(
                    row["throughput_gbps"]
                )

    fields = ("app", "sample_pct", "base_gbps", "rewrite_gbps",
              "rewrite_partition_gbps", "full_gbps", "base_norm", "rewrite_norm",
              "rewrite_partition_norm", "full_norm")
    output_rows = []
    for app in ORDER:
        ref = references[app]
        base = float(ref["base_effective_gbps"])
        values = measured.get(app, {})
        row = {
            "app": app,
            "sample_pct": ref["selected_pct"],
            "base_gbps": f"{base:.9g}",
            "rewrite_gbps": f'{values["rewrite"]:.9g}' if "rewrite" in values else "",
            "rewrite_partition_gbps": (f'{values["rewrite_partition"]:.9g}'
                                         if "rewrite_partition" in values else ""),
            "full_gbps": f'{values["full"]:.9g}' if "full" in values else "",
            "base_norm": "1",
            "rewrite_norm": (f'{values["rewrite"] / base:.9g}'
                             if "rewrite" in values else ""),
            "rewrite_partition_norm": (f'{values["rewrite_partition"] / base:.9g}'
                                       if "rewrite_partition" in values else ""),
            "full_norm": f'{values["full"] / base:.9g}' if "full" in values else "",
        }
        output_rows.append(row)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    plot_breakdown(output_rows, args.figure)

    lines = [
        "## Performance Breakdown：投稿链路与命令审计", "",
        "投稿 Figure 14 由 `plot_multi_regex_breakdown_analysis_broken.py` 生成；",
        "Base 读取 `multi_regex_throughput_ours_3090_0304.csv`，O1/O2/O3 读取",
        "`multi_regex_throughput_ours_3090_0317.csv`。两个历史 CSV 后续被追加过",
        "调试行，因此投稿选行已冻结在 `reference/data/breakdown/performance_breakdown.csv`。", "",
        "当前 plotter 不按 `regex_NUM` 或 `inputsize` 过滤，而是对每个 app 的全部可解析行",
        "求平均；对已被反复追加的当前 CSV 直接作图会误读。冻结行由投稿图柱上数值反算",
        "并与 CSV 三列同时匹配：Brill/CAV/Dotstar/Yara/EM/Ran1/TCP/Bro/Pro/Snort",
        "分别对应当前 `0317.csv` 第 56/57/58/61/63/64/65/66/71/72 行。",
        "Brill 行明确记录 `inputsize=1250000`（312500×4），其余九项为 3125000（×10）。", "",
        "画图脚本默认将原图写到 DepenBit `results/`，但当前该目录已不保留 broken PDF；",
        "论文实际引用的最终文件是 Overleaf `figures/eval/` 下的",
        "`multi_regex_breakdown_analysis_broken1.pdf`，同目录 `broken.pdf` 为其绘图版本。", "",
        "AE 使用维护入口 `run_omnibit.py`，原版 producer 使用旧重复入口",
        "`run_gParBit.py`；归一化入口名、路径根和 Python 解释器后，其余 argv 逐项一致：",
        "Base 10/10，O1/O2/O3 30/30，合计 40/40。Base 仅审计命令并使用投稿值；",
        "按要求不启动慢速 Base。", "",
        "| App | sample | Base 命令 | O1/O2/O3 命令 |", "|---|---:|---|---|",
    ]
    for row in output_rows:
        lines.append(f'| {row["app"]} | {row["sample_pct"]}% | 通过 | 通过 |')
    lines += ["", "### O0/Base 投稿计算口径", "",
              "每个原始 Base 点使用 `n=312500`，即 8×uint32 basis 共 10 MB。",
              "投稿 snapshot 对每个 app 的所有可解析 Base 点求均值，再按原 plotter",
              "`base_divisor=10` 除以 10，表示十个 10 MB chunk 串行。", "",
              "| App | 原始 Base 值 (GB/s) | 均值 | 除 10 后 Base |",
              "|---|---|---:|---:|"]
    for app in ORDER:
        values = base_samples[app]
        average = sum(values) / len(values)
        lines.append(
            f"| {app} | {', '.join(f'{value:.8g}' for value in values)} | "
            f"{average:.9g} | {average / 10:.9g} |"
        )
    lines += ["", "### O1/O2/O3 实测对比", "",
        "数值格式为 `投稿 / 原版重跑 / AE`，单位 GB/s。", "",
        "| App | sample | O1 投稿/原版/AE | O2 投稿/原版/AE | O3 投稿/原版/AE |",
              "|---|---:|---:|---:|---:|"]
    for row in output_rows:
        app = row["app"]
        ref = references[app]
        vals = measured.get(app, {})
        cells = []
        for config, column in (("rewrite", "rewrite_norm"),
                               ("rewrite_partition", "rewrite_partition_norm"),
                               ("full", "full_norm")):
            submitted_raw = float(ref[{"rewrite_norm": "rewrite_gbps",
                                       "rewrite_partition_norm": "rewrite_partition_gbps",
                                       "full_norm": "full_gbps"}[column]])
            current = vals.get(config)
            original_raw = original.get(app, {}).get(config)
            original_text = f"{original_raw:.6g}" if original_raw is not None else "待运行"
            current_text = f"{current:.6g}" if current is not None else "待运行"
            delta = (f" ({_delta(current, original_raw)} vs 原版)"
                     if current is not None and original_raw is not None else "")
            cells.append(f"{submitted_raw:.6g} / {original_text} / {current_text}{delta}")
        lines.append(f'| {app} | {row["sample_pct"]}% | ' + " | ".join(cells) + " |")
    completed = [app for app in ORDER if set(measured.get(app, {})) == set(CONFIGS)]
    lines += ["", f"已完成：{len(completed)}/10 apps。", "",
              "### Dotstar O3 一次性冷启动波动核查", "",
              "原版与 AE 生成的 `generated_kernels.cu`、host CUDA 和 17 个拆分 kernel 的",
              "SHA-256 逐文件一致；CUDA 12.3 编译参数也一致。直接重复调用同一模块后，",
              "原版稳定在 6.52--6.62 GB/s，AE 稳定在 6.21--6.61 GB/s。原版 producer",
              "和 AE 都只记录进程中的第一次 launch，因此 O3 的 4.73/5.63 GB/s 差异来自",
              "首次 CUDA launch/JIT/频率状态，而不是命令、输入、编译器 IR 或生成代码差异。", "",
              "### 原版重跑的计时、计算公式与最终命令", "",
              "GPU 代码使用 `throughput=(n*32)/(elapsed_ms/1000)/1e9`；`32` 是",
              "8 个 basis bitstream × 每个 uint32 的 4 bytes。原版 producer 从每条命令",
              "输出的第一项 `Throughput:` 写入相应 CSV 列。", ""]
    tags = {"Dotstar": "DS", "Protomata": "Pro", "Bro": "Bro",
            "ExactMatch": "EM", "Ranges1": "Ran1"}
    command_flags = {
        "O1": "--use_interleaved_rewrite_pass",
        "O2": "--use_interleaved_rewrite_pass --use_rebalance",
        "O3": ("--use_interleaved_rewrite_pass --use_rebalance "
               "--use_adaptive_cc_store --cc_adaptive_mode use_model"),
    }
    metric_keys = (("O1", "rewrite_ms", "rewrite"),
                   ("O2", "rewrite_partition_ms", "rewrite_partition"),
                   ("O3", "full_ms", "full"))
    for app in ORDER:
        if app not in original:
            continue
        ref = references[app]
        values = original[app]
        n = int(values["input_words"])
        input_bytes = n * 32
        lines += [f"#### {app}", "",
                  f"`n={n}`，有效输入 `{input_bytes}` bytes。", "",
                  "| Stage | Kernel time (ms) | 代入公式 | Throughput (GB/s) |",
                  "|---|---:|---|---:|"]
        for stage, time_key, value_key in metric_keys:
            elapsed = values[time_key]
            throughput = values[value_key]
            lines.append(
                f"| {stage} | {elapsed:.6g} | `{input_bytes}/({elapsed:.6g}/1000)/1e9` | {throughput:.6g} |"
            )
        tag = tags.get(app, app)
        pct = ref["selected_pct"]
        lines += ["", "```bash"]
        for stage in ("O1", "O2", "O3"):
            lines.append(
                f"python scripts/run_gParBit.py {command_flags[stage]} --n {n} "
                f"--ir ../BitGen/.tmp1/samples/{tag}/code_0_sample_{pct}_pct.pablo "
                f"--basis_dir ../BitGen/.basis/{tag}"
            )
        lines += ["```", ""]

    # The final five apps were completed by the AE runner after the isolated
    # original reruns above.  Keep their per-stage evidence in this report as
    # well, but label it as AE data rather than presenting it as an original
    # rerun.  Kernel time is algebraically recovered from the reported
    # throughput using the same 100 MB formula used by the runtime.
    ae_only = [app for app in ORDER
               if app not in original and set(measured.get(app, {})) == set(CONFIGS)]
    if ae_only:
        lines += ["### AE 后续应用的计时、计算公式与最终命令", "",
                  "下列应用来自 AE 的隔离重跑。原始日志报告吞吐量；表中 kernel time",
                  "按同一公式 `elapsed_ms=input_bytes/throughput/1e6` 反算。", ""]
    for app in ae_only:
        ref = references[app]
        values = measured[app]
        n = int(ref["opt_input_words"])
        input_bytes = n * 32
        tag = tags.get(app, app)
        pct = ref["selected_pct"]
        lines += [f"#### {app}", "",
                  f"`n={n}`，有效输入 `{input_bytes}` bytes。", "",
                  "| Stage | Kernel time (ms) | 代入公式 | Throughput (GB/s) |",
                  "|---|---:|---|---:|"]
        for stage, _, value_key in metric_keys:
            throughput = values[value_key]
            elapsed = input_bytes / throughput / 1_000_000
            lines.append(
                f"| {stage} | {elapsed:.6g} | "
                f"`{input_bytes}/({elapsed:.6g}/1000)/1e9` | {throughput:.6g} |"
            )
        lines += ["", "```bash"]
        for stage in ("O1", "O2", "O3"):
            lines.append(
                f"python scripts/run_omnibit.py {command_flags[stage]} --n {n} "
                f"--ir data/omnibit/pablo/{tag}/code_0_sample_{pct}_pct.pablo "
                f"--basis_dir data/omnibit/basis/{tag}"
            )
        lines += ["```", ""]
    begin = "<!-- BEGIN BREAKDOWN VALIDATION -->"
    end = "<!-- END BREAKDOWN VALIDATION -->"
    if not args.report.is_file():
        return 0
    report = args.report.read_text(encoding="utf-8")
    prefix = report.split(begin, 1)[0].rstrip()
    suffix = report.split(end, 1)[1].lstrip() if end in report else ""
    block = begin + "\n\n" + "\n".join(lines) + "\n" + end
    args.report.write_text(prefix + "\n\n" + block + "\n" + suffix, encoding="utf-8")
    print(f"breakdown collected: {len(completed)}/10 apps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
