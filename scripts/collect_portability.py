#!/usr/bin/env python3
"""Collect Figure 18 portability data and render paper-named outputs."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from plots.framework import APP_ORDER
from plots.portability import (PCTS, app_means, geometric, load_stages,
                               paired_speedups, plot_speedup, plot_throughput)


def _cell(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) else f"{value:.9g}"


def _ratio_delta(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{(value - 1) * 100:.3f}"


def _update_report(path: Path, rows: list[dict[str, str]], notes: list[str],
                   stage_lines: list[str]) -> None:
    if not path.is_file():
        return
    begin, end = "<!-- BEGIN PORTABILITY VALIDATION -->", "<!-- END PORTABILITY VALIDATION -->"
    lines = ["## Portability / Adaptability：RTX PRO 5000 vs RTX 3090", "", *notes, "",
             "| App | 投稿 speedup | 原版最新 speedup | AE speedup | AE/原版 PRO5000 | AE/投稿 PRO5000 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['app']} | {row['submission_speedup'] or '—'} | "
            f"{row['original_speedup'] or '待运行'} | {row['ae_speedup'] or '待运行'} | "
            f"{(row['ae_vs_original_pct'] + '%') if row['ae_vs_original_pct'] else '—'} | "
            f"{(row['ae_vs_submission_pct'] + '%') if row['ae_vs_submission_pct'] else '—'} |"
        )
    if stage_lines:
        lines.extend(["", "### 已完成应用逐 shard 明细", "", *stage_lines])
    block = begin + "\n\n" + "\n".join(lines) + "\n\n" + end
    text = path.read_text(encoding="utf-8")
    if begin in text and end in text:
        text = (text.split(begin, 1)[0].rstrip() + "\n\n" + block + "\n\n"
                + text.split(end, 1)[1].lstrip())
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-3090", type=Path, required=True)
    parser.add_argument("--submission-pro5000", type=Path, required=True)
    parser.add_argument("--original-3090", type=Path)
    parser.add_argument("--original-pro5000", type=Path)
    parser.add_argument("--ae-3090", type=Path)
    parser.add_argument("--ae-pro5000", type=Path)
    parser.add_argument("--ae-pro5000-brill-x10-reuse", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    rtx = load_stages(args.submission_3090, rtx3090_submission=True)
    submitted = load_stages(args.submission_pro5000)
    original_3090 = (load_stages(args.original_3090)
                     if args.original_3090 and args.original_3090.exists() else {})
    original = (load_stages(args.original_pro5000)
                if args.original_pro5000 and args.original_pro5000.exists() else {})
    ae_3090 = (load_stages(args.ae_3090)
               if args.ae_3090 and args.ae_3090.exists() else {})
    ae_default = (load_stages(args.ae_pro5000)
                  if args.ae_pro5000 and args.ae_pro5000.exists() else {})
    brill_x10_reuse = (
        load_stages(args.ae_pro5000_brill_x10_reuse)
        if args.ae_pro5000_brill_x10_reuse
        and args.ae_pro5000_brill_x10_reuse.exists() else {}
    )
    # Keep the submitted no-reuse policy as the primary result.  Its four
    # missing Brill stages match the submitted CSV; x10+reuse is diagnostic.
    ae = ae_default

    data = {"submission": submitted, "original": original, "ae": ae}
    means = {name: app_means(value) for name, value in data.items()}
    references = {"submission": rtx,
                  "original": original_3090 or rtx,
                  "ae": ae_3090 or rtx}
    speedups = {name: paired_speedups(references[name], value)
                for name, value in data.items()}
    ae_vs_original = paired_speedups(original, ae)
    ae_vs_submission = paired_speedups(submitted, ae)
    rtx_means = app_means(rtx)
    ae_rtx_means = app_means(ae_3090)
    result_dir, figure_dir = root / "results/portability", root / "figures/portability"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    detail = result_dir / "portability_stage_comparison.csv"
    with detail.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["app", "pct", "rtx3090_submission", "pro5000_submission",
                         "rtx3090_original", "pro5000_original",
                         "rtx3090_ae", "pro5000_ae"])
        for app in APP_ORDER:
            for pct in PCTS:
                writer.writerow([app, pct, _cell(rtx.get(app, {}).get(pct)),
                                 _cell(submitted.get(app, {}).get(pct)),
                                 _cell(original_3090.get(app, {}).get(pct)),
                                 _cell(original.get(app, {}).get(pct)),
                                 _cell(ae_3090.get(app, {}).get(pct)),
                                 _cell(ae.get(app, {}).get(pct))])

    rows: list[dict[str, str]] = []
    for app in APP_ORDER:
        row = {
            "app": app,
            "rtx3090_submission": _cell(rtx_means.get(app)),
            "rtx3090_ae": _cell(ae_rtx_means.get(app)),
            "pro5000_submission": _cell(means["submission"].get(app)),
            "submission_speedup": _cell(speedups["submission"].get(app)),
            "pro5000_original": _cell(means["original"].get(app)),
            "original_speedup": _cell(speedups["original"].get(app)),
            "pro5000_ae": _cell(means["ae"].get(app)),
            "ae_speedup": _cell(speedups["ae"].get(app)),
            "ae_vs_original_pct": _ratio_delta(ae_vs_original.get(app)),
            "ae_vs_submission_pct": _ratio_delta(ae_vs_submission.get(app)),
        }
        rows.append(row)
    def complete_geometric(values: dict[str, float]) -> float | None:
        return geometric(list(values.values())) if all(app in values for app in APP_ORDER) else None

    gmean = {
        "app": "Gmean",
        "rtx3090_submission": _cell(geometric(list(rtx_means.values()))),
        "rtx3090_ae": _cell(geometric(list(ae_rtx_means.values()))),
        "pro5000_submission": _cell(geometric(list(means["submission"].values()))),
        "submission_speedup": _cell(geometric(list(speedups["submission"].values()))),
        "pro5000_original": _cell(complete_geometric(means["original"])),
        "original_speedup": _cell(complete_geometric(speedups["original"])),
        "pro5000_ae": _cell(geometric(list(means["ae"].values()))),
        "ae_speedup": _cell(geometric(list(speedups["ae"].values()))),
        "ae_vs_original_pct": _ratio_delta(complete_geometric(ae_vs_original)),
        "ae_vs_submission_pct": _ratio_delta(geometric(list(ae_vs_submission.values()))),
    }
    rows.append(gmean)
    stage_lines = [
        "| App | Shard | RTX3090 投稿版 | RTX3090 AE 最新 | PRO5000 投稿版 | PRO5000 原版最新 | PRO5000 AE 最新 | 投稿 speedup | 原版 speedup | AE speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for app in APP_ORDER:
        if app not in ae:
            continue
        for pct in PCTS:
            rtx_value = rtx.get(app, {}).get(pct)
            ae_rtx_value = (ae_3090 or rtx).get(app, {}).get(pct)
            submitted_value = submitted.get(app, {}).get(pct)
            original_value = original.get(app, {}).get(pct)
            ae_value = ae.get(app, {}).get(pct)
            stage_lines.append(
                f"| {app} | {pct}% | {_cell(rtx_value) or '—'} | "
                f"{_cell(ae_rtx_value) or '—'} | {_cell(submitted_value) or '—'} | "
                f"{_cell(original_value) or '—'} | {_cell(ae_value) or '—'} | "
                f"{_cell(submitted_value / rtx_value) if submitted_value and rtx_value else '—'} | "
                f"{_cell(original_value / ae_rtx_value) if original_value and ae_rtx_value else '—'} | "
                f"{_cell(ae_value / ae_rtx_value) if ae_value and ae_rtx_value else '—'} |"
            )
    if brill_x10_reuse.get("Brill"):
        stage_lines.extend([
            "", "### Brill：x9.3/None 与 x10/use-model+memory-reuse 对比", "",
            "| Shard | 投稿 PRO5000 | AE x9.3/None | AE x10+reuse |",
            "|---:|---:|---:|---:|",
        ])
        for pct in PCTS:
            stage_lines.append(
                f"| {pct}% | {_cell(submitted.get('Brill', {}).get(pct)) or '—'} | "
                f"{_cell(ae_default.get('Brill', {}).get(pct)) or '—'} | "
                f"{_cell(brill_x10_reuse['Brill'].get(pct)) or '—'} |"
            )
        comparison = result_dir / "portability_brill_policy_comparison.csv"
        with comparison.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["shard", "submission_pro5000", "ae_x9.3_none",
                             "ae_x10_use_model_memreuse"])
            for pct in PCTS:
                writer.writerow([
                    pct, _cell(submitted.get("Brill", {}).get(pct)),
                    _cell(ae_default.get("Brill", {}).get(pct)),
                    _cell(brill_x10_reuse["Brill"].get(pct)),
                ])
    stem = "portability_analysis_speedup_3090_vs_pro5000"
    with (result_dir / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    throughput_stem = "portability_analysis_throughput_3090_vs_pro5000"
    throughput_fields = ["app", "rtx3090_submission", "rtx3090_ae", "pro5000_submission",
                         "pro5000_original", "pro5000_ae"]
    with (result_dir / f"{throughput_stem}.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=throughput_fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in throughput_fields} for row in rows)

    # The paper-named PDF is the fresh AE reproduction, not a diagnostic
    # overlay of submission/original/current values.  Keep the three-way
    # comparison in the CSV and report above.
    current_speedups = speedups["ae"]
    speedup_plot = {
        "RTX 3090": {app: 1.0 for app in APP_ORDER if app in current_speedups},
        "RTX PRO 5000": current_speedups,
    }
    speedup_plot_csv = result_dir / f"{stem}-final-plot.csv"
    with speedup_plot_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = ["app", "rtx3090_throughput_gbps", "pro5000_throughput_gbps",
                  "rtx3090_normalized", "pro5000_normalized"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for app in APP_ORDER:
            if app not in current_speedups:
                continue
            writer.writerow({
                "app": app,
                "rtx3090_throughput_gbps": _cell(ae_rtx_means.get(app)),
                "pro5000_throughput_gbps": _cell(means["ae"].get(app)),
                "rtx3090_normalized": "1",
                "pro5000_normalized": _cell(current_speedups.get(app)),
            })
        writer.writerow({
            "app": "Gmean",
            "rtx3090_throughput_gbps": _cell(geometric(list(ae_rtx_means.values()))),
            "pro5000_throughput_gbps": _cell(geometric(list(means["ae"].values()))),
            "rtx3090_normalized": "1",
            "pro5000_normalized": _cell(geometric(list(current_speedups.values()))),
        })
    plot_speedup(speedup_plot, figure_dir / f"{stem}.pdf")

    throughput_plot = {"RTX 3090 (submission)": rtx_means,
                       "RTX PRO 5000 (submission)": means["submission"]}
    if ae_rtx_means:
        throughput_plot["RTX 3090 (AE)"] = ae_rtx_means
    if means["original"]:
        throughput_plot["RTX PRO 5000 (original)"] = means["original"]
    if means["ae"]:
        throughput_plot["RTX PRO 5000 (AE)"] = means["ae"]
    throughput_plot_csv = result_dir / f"{throughput_stem}-final-plot.csv"
    with throughput_plot_csv.open("w", newline="", encoding="utf-8") as handle:
        fields = ["app", *throughput_plot]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for app in APP_ORDER:
            writer.writerow({"app": app, **{
                name: _cell(values.get(app))
                for name, values in throughput_plot.items()
            }})
        writer.writerow({"app": "Gmean", **{
            name: _cell(geometric(list(values.values())))
            for name, values in throughput_plot.items()
        }})
    plot_throughput(throughput_plot,
                    figure_dir / f"{throughput_stem}.pdf")

    _update_report(args.report or root / "docs/VALIDATION_REPORT.md", rows, [
        ("AE 只在 RTX PRO 5000 上执行本实验；RTX 3090 AE 列直接复用已完成的当前 single-batch 十 shard 数据，避免重复运行。"
         if ae_3090 else
         "AE 只在 RTX PRO 5000 上执行本实验；当前未传入 AE RTX 3090 数据，AE speedup 暂以投稿 RTX 3090 数据为分母。"),
        "投稿 Figure 18 对每个应用先计算十个 10% shard 的 `PRO5000/RTX3090` 比值算术平均，",
        "再对十个应用取几何平均；RTX 3090 的 Brill stage 值按投稿 plotter 乘 0.5。",
        "AE 的 10 条外层应用命令（内部共 100 个 shard）已与原版",
        "`run_multi_regex_throughput(all_pct=True)` 做语义审计：",
        "Brill 使用投稿版 93 MB，其余应用为 100 MB；均启用 rewrite + rebalance +",
        "adaptive CC (`None`)，不启用 memory reuse。",
        "投稿版与 AE 的 Brill 60/80/90/100% 均因 OOM 缺失；x10+reuse 仅作补充对照。",
        "AE 的 100 个 Pablo IR 和 80 个 basis 文件已与原版 BitGen 输入逐文件 SHA-256 对齐。",
        f"投稿版总 Gmean 已恢复为 {gmean['submission_speedup']}×（论文正文 1.67×）。",
    ], stage_lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
