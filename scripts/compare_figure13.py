#!/usr/bin/env python3
"""Compare fresh AE Figure 13 measurements with the submitted figure inputs."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plots.framework import APP_LABELS, APP_ORDER, SYSTEM_LABELS, SYSTEMS, _paper_value

REFERENCE = ROOT / "reference/data/figure13.csv"
FRESH_SOURCES = {
    "single_batch": {
        "omnibit": ROOT / "results/single_batch/omnibit.csv",
        "bitgen": ROOT / "results/single_batch/bitgen.csv",
        "ngap": ROOT / "results/single_batch/ngap.csv",
        "hyperscan": ROOT / "results/single_batch/hyperscan.csv",
        "icgrep": ROOT / "results/single_batch/icgrep.csv",
    },
    "overall": {
        "omnibit": ROOT / "results/overall/my3090.csv",
        "bitgen": ROOT / "results/overall/my3090.csv",
        "ngap": ROOT / "results/overall/my3090.csv",
        "hyperscan": ROOT / "results/overall/hyliu3090.csv",
        "icgrep": ROOT / "results/overall/hyliu3090.csv",
    },
}


def _read_reference() -> dict[tuple[int, str, str], float]:
    with REFERENCE.open(newline="", encoding="utf-8") as handle:
        return {
            (int(row["target_pct"]), row["app"], row["system"]):
                float(row["throughput_gbps"])
            for row in csv.DictReader(handle)
        }


def _read_fresh() -> dict[tuple[int, str, str], float]:
    result = {}
    for experiment, sources in FRESH_SOURCES.items():
        wanted_pcts = {10} if experiment == "single_batch" else {30, 60, 100}
        cache: dict[Path, list[dict[str, str]]] = {}
        for system, path in sources.items():
            if path not in cache:
                with path.open(newline="", encoding="utf-8") as handle:
                    cache[path] = list(csv.DictReader(handle))
            for row in cache[path]:
                pct = int(row["target_pct"])
                if (row["status"] == "ok" and pct in wanted_pcts
                        and row["system"] == system):
                    result[(pct, row["app"], system)] = float(row["throughput_gbps"])
    return result


def _gmean(values: list[float]) -> float:
    valid = [value for value in values if value > 0 and math.isfinite(value)]
    return math.exp(sum(math.log(value) for value in valid) / len(valid))


def _delta(new: float, old: float) -> float:
    return (new / old - 1.0) * 100.0


def _rows() -> list[dict[str, object]]:
    paper, fresh = _read_reference(), _read_fresh()
    missing = [key for pct in (10, 30, 60, 100) for app in APP_ORDER
               for system in SYSTEMS for key in [(pct, app, system)]
               if key not in paper or key not in fresh]
    if missing:
        raise RuntimeError(f"missing Figure 13 comparison points: {missing[:12]}")
    rows = []
    for pct in (10, 30, 60, 100):
        for app in APP_ORDER:
            paper_base = paper[(pct, app, "icgrep")]
            fresh_base = fresh[(pct, app, "icgrep")]
            for system in SYSTEMS:
                old = paper[(pct, app, system)]
                new = fresh[(pct, app, system)]
                old_plot = _paper_value(system, app, pct, old, "submitted_figure")
                new_plot = _paper_value(system, app, pct, new, "submitted_figure")
                old_norm, new_norm = old_plot / paper_base, new_plot / fresh_base
                rows.append({
                    "target_pct": pct, "app": app, "system": system,
                    "paper_gbps": old, "ae_gbps": new,
                    "absolute_delta_pct": _delta(new, old),
                    "paper_normalized": old_norm, "ae_normalized": new_norm,
                    "normalized_delta_pct": _delta(new_norm, old_norm),
                })
    return rows


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict[str, object]], output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    def draw(pct: int, value_key: str, suffix: str, ylabel: str) -> None:
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharex=True)
        for ax, system in zip(axes.flat, SYSTEMS):
            selected = [row for row in rows
                        if row["target_pct"] == pct and row["system"] == system]
            x = list(range(len(APP_ORDER)))
            paper = [float(row[f"paper_{value_key}"]) for row in selected]
            ae = [float(row[f"ae_{value_key}"]) for row in selected]
            width = .38
            ax.bar([value - width / 2 for value in x], paper, width,
                   label="Submitted", color="#b7b7b7", edgecolor="black", linewidth=.6)
            ax.bar([value + width / 2 for value in x], ae, width,
                   label="Fresh AE", color="#4c95cb", edgecolor="black", linewidth=.6)
            ax.set_yscale("log", base=2)
            if value_key == "normalized":
                ax.axhline(1, color="#b2182b", linestyle="--", linewidth=.7)
            old_g, new_g = _gmean(paper), _gmean(ae)
            ax.set_title(f"{SYSTEM_LABELS[system]}  Gmean {old_g:.2f}→{new_g:.2f}", fontsize=10)
            ax.grid(axis="y", linestyle=":", linewidth=.5, alpha=.65)
            ax.set_xticks(x, [APP_LABELS.get(app, app) for app in APP_ORDER],
                          rotation=35, ha="right", fontsize=8)
        axes.flat[-1].axis("off")
        axes[0, 0].set_ylabel(ylabel)
        axes[1, 0].set_ylabel(ylabel)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        axes.flat[-1].legend(handles, labels, loc="center", frameon=False, fontsize=11)
        fig.suptitle(f"Figure 13 {pct}%: fresh AE vs. submitted data ({suffix})", fontsize=14)
        fig.tight_layout()
        fig.savefig(output_dir / f"ae_vs_submitted_{pct}pct_{suffix}.pdf", bbox_inches="tight")
        plt.close(fig)

    for pct in (10, 30, 60, 100):
        draw(pct, "normalized", "normalized", "Normalized throughput")
        draw(pct, "gbps", "absolute", "Throughput (GB/s)")


def _write_report(rows: list[dict[str, object]], path: Path) -> None:
    lines = [
        "# Figure 13 新测结果与提交版逐项对比", "",
        "比较采用论文实际嵌入 Figure 13 的口径：每个应用按各自 icgrep 归一化；",
        "OmniBit/Brill 只在 10% 面板乘 0.5；BitGen/Protomata 在 30/60/100%",
        "分别除以 50/100/100。", "",
        "提交值冻结在 `reference/data/figure13.csv`：10% 取投稿 plotter 的",
        "`multi_pct_3090_0326.csv` stage 行及 DepenBit/results 下三份独立-shard baseline CSV，",
        "ngAP 取投稿 plotter 实际使用的 accumulative CSV；30/60/100% 取对应 cumulative CSV。", "",
        "10% 投稿 icgrep 文件为 `DepenBit/results/multi_regex_throughput_icgrep_3090_20260301.csv`",
        "（100 行，每应用 10 行，SHA-256 `2241343758d46db0...`）。旧报告误用了同名的",
        "`BitGen/results/csv/` 文件（130 行，Brill 27 行，SHA-256 `1873fb79c849f864...`）。",
        "用投稿 plotter 的默认参数和 DepenBit 文件重画后，10% PNG 与论文嵌入 PDF 在 144 DPI 下",
        "具有相同 SHA-256 `eee6d981ccd4eecc...`，并得到 OmniBit Gmean 23.430769。", "",
        "## 几何平均与分母分解", "",
        "| Target | 系统 | 提交归一化 Gmean | AE 归一化 Gmean | 差异 | 绝对吞吐 Gmean 差异 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for pct in (10, 30, 60, 100):
        for system in SYSTEMS:
            selected = [row for row in rows
                        if row["target_pct"] == pct and row["system"] == system]
            old_norm = _gmean([float(row["paper_normalized"]) for row in selected])
            new_norm = _gmean([float(row["ae_normalized"]) for row in selected])
            old_abs = _gmean([float(row["paper_gbps"]) for row in selected])
            new_abs = _gmean([float(row["ae_gbps"]) for row in selected])
            lines.append(f"| {pct}% | {system} | {old_norm:.3f} | {new_norm:.3f} | "
                         f"{_delta(new_norm, old_norm):+.2f}% | {_delta(new_abs, old_abs):+.2f}% |")

    lines += ["", "## 每个 target 的最大逐应用偏差", "",
              "下表按归一化柱高的绝对百分比差异排序；这直接对应图中柱子的变化。", "",
              "| Target | 应用 | 系统 | 提交柱高 | AE 柱高 | 差异 | 绝对吞吐差异 |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for pct in (10, 30, 60, 100):
        selected = sorted((row for row in rows if row["target_pct"] == pct),
                          key=lambda row: abs(float(row["normalized_delta_pct"])), reverse=True)
        for row in selected[:8]:
            lines.append(f"| {pct}% | {row['app']} | {row['system']} | "
                         f"{float(row['paper_normalized']):.3g} | {float(row['ae_normalized']):.3g} | "
                         f"{float(row['normalized_delta_pct']):+.2f}% | "
                         f"{float(row['absolute_delta_pct']):+.2f}% |")

    lines += ["", "## 每个系统差距最大的应用", "",
              "| Target | 系统 | 应用 | 归一化柱高差异 | 绝对吞吐差异 |",
              "|---:|---|---|---:|---:|"]
    for pct in (10, 30, 60, 100):
        for system in SYSTEMS:
            selected = [row for row in rows
                        if row["target_pct"] == pct and row["system"] == system]
            row = max(selected, key=lambda item: abs(float(item["normalized_delta_pct"])))
            lines.append(f"| {pct}% | {system} | {row['app']} | "
                         f"{float(row['normalized_delta_pct']):+.2f}% | "
                         f"{float(row['absolute_delta_pct']):+.2f}% |")

    lines += ["", "## 结论", ""]
    ten_icgrep = [row for row in rows if row["target_pct"] == 10 and row["system"] == "icgrep"]
    base_old = _gmean([float(row["paper_gbps"]) for row in ten_icgrep])
    base_new = _gmean([float(row["ae_gbps"]) for row in ten_icgrep])
    ten_omni = [row for row in rows if row["target_pct"] == 10 and row["system"] == "omnibit"]
    omni_old = _gmean([float(row["paper_gbps"]) for row in ten_omni])
    omni_new = _gmean([float(row["ae_gbps"]) for row in ten_omni])
    lines += [
        f"- 10% 的 23.43→{_gmean([float(row['ae_normalized']) for row in ten_omni]):.2f} "
        f"由两部分共同造成：OmniBit 绝对吞吐 Gmean 变化 {_delta(omni_new, omni_old):+.2f}%，"
        f"icgrep 分母 Gmean 变化 {_delta(base_new, base_old):+.2f}%。后者会同步移动除 icgrep 外的所有柱。",
        "- 10% 投稿 plotter 实际读取的 DepenBit 版 icgrep/BitGen/Hyperscan CSV "
        "都是每应用十行；此前 21.90 的旧报告误用了另一份历史 CSV。当前差异不是聚合行数错误，"
        "而是新测 icgrep 分母（尤其 Snort）相对投稿测量发生了明显变化。",
        "- 该错误只影响旧的提交版对照计算，不影响已经保存的 Fresh AE 原始测量和聚合 CSV；"
        "因此无需重跑实验，重新选取正确参考文件并重画即可。",
        "- 10% ngAP 提交柱读取一条 1 MB cumulative `10pct.acc`，Fresh AE 则按"
        "single-batch 定义平均十个独立 5 MB shard；它是实验口径差异，不是同一测量的性能回退。",
        "- 30/60/100% 最大的 OmniBit 绝对差异主要集中在 Protomata 和 Brill；"
        "这些点在当前原仓库与 AE 的底层命令已对齐，属于提交时生成结果/运行状态与当前环境的差异。",
        "- 每个 target 均提供 normalized 与 absolute 两张按系统分面的图；完整 200 个点见结果 CSV。", "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    rows = _rows()
    _write_csv(rows, ROOT / "results/alignment/figure13-ae-vs-submitted.csv")
    _plot(rows, ROOT / "figures/alignment")
    _write_report(rows, ROOT / "docs/FIGURE13_RESULT_ALIGNMENT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
