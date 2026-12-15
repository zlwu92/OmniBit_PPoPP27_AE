#!/usr/bin/env python3
"""Prove Figure 14 AE commands match the submitted producer commands."""

from __future__ import annotations

import argparse
from pathlib import Path

from .breakdown_runner import command
from .config import runner_options, workload


APPS = ("Brill", "CAV", "Dotstar", "Protomata", "Snort", "Yara",
        "Bro", "ExactMatch", "Ranges1", "TCP")


def _logical(argv: list[str]) -> list[str]:
    # The AE keeps one maintained runner (run_omnibit.py); the submitted
    # producer used its older duplicate run_gParBit.py.  Compare the actual
    # experiment flags and data paths, not the intentionally renamed entrypoint.
    result = ["<python>", "<omnibit-runner>"]
    index = 2
    while index < len(argv):
        token = argv[index]
        if token == "--ir":
            path = Path(argv[index + 1])
            result += [token, f"<pablo>/{path.parent.name}/{path.name}"]
            index += 2
        elif token == "--basis_dir":
            result += [token, f"<basis>/{Path(argv[index + 1]).name}"]
            index += 2
        else:
            result.append(token)
            index += 1
    return result


def _original(app: str, configuration: str) -> list[str]:
    item = workload(app)
    pct_by_app = {
        "Brill": 20, "CAV": 20, "Dotstar": 20, "Protomata": 70,
        "Snort": 30, "Yara": 20, "Bro": 20, "ExactMatch": 20,
        "Ranges1": 20, "TCP": 20,
    }
    flags = {
        "base": ["--prof_base_fuse"],
        "rewrite": ["--use_interleaved_rewrite_pass"],
        "rewrite_partition": ["--use_interleaved_rewrite_pass", "--use_rebalance"],
        "full": ["--use_interleaved_rewrite_pass", "--use_rebalance",
                 "--use_adaptive_cc_store", "--cc_adaptive_mode", "use_model"],
    }
    pct = pct_by_app[app]
    input_words = 1_250_000 if app == "Brill" else 3_125_000
    tag = item["omnibit_name"]
    return [
        "python", "scripts/run_gParBit.py",
        *flags[configuration],
        "--n", str(input_words),
        "--ir", f"../BitGen/.tmp1/samples/{tag}/code_0_sample_{pct}_pct.pablo",
        "--basis_dir", f"../BitGen/.basis/{tag}",
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    options = runner_options("breakdown")
    rows = []
    for app in APPS:
        statuses = {}
        for configuration in options["flags_by_configuration"]:
            ae = command(app, configuration, Path("/ae-work") / app / configuration)
            statuses[configuration] = _logical(ae) == _logical(
                _original(app, configuration)
            )
        rows.append((app, options["sample_pct_by_app"][app], statuses))
    if not all(all(statuses.values()) for _, _, statuses in rows):
        raise RuntimeError("Figure 14 command mismatch")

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
        "AE 统一调用维护入口 `run_omnibit.py`；投稿 producer 的旧重复入口为",
        "`run_gParBit.py`。归一化该入口名、路径根和 Python 解释器后，其余 argv",
        "逐项一致：Base 10/10，O1/O2/O3 30/30，合计 40/40。",
        "Base 只审计命令，不启动慢速运行。", "",
        "| App | 投稿 sample | Base 命令 | O1/O2/O3 命令 |", "|---|---:|---|---|",
    ]
    for app, pct, statuses in rows:
        base = '通过' if statuses['base'] else '失败'
        optimized = '通过' if all(statuses[name] for name in
                                  ('rewrite', 'rewrite_partition', 'full')) else '失败'
        lines.append(f"| {app} | {pct}% | {base} | {optimized} |")
    lines += ["", "### O1/O2/O3 实测对比", "", "尚未获得有效复测结果。"]
    begin = "<!-- BEGIN BREAKDOWN VALIDATION -->"
    end = "<!-- END BREAKDOWN VALIDATION -->"
    report = args.report.read_text(encoding="utf-8")
    block = begin + "\n\n" + "\n".join(lines) + "\n\n" + end
    if begin in report and end in report:
        prefix = report.split(begin, 1)[0].rstrip()
        suffix = report.split(end, 1)[1].lstrip()
        report = prefix + "\n\n" + block + "\n" + suffix
    else:
        report = report.rstrip() + "\n\n" + block + "\n"
    args.report.write_text(report, encoding="utf-8")
    base_passed = sum(statuses['base'] for _, _, statuses in rows)
    optimized_passed = sum(sum(statuses[name] for name in
                               ('rewrite', 'rewrite_partition', 'full'))
                           for _, _, statuses in rows)
    print(f"Base command audit: {base_passed}/10 passed")
    print(f"O1/O2/O3 command audit: {optimized_passed}/30 passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
