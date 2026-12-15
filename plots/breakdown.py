"""Figure 14 optimization-breakdown plot in the submitted-paper style."""

from __future__ import annotations

import math
from pathlib import Path

from .framework import APP_LABELS


def _display_y(value: float) -> float:
    """Submitted plot's piecewise 0/10/1000/10000 vertical mapping."""
    if value <= 10:
        return value / 10
    if value <= 1000:
        return 1 + (math.log10(value) - 1) / 2
    return 2 + math.log10(value / 1000)


def plot_breakdown(rows: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configurations = ("base_norm", "rewrite_norm", "rewrite_partition_norm", "full_norm")
    labels = ("O0: Base", "O1: Rewrite", "O2: O1+Rebalance", "O3: O2+Recomputing")
    colors = ("#4c95cb", "#f19b61", "#E9D8A6", "#5E9E9D")
    complete = [row for row in rows if all(row.get(key) not in (None, "")
                                           for key in configurations)]
    if not complete:
        return
    apps = [APP_LABELS.get(row["app"], row["app"]) for row in complete]
    values = [[float(row[key]) for row in complete] for key in configurations]
    if len(complete) == 10:
        apps.append("Gmean")
        for series in values:
            series.append(math.exp(sum(math.log(value) for value in series) / len(series)))

    width = .22
    gap = .6
    x = list(range(len(apps) - 1)) + [len(apps) - 1 + gap]
    # The submitted PDF was cropped in PowerPoint to roughly 3.33:1.  Emit
    # that final aspect ratio directly so no post-processing is required.
    fig, ax = plt.subplots(figsize=(16, 4.8))
    for index, (name, color, series) in enumerate(zip(labels, colors, values)):
        offset = (index - 1.5) * width
        bars = ax.bar([value + offset for value in x], [_display_y(value) for value in series],
                      width=width, label=name, color=color, edgecolor="black",
                      linewidth=1.2)
        for bar, raw in zip(bars, series):
            shown = _display_y(raw)
            if index == 0:
                y, vertical = shown + .08, "bottom"
            else:
                y, vertical = min(shown * .99, 2.98), "top"
            ax.text(bar.get_x() + bar.get_width() / 2 + .01, y, f"{raw:.2f}",
                    ha="center", va=vertical, rotation=90, fontsize=16,
                    fontweight="bold", clip_on=True)

    ax.set_ylim(0, 3)
    ax.set_yticks([0, 1, 2, 3],
                  ["0", r"$\mathbf{10^{1}}$", r"$\mathbf{10^{3}}$",
                   r"$\mathbf{10^{4}}$"],
                  fontsize=25, fontweight="bold")
    ax.axhline(_display_y(1), color="red", linestyle="--", linewidth=1)
    ax.set_xticks(x, apps, fontsize=25, fontweight="bold")
    ax.set_ylabel("Throughput\nNormalized to Base", fontsize=28,
                  fontweight="bold", labelpad=25)
    ax.yaxis.grid(True, color="gray", linestyle="--", linewidth=.5, alpha=.6)
    ax.xaxis.grid(False)
    # Separate the per-application bars from Gmean.  The blue break mark in
    # the paper PDF was added later in PowerPoint and is intentionally not
    # reproduced here.
    separator = (x[-2] + x[-1]) / 2
    ax.axvline(x=separator, color="gray", linestyle="--", linewidth=2, zorder=4)
    ax.set_xlim(x[0] - len(labels) * width / 2 - .35,
                x[-1] + len(labels) * width / 2 + .35)
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    legend = ax.legend(loc="center", bbox_to_anchor=(.5, 1.05), ncol=4,
                       fontsize=18, frameon=False)
    for text in legend.get_texts():
        text.set_fontweight("bold")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
