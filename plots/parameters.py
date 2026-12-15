"""Shared plotting for parameter sensitivity and input scalability."""

from __future__ import annotations

import math
from pathlib import Path

from .framework import APP_LABELS, APP_ORDER


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def normalize(series: dict[str, dict[str, float]], values: list[str]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    baseline = values[0]
    for app, row in series.items():
        if baseline not in row or row[baseline] <= 0:
            continue
        result[app] = {value: row[value] / row[baseline]
                       for value in values if value in row and row[value] > 0}
    result["Gmean"] = {
        value: geometric_mean([result[app][value] for app in result
                               if app != "Gmean" and value in result[app]])
        for value in values
        if any(value in row for app, row in result.items() if app != "Gmean")
    }
    return result


def plot_grouped(normalized: dict[str, dict[str, float]], values: list[str],
                 output: Path, legend_labels: list[str] | None = None,
                 style: str = "default",
                 series_scales: dict[str, float] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apps = [app for app in APP_ORDER if app in normalized]
    if "Gmean" in normalized:
        apps.append("Gmean")
    paper_scalability = style == "scalability_submission"
    sensitivity_eta = style == "sensitivity_eta_submission"
    sensitivity_tau = style == "sensitivity_tau_submission"
    paper_sensitivity = sensitivity_eta or sensitivity_tau
    paper_style = paper_scalability or paper_sensitivity
    width = (0.16 if paper_scalability else 0.20) if paper_style else 0.8 / len(values)
    gap = 0.6
    x = (list(range(len(apps) - 1)) + [len(apps) - 1 + gap]
         if paper_style and apps[-1] == "Gmean" else list(range(len(apps))))
    colors = ("#4c95cb", "#f19b61", "#E9D8A6", "#5E9E9D",
              "#76D1ED" if paper_scalability else "#90BE6D")
    hatches = ("//", "\\", "..", "--", "xx")
    figsize = ((15, 5) if paper_scalability else
               (15, 5.5) if sensitivity_eta else
               (12, 4) if sensitivity_tau else (14, 4.5))
    fig, ax = plt.subplots(figsize=figsize)
    maximum = 1.0
    for index, value in enumerate(values):
        scale = (series_scales or {}).get(value, 1.0)
        heights = [normalized.get(app, {}).get(value, float("nan")) * scale
                   for app in apps]
        finite = [height for height in heights if math.isfinite(height)]
        maximum = max(maximum, *finite)
        positions = ([pos + (index - (len(values) - 1) / 2) * width for pos in x]
                     if paper_style else
                     [pos - .4 + width / 2 + index * width for pos in x])
        bars = ax.bar(positions, heights, width,
                      label=(legend_labels or values)[index], color=colors[index],
                      edgecolor="black", linewidth=1.2 if paper_style else 1.0,
                      hatch=hatches[index] if paper_style else None)
        if paper_scalability:
            gmean = heights[-1]
            if math.isfinite(gmean):
                bar = bars[-1]
                ax.text(bar.get_x() + bar.get_width() / 2, gmean * 1.1,
                        f"{gmean:.2f}", ha="center", va="bottom",
                        fontsize=18, fontweight="bold")
        elif paper_sensitivity:
            y_max = 2.0 if sensitivity_eta else 1.1
            for app, height, bar in zip(apps, heights, bars):
                if not math.isfinite(height) or (app != "Gmean" and height <= y_max):
                    continue
                y = min(height, y_max) + (0.1 if sensitivity_eta else 0.0)
                ax.text(bar.get_x() + bar.get_width() / 2 +
                        (0.05 if sensitivity_eta else 0.0), y,
                        f"{height:.2f}", ha="center", va="bottom",
                        rotation=90, fontsize=20 if sensitivity_eta else 18,
                        fontweight="bold", clip_on=False)
    ax.axhline(1, color="red", linestyle="--", linewidth=1)
    label_size = 25 if paper_scalability or sensitivity_eta else 20 if sensitivity_tau else None
    ax.set_ylabel("Normalized Throughput", fontsize=label_size,
                  fontweight="bold" if paper_style else None,
                  labelpad=25 if paper_style else None)
    ax.set_xticks(x, [APP_LABELS.get(app, app) for app in apps],
                  fontsize=25 if paper_style else None,
                  fontweight="bold" if paper_style else None)
    if paper_scalability:
        import matplotlib.ticker as mticker
        upper = max(2, 2 ** math.ceil(math.log2(maximum)))
        ticks = tuple(2 ** exponent for exponent in range(
            0, int(math.log2(upper)) + 1
        ))
        ax.set_yscale("log", base=2)
        ax.set_ylim(top=upper)
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.tick_params(axis="y", which="major", labelsize=25)
        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_fontweight("bold")
        ax.yaxis.grid(True, color="gray", linestyle="--", linewidth=.5, alpha=.6)
        ax.axvline(x=x[-2] + .5 + gap / 2, color="gray", linestyle="--", linewidth=2)
        group_half = len(values) * width / 2
        ax.set_xlim(x[0] - group_half - .2, x[-1] + group_half + .2)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        legend = ax.legend(ncol=5, loc="center", bbox_to_anchor=(.5, 1.05),
                           fontsize=22, frameon=False)
        for text in legend.get_texts():
            text.set_fontweight("bold")
    elif paper_sensitivity:
        y_min, y_max = ((0.0, 2.0) if sensitivity_eta else (0.8, 1.1))
        ticks = ([0.0, 1.0, 2.0] if sensitivity_eta else [0.8, 0.9, 1.0, 1.1])
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(ticks)
        ax.tick_params(axis="y", labelsize=25)
        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_fontweight("bold")
        ax.yaxis.grid(True, color="gray", linestyle="--", linewidth=.5, alpha=.6)
        ax.axvline(x=x[-2] + .5 + gap / 2, color="gray", linestyle="--", linewidth=2)
        group_half = len(values) * width / 2
        ax.set_xlim(x[0] - group_half - .2, x[-1] + group_half + .2)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        legend = ax.legend(ncol=4, loc="center", bbox_to_anchor=(.5, 1.05),
                           fontsize=22, frameon=False)
        for text in legend.get_texts():
            text.set_fontweight("bold")
    else:
        ax.set_ylim(max(0, min(.8, minimum(normalized))), maximum * 1.15)
        ax.grid(axis="y", alpha=.3)
        ax.legend(ncol=len(values), loc="upper center", bbox_to_anchor=(.5, 1.16),
                  frameon=False)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def minimum(normalized: dict[str, dict[str, float]]) -> float:
    values = [value for row in normalized.values() for value in row.values()
              if math.isfinite(value)]
    return min(values) if values else 0.0
