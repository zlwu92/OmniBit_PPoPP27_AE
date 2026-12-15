"""Collection and plotting helpers for RTX 3090 / RTX PRO 5000 portability."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .framework import APP_LABELS, APP_ORDER


PCTS = tuple(range(10, 101, 10))
ALIASES = {"DS": "Dotstar", "Pro": "Protomata", "EM": "ExactMatch",
           "Ran1": "Ranges1", "Bro217": "Bro"}
StageData = dict[str, dict[int, float]]


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.upper() in {"N/A", "NA", "NONE", "NULL", "NAN"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def load_stages(path: Path, *, rtx3090_submission: bool = False) -> StageData:
    """Load an original CSV, an AE stage CSV, or one AE result JSON."""
    result: StageData = {}
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        app = ALIASES.get(str(payload["app"]), str(payload["app"]))
        for row in payload.get("stages", []):
            if row.get("status") != "ok":
                continue
            try:
                pct = int(row["stage_pct"])
                value = float(row["throughput_gbps"])
            except (KeyError, TypeError, ValueError):
                continue
            if app in APP_ORDER and pct in PCTS and value > 0:
                result.setdefault(app, {})[pct] = value
        return result
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        ae_summary = {"app", "target_pct", "throughput_gbps"}.issubset(fields)
        ae_stages = {"app", "stage_pct", "throughput_gbps"}.issubset(fields)
        producer = {"app_name", "stage_pct", "throughput"}.issubset(fields)
        if not (ae_summary or ae_stages or producer):
            raise ValueError(f"unsupported portability CSV schema: {path}")
        for row in reader:
            if ae_summary or ae_stages:
                if row.get("status") != "ok":
                    continue
                # A single-batch details CSV contains every evaluated system.
                # Portability compares OmniBit across GPUs, so ignore baseline
                # rows when that discriminator is present.
                if "system" in fields and row.get("system") != "omnibit":
                    continue
                app = row["app"].strip()
                # Detailed result files contain both target_pct (10 for the
                # single-batch experiment) and the actual shard stage_pct.
                pct_raw = row["stage_pct"] if ae_stages else row["target_pct"]
                value_raw = row["throughput_gbps"]
            else:
                if row.get("row_type") and row["row_type"].strip().lower() != "stage":
                    continue
                if row.get("target_pct") and row["target_pct"].strip() not in {"", "100"}:
                    continue
                app = ALIASES.get(row["app_name"].strip(), row["app_name"].strip())
                pct_raw, value_raw = row["stage_pct"], row["throughput"]
            try:
                pct = int(float(pct_raw))
            except (TypeError, ValueError):
                continue
            value = _number(value_raw)
            if app not in APP_ORDER or pct not in PCTS or value is None or value <= 0:
                continue
            if rtx3090_submission and app == "Brill":
                value *= 0.5
            # The submitted plotter collapsed later duplicate rows with max().
            result.setdefault(app, {})[pct] = max(
                value, result.get(app, {}).get(pct, float("-inf"))
            )
    return result


def arithmetic(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def geometric(values: list[float]) -> float:
    valid = [value for value in values if value > 0 and math.isfinite(value)]
    return math.exp(sum(math.log(value) for value in valid) / len(valid)) if valid else float("nan")


def app_means(data: StageData) -> dict[str, float]:
    return {app: arithmetic([data[app][pct] for pct in PCTS if pct in data.get(app, {})])
            for app in APP_ORDER if data.get(app)}


def paired_speedups(reference: StageData, candidate: StageData) -> dict[str, float]:
    return {
        app: arithmetic([
            candidate[app][pct] / reference[app][pct]
            for pct in PCTS
            if pct in reference.get(app, {}) and pct in candidate.get(app, {})
            and reference[app][pct] > 0 and candidate[app][pct] > 0
        ])
        for app in APP_ORDER
        if any(pct in reference.get(app, {}) and pct in candidate.get(app, {})
               for pct in PCTS)
    }


def plot_speedup(speedups: dict[str, dict[str, float]], output: Path) -> None:
    """Render the two-GPU paper figure using the submitted visual policy."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apps = [app for app in APP_ORDER if any(app in row for row in speedups.values())]
    labels = [APP_LABELS.get(app, app) for app in apps] + ["Gmean"]
    series = {
        name: [values.get(app, float("nan")) for app in apps]
        + [geometric(list(values.values()))]
        for name, values in speedups.items()
    }
    count = max(1, len(series))
    width = .25
    gap = .6
    x = list(range(len(labels) - 1)) + [len(labels) - 1 + gap]
    colors = ("#f19b61", "#4c95cb")
    hatches = ("//", "\\\\")
    y_max = 2.0
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for index, ((name, values), color, hatch) in enumerate(
            zip(series.items(), colors, hatches)):
        positions = [value + (index - (count - 1) / 2) * width for value in x]
        bars = ax.bar(positions, values, width, label=name, color=color,
                      edgecolor="black", linewidth=1.2, hatch=hatch)
        for item_index, (bar, value) in enumerate(zip(bars, values)):
            if not math.isfinite(value):
                continue
            is_gmean = item_index == len(values) - 1
            overflow = value > y_max
            if not (is_gmean or overflow):
                continue
            y = y_max if overflow else value + .03
            ax.text(bar.get_x() + bar.get_width() / 2, y, f"{value:.2f}",
                    ha="center", va="top" if overflow else "bottom",
                    fontsize=11, fontweight="bold")
    ax.axhline(1, color="red", linestyle="--", linewidth=1)
    ax.set_ylabel("Normalized Throughput", fontsize=16, fontweight="bold")
    ax.set_xticks(x, labels, fontsize=14, fontweight="bold")
    ax.set_yticks([0, 1, 2], ["0", "1", "2"], fontsize=14,
                  fontweight="bold")
    ax.set_ylim(0, y_max)
    group_half = count * width / 2
    ax.set_xlim(x[0] - group_half - .35, x[-1] + group_half + .35)
    ax.grid(axis="y", color="gray", linestyle="--", alpha=.6, linewidth=.5)
    ax.axvline(x=x[-2] + .5 + gap / 2, color="gray", linestyle="--",
               linewidth=2)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.15), ncol=count,
              frameon=False, prop={"size": 15, "weight": "bold"})
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_throughput(series_values: dict[str, dict[str, float]], output: Path) -> None:
    """Absolute-throughput companion using the same adaptive framework."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apps = [app for app in APP_ORDER if any(app in row for row in series_values.values())]
    labels = [APP_LABELS.get(app, app) for app in apps] + ["Gmean"]
    series = {name: [values.get(app, float("nan")) for app in apps]
              + [geometric(list(values.values()))]
              for name, values in series_values.items()}
    count, width = len(series), min(.32, .72 / max(1, len(series)))
    x = list(range(len(labels) - 1)) + [len(labels) - .55]
    colors = ("#f19b61", "#4c95cb", "#7db7b5", "#937860")
    hatches = ("//", "\\\\", "..", "xx")
    maximum = max(value for values in series.values() for value in values
                  if math.isfinite(value))
    y_max = math.ceil(maximum * 1.15 / 10) * 10
    fig, ax = plt.subplots(figsize=(10, 3.5))
    for index, ((name, values), color, hatch) in enumerate(
            zip(series.items(), colors, hatches)):
        ax.bar([value + (index - (count - 1) / 2) * width for value in x], values,
               width, label=name, color=color, edgecolor="black", linewidth=1.2,
               hatch=hatch)
    ax.set_ylabel("Throughput (GB/s)", fontsize=16, fontweight="bold")
    ax.set_xticks(x, labels, fontsize=13, fontweight="bold")
    ax.set_ylim(0, y_max)
    ax.grid(axis="y", alpha=.45, linewidth=.5)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.16), ncol=count,
              frameon=False, prop={"size": 14, "weight": "bold"})
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
