"""Collection and plotting API for the four Overall Performance panels."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import statistics
from typing import Iterable

from scripts.config import artifact_config


APP_ORDER = ("Brill", "CAV", "Dotstar", "Protomata", "Snort", "Yara",
             "Bro", "ExactMatch", "Ranges1", "TCP")
APP_LABELS = {"Dotstar": "DS", "Protomata": "Pro", "ExactMatch": "EM",
              "Ranges1": "Ran1"}
SYSTEMS = ("omnibit", "bitgen", "ngap", "hyperscan", "icgrep")
SYSTEM_LABELS = {"omnibit": "OᴍɴɪBɪᴛ", "bitgen": "BɪᴛGᴇɴ", "ngap": "ngAP",
                 "hyperscan": "Hyperscan", "icgrep": "icgrep"}
COLORS = ("#4c95cb", "#f19b61", "#7db7b5", "#937860", "#E9D8A6")
HATCHES = ("..", "//", "\\\\", "xx", "--")
PCTS = (10, 30, 60, 100)
OverallData = dict[int, dict[str, dict[str, float]]]


def native_single_batch_means(path: Path) -> dict[str, float]:
    """Average all independent 10% shards per app from a native baseline CSV."""
    aliases = {"Bro217": "Bro", "DS": "Dotstar", "Pro": "Protomata",
               "EM": "ExactMatch", "Ran1": "Ranges1"}
    values: dict[str, list[float]] = {}
    sampled: dict[str, list[str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"app_name", "throughput", "sampled"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"native CSV lacks {sorted(required)}: {path}")
        for row in reader:
            try:
                value = float(row["throughput"]) / 1000.0
            except (TypeError, ValueError):
                continue
            app = aliases.get(row["app_name"].strip(), row["app_name"].strip())
            values.setdefault(app, []).append(value)
            sampled.setdefault(app, []).append(row["sampled"].strip().lower())
    missing = [app for app in APP_ORDER if app not in values]
    if missing:
        raise RuntimeError(f"native single-batch CSV misses {missing}: {path}")
    expected = {f"{pct}pct" for pct in range(10, 101, 10)}
    invalid = {
        app: labels for app, labels in sampled.items()
        if len(labels) != 10 or set(labels) != expected
    }
    if invalid:
        raise RuntimeError(
            f"native single-batch CSV must contain exactly ten distinct shards per app: "
            f"{invalid} ({path})"
        )
    return {app: statistics.mean(values[app]) for app in APP_ORDER}


def _validate_single_batch_summary_row(row: dict[str, str], path: Path) -> None:
    """Reject stale/incomplete AE summaries before they reach a figure."""
    if row.get("experiment") != "single_batch" or row.get("target_pct") != "10":
        return
    successful = {int(value) for value in row.get("successful_stages", "").split(";")
                  if value}
    failed = {int(value) for value in row.get("failed_stages", "").split(";") if value}
    if not successful and not failed:
        return
    expected = set(range(10, 101, 10))
    if successful | failed != expected:
        raise RuntimeError(
            f"invalid single-batch shard coverage for {row.get('system')}/"
            f"{row.get('app')}: successful={sorted(successful)}, failed={sorted(failed)} "
            f"in {path}"
        )


def _csv_paths(sources: Path | Iterable[Path]) -> list[Path]:
    if isinstance(sources, Path):
        if sources.is_dir():
            raise ValueError("pass explicit result CSV paths, not a directory")
        return [sources]
    return [Path(path) for path in sources]


def collect_overall(
    sources: Path | Iterable[Path],
    preferred_sources: dict[str, Path] | None = None,
    preferred_configurations: dict[tuple[str, str], str] | None = None,
) -> OverallData:
    """Merge successful rows and reject ambiguous cross-source duplicates."""
    collected: OverallData = {}
    origins: dict[tuple[int, str, str], Path] = {}
    preferred = {system: Path(path).resolve()
                 for system, path in (preferred_sources or {}).items()}
    preferred_configs = preferred_configurations or {}
    for summary_csv in _csv_paths(sources):
        summary_csv = summary_csv.resolve()
        with summary_csv.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            fields = set(reader.fieldnames or ())
        wide = {"app", "pct", *SYSTEMS}.issubset(fields)
        if wide:
            rows = [
                {
                    "app": row["app"],
                    "target_pct": row["pct"],
                    "system": system,
                    "throughput_gbps": row[system],
                }
                for row in rows
                for system in SYSTEMS
                if row.get(system, "").strip()
            ]
        else:
            rows = [row for row in rows if row["status"] == "ok"]
        for row in rows:
            if not wide:
                _validate_single_batch_summary_row(row, summary_csv)
            pct = int(row["target_pct"])
            app, system = row["app"], row["system"]
            wanted_config = preferred_configs.get((system, app))
            if wanted_config and row.get("configuration") != wanted_config:
                continue
            value = float(row["throughput_gbps"])
            key = (pct, app, system)
            values = collected.setdefault(pct, {}).setdefault(app, {})
            if system in values:
                wanted = preferred.get(system)
                previous = origins[key]
                if wanted is None:
                    if not math.isclose(values[system], value, rel_tol=0.0, abs_tol=0.0):
                        raise ValueError(
                            f"conflicting duplicate {key}: {previous}={values[system]} "
                            f"vs {summary_csv}={value}; choose --prefer-source"
                        )
                    continue
                if wanted == previous:
                    continue
                if wanted != summary_csv:
                    raise ValueError(
                        f"preferred source for {system} is {wanted}, but duplicate came "
                        f"from {previous} and {summary_csv}"
                    )
            values[system] = value
            origins[key] = summary_csv
    return collected


def complete_percentages(data: OverallData) -> list[int]:
    return [pct for pct, points in sorted(data.items())
            if all(app in points and all(system in points[app] for system in SYSTEMS)
                   for app in APP_ORDER)]


def missing_overall_points(data: OverallData, percentages: Iterable[int]) -> list[tuple[int, str, str]]:
    return [
        (pct, app, system)
        for pct in percentages
        for app in APP_ORDER
        for system in SYSTEMS
        if system not in data.get(pct, {}).get(app, {})
    ]


def apply_overall_fallbacks(data: OverallData,
                            fallbacks: Iterable[dict[str, object]]) -> None:
    """Apply configured plot-only substitutions while retaining raw failures."""
    for fallback in fallbacks:
        system = str(fallback["system"])
        app = str(fallback["app"])
        target_pct = int(fallback["target_pct"])
        source_pct = int(fallback["source_pct"])
        target = data.setdefault(target_pct, {}).setdefault(app, {})
        if system in target:
            continue
        try:
            target[system] = data[source_pct][app][system]
        except KeyError as error:
            raise RuntimeError(
                f"fallback source missing: {source_pct}/{app}/{system}"
            ) from error


def require_overall_coverage(data: OverallData, percentages: Iterable[int]) -> None:
    missing = missing_overall_points(data, percentages)
    if missing:
        preview = ", ".join(f"{pct}/{app}/{system}" for pct, app, system in missing[:12])
        suffix = " ..." if len(missing) > 12 else ""
        raise RuntimeError(f"missing {len(missing)} Overall points: {preview}{suffix}")


def write_overall_data(data: OverallData, output_dir: Path,
                       policy: str = "ae_current") -> list[str]:
    """Write a compact app-by-system CSV whose stem matches each figure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for pct in complete_percentages(data):
        name = f"multi_regex_overall_perf_{pct}pct_log2.csv"
        with (output_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("app", "pct", *SYSTEMS))
            writer.writeheader()
            for app in APP_ORDER:
                writer.writerow({
                    "app": app,
                    "pct": pct,
                    **{system: data[pct][app][system] for system in SYSTEMS},
                })
        outputs.append(name)
    return outputs


def _gmean(values: list[float]) -> float:
    valid = [value for value in values if value > 0 and math.isfinite(value)]
    return math.exp(sum(math.log(value) for value in valid) / len(valid)) if valid else float("nan")


def _log2_axis(
    values: Iterable[float],
    *,
    minimum: float = 0.25,
    upper_margin: float = 1.15,
    max_tick_intervals: int = 11,
) -> tuple[float, float, tuple[float, ...]]:
    """Derive log2 limits and readable power-of-two ticks from the data."""
    finite = [value for value in values if value > 0 and math.isfinite(value)]
    if not finite:
        return minimum, 1.0, (minimum, 0.5, 1.0)
    raw_lower_exp = math.floor(math.log2(minimum))
    raw_upper_exp = max(0, math.ceil(math.log2(max(finite) * upper_margin)))
    span = raw_upper_exp - raw_lower_exp
    stride = max(1, math.ceil(span / max_tick_intervals))
    lower_exp = raw_lower_exp
    upper_exp = math.ceil(raw_upper_exp / stride) * stride
    ticks = tuple(2.0 ** exponent
                  for exponent in range(lower_exp, upper_exp + 1, stride))
    return 2.0 ** lower_exp, 2.0 ** upper_exp, ticks


def _paper_value(system: str, app: str, pct: int, value: float | None,
                 policy: str = "submitted_figure") -> float | None:
    """Apply one named, source-documented paper compatibility policy."""
    if value is None:
        return None
    policies = artifact_config()["plot_policies"]
    if policy not in policies:
        raise KeyError(f"unknown plot policy: {policy}")
    selected = policies[policy]
    if system == "omnibit" and app == "Brill":
        value *= float(selected.get("omnibit_brill_scale_by_pct", {}).get(str(pct), 1.0))
    if system == "bitgen" and app == "Protomata":
        scale = float(selected.get("bitgen_protomata_scale_by_pct", {}).get(str(pct), 1.0))
        value /= scale
    return value


def plot_overall(data: OverallData, output_dir: Path,
                 policy: str = "ae_current") -> list[str]:
    """Plot an already-collected Overall dataset using the paper's style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for pct in PCTS:
        if pct not in complete_percentages(data):
            continue
        points = data.get(pct, {})
        if not points:
            continue
        apps = [app for app in APP_ORDER if app in points]
        normalized = {system: [] for system in SYSTEMS}
        for app in apps:
            baseline = points[app].get("icgrep")
            for system in SYSTEMS:
                value = _paper_value(system, app, pct, points[app].get(system), policy)
                normalized[system].append(value / baseline if value and baseline else float("nan"))
        labels = [APP_LABELS.get(app, app) for app in apps] + ["Gmean"]
        for system in SYSTEMS:
            normalized[system].append(_gmean(normalized[system]))

        y_min, y_max, ticks = _log2_axis(
            value for system in SYSTEMS for value in normalized[system]
        )

        width = .16
        gap = .6
        x = list(range(len(labels) - 1)) + [len(labels) - 1 + gap]
        fig, ax = plt.subplots(figsize=(12, 3.5))
        for index, (system, color, hatch) in enumerate(zip(SYSTEMS, COLORS, HATCHES)):
            bars = ax.bar([value + (index - 2) * width for value in x], normalized[system], width,
                          label=SYSTEM_LABELS[system], color=color, edgecolor="black",
                          linewidth=1.2, hatch=hatch)
            for bar_index, (bar, value) in enumerate(zip(bars, normalized[system])):
                is_gmean = bar_index == len(bars) - 1
                underflow = value < y_min
                overflow = value > y_max
                if not math.isfinite(value) or not (is_gmean or underflow or overflow):
                    continue
                y = y_min if underflow else (y_max if overflow else value * 1.1)
                ax.text(bar.get_x() + bar.get_width() / 2 + .02, y,
                        f"{value:.2f}", ha="center",
                        va="top" if overflow else "bottom", fontsize=12,
                        fontweight="bold", rotation=90)
        ax.set_yscale("log", base=2)
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks],
                      fontsize=20, fontweight="bold")
        ax.axhline(1, color="red", linestyle="--", linewidth=1)
        ax.set_ylabel("Throughput\nNormalized to icgrep", fontsize=18,
                      fontweight="bold", labelpad=15)
        ax.set_xticks(x, labels, fontsize=18, fontweight="bold")
        ax.set_xlim(x[0] - .75, x[-1] + .75)
        ax.yaxis.grid(True, color="gray", linestyle="--", linewidth=.5, alpha=.6)
        ax.axvline(x=x[-2] + .5 + gap / 2, color="gray", linestyle="--", linewidth=2)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        legend = ax.legend(ncol=5, loc="center", bbox_to_anchor=(.5, 1.05),
                           fontsize=16, frameon=False)
        for text in legend.get_texts():
            text.set_fontweight("bold")
        fig.tight_layout()
        name = f"multi_regex_overall_perf_{pct}pct_log2.pdf"
        fig.savefig(output_dir / name, format="pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)
        outputs.append(name)
    return outputs
