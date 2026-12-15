"""Execute and aggregate one paper Overall Performance point."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .native_baseline import (
    run_bitgen as run_bitgen_native,
    run_hyperscan as run_hyperscan_native,
    run_icgrep as run_icgrep_native,
    run_ngap as run_ngap_native,
)
from .config import artifact_config, runner_options, workload
from .process import run_capture


DETAIL_FIELDS = [
    "experiment", "system", "configuration", "app", "target_pct",
    "stage_pct", "input_bytes", "throughput_gbps", "time_seconds",
    "memory_gb", "match_count", "status", "error", "aggregation",
]

RESULT_FIELDS = [
    "system", "app", "target_pct", "input_bytes", "aggregation",
    "aggregate_throughput_gbps", "stage_pct", "stage_input_bytes",
    "throughput_gbps", "time_seconds", "memory_gb", "match_count", "status",
    "error",
]


def save_result_csv(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for stage in result["stages"]:
            writer.writerow({
                "system": result["system"], "app": result["app"],
                "target_pct": result["target_pct"],
                "input_bytes": result["input_bytes"],
                "aggregation": result["aggregation"],
                "aggregate_throughput_gbps": result["throughput_gbps"],
                "stage_pct": stage.get("stage_pct", ""),
                "stage_input_bytes": stage.get("input_bytes", result["input_bytes"]),
                "throughput_gbps": stage.get("throughput_gbps", ""),
                "time_seconds": stage.get("time_seconds", ""),
                "memory_gb": stage.get("memory_gb", ""),
                "match_count": stage.get("match_count", ""),
                "status": stage.get("status", ""),
                "error": stage.get("error", ""),
            })
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_result_csv(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty result CSV: {path}")
    first = rows[0]
    stages: list[dict] = []
    for row in rows:
        stage = {
            "stage_pct": int(row["stage_pct"]),
            "input_bytes": int(row["stage_input_bytes"]),
            "status": row["status"],
        }
        for key in ("throughput_gbps", "time_seconds", "memory_gb"):
            if row.get(key) not in (None, ""):
                stage[key] = float(row[key])
        if row.get("match_count") not in (None, ""):
            stage["match_count"] = row["match_count"]
        if row.get("error") not in (None, ""):
            stage["error"] = row["error"]
        stages.append(stage)
    return {
        "schema_version": 1, "system": first["system"], "app": first["app"],
        "target_pct": int(first["target_pct"]),
        "input_bytes": int(first["input_bytes"]),
        "aggregation": first["aggregation"],
        "throughput_gbps": float(first["aggregate_throughput_gbps"]),
        "stages": stages,
    }


def _write_one_row_csv(path: Path, row: dict, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_one_row_csv(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        raise RuntimeError(f"empty cache CSV: {path}")
    return row


def _detail_path() -> Path | None:
    value = os.environ.get("OMNIBIT_AE_DETAILS_CSV", "").strip()
    return Path(value) if value else None


def _upsert_detail(row: dict, path: Path | None = None) -> None:
    """Publish one stage immediately to the stable reviewer-facing CSV."""
    path = path or _detail_path()
    if path is None:
        return
    normalized = {field: row.get(field, "") for field in DETAIL_FIELDS}
    key_fields = (
        "experiment", "system", "configuration", "app", "target_pct",
        "stage_pct", "input_bytes",
    )
    key = tuple(str(normalized[field]) for field in key_fields)
    rows: list[dict[str, str]] = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames == DETAIL_FIELDS:
                rows = list(reader)
    replaced = False
    for index, existing in enumerate(rows):
        if tuple(str(existing.get(field, "")) for field in key_fields) == key:
            rows[index] = normalized
            replaced = True
            break
    if not replaced:
        rows.append(normalized)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _detail_row(
    system: str, app: str, target: int, input_bytes: int, stage: dict,
    aggregation: str,
) -> dict:
    return {
        "experiment": os.environ.get("OMNIBIT_AE_EXPERIMENT", ""),
        "system": system,
        "configuration": os.environ.get("OMNIBIT_AE_CONFIGURATION", "default"),
        "app": app,
        "target_pct": target,
        "stage_pct": stage.get("stage_pct", ""),
        "input_bytes": stage.get("input_bytes", input_bytes),
        "throughput_gbps": stage.get("throughput_gbps", ""),
        "time_seconds": stage.get("time_seconds", ""),
        "memory_gb": stage.get("memory_gb", ""),
        "match_count": stage.get("match_count", ""),
        "status": stage.get("status", ""),
        "error": stage.get("error", ""),
        "aggregation": aggregation,
    }


def _publish_stage(
    system: str, app: str, target: int, input_bytes: int, stage: dict,
    aggregation: str,
) -> None:
    _upsert_detail(_detail_row(system, app, target, input_bytes, stage, aggregation))


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _workload(name: str) -> dict:
    return workload(name)


def _shards() -> tuple[int, ...]:
    return tuple(artifact_config()["workloads"]["percent_shards"])


def _omnibit_flags(options: dict, app: str) -> list[str]:
    return list(options.get("flags_by_app", {}).get(app, options["flags"]))


def _selected_gpu_memory_mib() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip() or "0"
    proc = subprocess.run(
        ["nvidia-smi", "-i", visible, "--query-gpu=memory.total",
         "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True,
    )
    return int(float(proc.stdout.strip().splitlines()[0]))


def _omnibit_words(options: dict, item: dict, app: str, input_bytes: int,
                   configuration: str = "default", experiment: str = "single-batch") -> int:
    if experiment == "smoke":
        return max(1, input_bytes // int(options["bytes_per_word"]))
    if app == "Brill":
        explicit = {"x4": 1_250_000, "x5": 1_562_500,
                    "x9.3": 2_906_250, "x10": 3_125_000}
        if configuration in explicit:
            words = explicit[configuration]
            print(f"[OmniBit] Brill input selection: n={words} ({configuration})")
            return words
        policy_key = ("brill_cumulative_words_by_gpu_memory"
                      if experiment == "overall" else "brill_words_by_gpu_memory")
        policy = options[policy_key]
        memory_mib = _selected_gpu_memory_mib()
        key = ("at_or_above_threshold" if memory_mib >= int(policy["threshold_mib"])
               else "below_threshold")
        words = int(policy[key])
        print(f"[OmniBit] Brill input selection: gpu_memory={memory_mib} MiB, "
              f"n={words} ({key})")
        return words
    return int(item.get(
        "omnibit_words", max(1, input_bytes // int(options["bytes_per_word"]))
    ))


def _regex_path(item: dict, pct: int) -> Path:
    return (_root() / "baseline/BitGen/sampled_regexes" / item["bitgen_name"] /
            f'{item["sample_prefix"]}.{pct}pct')


def _pablo_path(item: dict, pct: int) -> Path:
    return (_root() / "data/omnibit/pablo" / item["omnibit_name"] /
            f"code_0_sample_{pct}_pct.pablo")


def _parse_omnibit(output: str) -> tuple[float, float | None, str]:
    values = re.findall(r"(?:GPU .*?throughput|Throughput):\s*([\d.]+)\s*GB/s", output, re.I)
    memory = re.findall(r"(?:Estimated GPU buffer memory|GPU .*?memory needed):\s*([\d.]+)\s*GB", output, re.I)
    count = re.findall(r"(?:Total matches in final output \(fused GPU\)|GPU total non-zero bits):\s*([\d.]+)", output)
    if not values:
        raise RuntimeError("OmniBit throughput missing")
    return float(values[-1]), (float(memory[-1]) if memory else None), (count[-1] if count else "")


def _prepare_omnibit_source(work: Path) -> Path:
    """Create a per-job build sandbox from the unmodified OmniBit sources."""
    source = _root() / "src/omnibit"
    sandbox = work / "source"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True, exist_ok=True)
    ignored = shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.so", "build", "build_*", "logs", "results",
    )
    for name in ("analysis", "backends", "codegen", "common", "frontend", "passes",
                 "runtime", "scheduler", "scripts", "utils"):
        shutil.copytree(source / name, sandbox / name, ignore=ignored, dirs_exist_ok=True)
    (sandbox / "logs").mkdir(exist_ok=True)
    (sandbox / "results").mkdir(exist_ok=True)
    return sandbox


def _run_omnibit(app: str, item: dict, pct: int, input_bytes: int, work: Path,
                 n_words_override: int | None = None,
                 flags_override: list[str] | None = None,
                 publish_stage: bool = True) -> tuple[float, float | None, str]:
    cached = work / "measurement.csv"
    cached_failure = work / "failure.csv"
    if cached.exists():
        row = _read_one_row_csv(cached)
        throughput = float(row["throughput_gbps"])
        memory = (float(row["memory_gb"]) if row.get("memory_gb") else None)
        count = row.get("match_count", "")
        print(f"[cache] omnibit/{app}/{pct}: {throughput} GB/s")
        if publish_stage:
            _publish_stage(
                "omnibit", app, pct, input_bytes,
                {"stage_pct": pct, "throughput_gbps": throughput,
                 "memory_gb": memory if memory is not None else "",
                 "match_count": count, "status": "ok"},
                "single-stage",
            )
        return throughput, memory, count
    if cached_failure.exists():
        failure = _read_one_row_csv(cached_failure)
        if failure.get("kind") == "gpu-oom":
            raise RuntimeError(f"omnibit/{app}/{pct} failed: cached GPU out of memory")
    # Keep the accepted-paper optimization flags in the shared experiment config.
    options = runner_options("overall")["omnibit"]
    n_words = (n_words_override if n_words_override is not None
               else _omnibit_words(options, item, app, input_bytes))
    source_root = _prepare_omnibit_source(work)
    cmd = [
        sys.executable, str(source_root / "scripts/run_omnibit.py"),
        "--ir", str(_pablo_path(item, pct)),
        "--basis_dir", str(_root() / "data/omnibit/basis" / item["omnibit_name"]),
        "--app", item["omnibit_name"], "--n", str(n_words),
        "--block_size", str(options["block_size"]),
        "--niters", str(options["niters"]),
        *(flags_override or _omnibit_flags(options, app)),
    ]
    env = os.environ.copy()
    # Do not resolve the conda Python symlink: it may point at the base
    # interpreter while its parent directory identifies the active env.
    python_prefix = Path(sys.executable).parent.parent
    env["PATH"] = f"{python_prefix / 'bin'}:{env.get('PATH', '')}"
    env["CONDA_PREFIX"] = str(python_prefix)
    proc = run_capture(cmd, cwd=source_root, env=env)
    work.mkdir(parents=True, exist_ok=True)
    (work / "command.json").write_text(json.dumps({"argv": cmd}, indent=2) + "\n")
    (work / "native.log").write_text(proc.stdout, encoding="utf-8", errors="replace")
    if proc.returncode:
        if "out of memory" in proc.stdout.lower():
            _write_one_row_csv(cached_failure, {"kind": "gpu-oom", "error": ""},
                               ["kind", "error"])
        raise RuntimeError(f"omnibit/{app}/{pct} failed; see {work / 'native.log'}")
    parsed = _parse_omnibit(proc.stdout)
    if publish_stage:
        _publish_stage(
            "omnibit", app, pct, n_words * int(options["bytes_per_word"]),
            {"stage_pct": pct, "throughput_gbps": parsed[0],
             "memory_gb": parsed[1], "match_count": parsed[2], "status": "ok"},
            "single-stage",
        )
    cached_failure.unlink(missing_ok=True)
    shutil.rmtree(source_root)
    _write_one_row_csv(
        cached,
        {"throughput_gbps": parsed[0], "memory_gb": parsed[1],
         "match_count": parsed[2]},
        ["throughput_gbps", "memory_gb", "match_count"],
    )
    return parsed


def _is_oom_error(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in (
        "out of memory", "cuda_error_out_of_memory", "cumemalloc failed",
        "failed to allocate", "memory allocation failed",
    ))


def _retry_omnibit_oom_stages_once(
    app: str, item: dict, target: int, actual_input_bytes: int, work: Path,
    rows: list[dict], n_words: int, flags: list[str], aggregation: str,
) -> list[dict]:
    """Retry each OOM once in a clean process with the identical configuration."""
    retried: list[dict] = []
    for original in rows:
        row = dict(original)
        if row.get("status") == "ok" or not _is_oom_error(str(row.get("error", ""))):
            retried.append(row)
            continue
        pct = int(row["stage_pct"])
        retry_work = work / "isolated-retry" / f"{pct}pct"
        try:
            throughput, memory, count = _run_omnibit(
                app, item, pct, actual_input_bytes, retry_work,
                n_words_override=n_words, flags_override=flags,
                publish_stage=False,
            )
        except RuntimeError:
            native_log = retry_work / "native.log"
            log = native_log.read_text(errors="replace") if native_log.exists() else ""
            if not _is_oom_error(log):
                raise
            row["error"] = "out of memory (confirmed in isolated retry)"
            print(f"[OmniBit][OOM] {app}/{pct}% confirmed OOM in isolated retry")
        else:
            row = {
                "stage_pct": pct,
                "input_bytes": actual_input_bytes,
                "throughput_gbps": throughput,
                "time_seconds": 0.1 / throughput,
                "memory_gb": memory,
                "match_count": count,
                "status": "ok",
            }
            print(f"[OmniBit][OOM] {app}/{pct}% recovered in an isolated process")
        _publish_stage("omnibit", app, target, actual_input_bytes, row, aggregation)
        retried.append(row)
    return retried


def _parse_omnibit_multi(output: str, stages: tuple[int, ...]) -> list[dict]:
    successes = {
        int(pct): {"stage_pct": int(pct), "throughput_gbps": float(value),
                   "time_seconds": float(elapsed), "memory_gb": float(memory),
                   "match_count": bits, "status": "ok"}
        for pct, value, elapsed, memory, bits in re.findall(
            r"\[MultiPct\]\s+(\d+)pct throughput:\s*([\d.]+)\s*GB/s,\s*"
            r"time=([\d.]+)\s*s,\s*mem_needed=([\d.]+)\s*GB,\s*nonzero_bits=(\d+)",
            output,
        )
    }
    failures = {
        int(pct): error.strip()
        for pct, error in re.findall(
            r"\[MultiPct\]\s+(\d+)pct failed,\s*throughput=N/A,\s*time=N/A,\s*"
            r"mem_needed=N/A,\s*error=(.*)", output
        )
    }
    rows = []
    for pct in stages:
        if pct in successes:
            rows.append(successes[pct])
        else:
            rows.append({"stage_pct": pct, "status": "failed",
                         "error": failures.get(pct, "stage result missing")})
    return rows


def _parse_omnibit_checkpoints(output: str) -> dict[int, float]:
    """Read the 30/60/100 summed-time checkpoints emitted by one 100% run."""
    checkpoints = {
        int(pct): float(value)
        for pct, value in re.findall(
            r"\[MultiPct\]\s+(30|60|100)pct overall throughput:\s*"
            r"([\d.]+)\s*GB/s,\s*success_runs=\d+",
            output,
        )
    }
    final = re.findall(
        r"\[MultiPct\]\s+overall throughput:\s*([\d.]+)\s*GB/s,\s*"
        r"success_runs=\d+",
        output,
    )
    if final:
        checkpoints.setdefault(100, float(final[-1]))
    return checkpoints


def _omnibit_stage_callback(
    app: str, target: int, input_bytes: int, aggregation: str,
):
    success_pattern = re.compile(
        r"\[MultiPct\]\s+(\d+)pct throughput:\s*([\d.]+)\s*GB/s,\s*"
        r"time=([\d.]+)\s*s,\s*mem_needed=([\d.]+)\s*GB,\s*"
        r"nonzero_bits=(\d+)"
    )
    failure_pattern = re.compile(
        r"\[MultiPct\]\s+(\d+)pct failed,\s*throughput=N/A,\s*time=N/A,\s*"
        r"mem_needed=N/A,\s*error=(.*)"
    )

    def callback(line: str) -> None:
        success = success_pattern.search(line)
        if success:
            pct, throughput, elapsed, memory, count = success.groups()
            _publish_stage(
                "omnibit", app, target, input_bytes,
                {"stage_pct": int(pct), "throughput_gbps": float(throughput),
                 "time_seconds": float(elapsed), "memory_gb": float(memory),
                 "match_count": count, "status": "ok"},
                aggregation,
            )
            return
        failure = failure_pattern.search(line)
        if failure:
            pct, error = failure.groups()
            _publish_stage(
                "omnibit", app, target, input_bytes,
                {"stage_pct": int(pct), "status": "failed", "error": error.strip()},
                aggregation,
            )

    return callback


def _omnibit_multi_command(source_root: Path, item: dict, app: str,
                           run_target: int, n_words: int, options: dict,
                           flags_override: list[str] | None = None) -> list[str]:
    """Build the command shared by single-batch and portability."""
    return [
        sys.executable, str(source_root / "scripts/run_omnibit.py"),
        f"--run_{run_target}pct", *(flags_override or _omnibit_flags(options, app)),
        "--n", str(n_words), "--ir", str(_pablo_path(item, 10)),
        "--basis_dir", str(_root() / "data/omnibit/basis" / item["omnibit_name"]),
        "--app", item["omnibit_name"],
    ]


def _reuse_omnibit_single_batch(app: str, target: int, work: Path,
                                source: Path) -> dict:
    """Replay ``run_multi_pct_modules`` aggregation from measured shards.

    The original runner records a failed shard, skips its time, and continues
    with later shards.  Each successful shard processes the same 0.1 GB input,
    so a cumulative checkpoint is ``0.1 / sum(0.1 / shard_throughput)``.
    """
    with source.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row.get("experiment") == "single_batch"
                and row.get("system") == "omnibit"
                and row.get("app") == app
                and int(row.get("stage_pct", 0)) <= target]
    rows.sort(key=lambda row: int(row["stage_pct"]))
    expected = list(range(10, target + 1, 10))
    actual = [int(row["stage_pct"]) for row in rows]
    if actual != expected:
        raise RuntimeError(
            f"single-batch OmniBit source lacks {app}/{target}% shards: "
            f"expected={expected}, actual={actual} ({source})"
        )
    input_sizes = {int(row["input_bytes"]) for row in rows}
    if len(input_sizes) != 1:
        raise RuntimeError(
            f"single-batch OmniBit source mixes input sizes for {app}: "
            f"{sorted(input_sizes)} ({source})"
        )
    input_bytes = input_sizes.pop()
    stages = []
    for row in rows:
        stage = {"stage_pct": int(row["stage_pct"]),
                 "input_bytes": input_bytes}
        if row.get("status") == "ok" and row.get("throughput_gbps"):
            throughput = float(row["throughput_gbps"])
            stage.update({
                "throughput_gbps": throughput,
                # Match PybindExecutor.run_multi_pct_modules exactly.  Its
                # data_volume_gb is fixed at 0.1, including Brill's reduced
                # physical input on 24 GB GPUs.
                "time_seconds": 0.1 / throughput,
                "status": "ok",
            })
            for key in ("memory_gb", "match_count"):
                if row.get(key) not in (None, ""):
                    stage[key] = (float(row[key]) if key == "memory_gb"
                                  else row[key])
        else:
            stage.update({
                "status": "failed",
                "error": row.get("error") or "single-batch shard failed",
            })
        stages.append(stage)
    successful = [stage for stage in stages if stage["status"] == "ok"]
    if not successful:
        raise RuntimeError(f"all OmniBit stages failed for {app}/{target}%")
    aggregation = "sequential-summed-time"
    throughput = 0.1 / sum(stage["time_seconds"] for stage in successful)
    for stage in stages:
        _publish_stage("omnibit", app, target, input_bytes, stage, aggregation)
    work.mkdir(parents=True, exist_ok=True)
    (work / "command.json").write_text(json.dumps({
        "mode": "reuse-single-batch",
        "source": str(source),
        "target_pct": target,
    }, indent=2) + "\n")
    return _save_result(
        "omnibit", app, target, input_bytes, throughput, stages, work,
        aggregation=aggregation,
    )


def _run_omnibit_multi(app: str, item: dict, target: int, input_bytes: int,
                       work: Path, configuration: str = "default",
                       experiment: str = "single-batch",
                       flags_override: list[str] | None = None) -> dict:
    result_path = work / f"result-{target}.csv"
    if result_path.exists():
        result = load_result_csv(result_path)
        for stage in result.get("stages", []):
            _publish_stage(
                "omnibit", app, target, int(result.get("input_bytes", input_bytes)),
                stage, str(result.get("aggregation", "")),
            )
        print(f"Throughput: {result['throughput_gbps']:.9g} GB/s")
        return result
    if experiment == "overall":
        source_value = os.environ.get("OMNIBIT_AE_SINGLE_BATCH_DETAILS", "").strip()
        if not source_value:
            raise RuntimeError(
                "multi-batch requires the matching single-batch details CSV; "
                "run ./docker/run.sh single-batch first"
            )
        source = Path(source_value)
        if not source.is_file():
            raise RuntimeError(f"single-batch details CSV not found: {source}")
        return _reuse_omnibit_single_batch(app, target, work, source)
    options = runner_options("overall")["omnibit"]
    n_words = _omnibit_words(
        options, item, app, input_bytes, configuration, experiment
    )
    actual_input_bytes = n_words * int(options["bytes_per_word"])
    # The original run_multi_pct producer launches each cumulative target
    # independently. Single-batch intentionally keeps one 100% launch because
    # it needs all ten independent shard timings for the 10% panel.
    cumulative = experiment == "overall"
    smoke = experiment == "smoke"
    run_target = target if cumulative or smoke else 100
    stages = _shards()[: run_target // 10]
    source_root = _prepare_omnibit_source(work)
    cmd = _omnibit_multi_command(
        source_root, item, app, run_target, n_words, options, flags_override
    )
    env = os.environ.copy()
    python_prefix = Path(sys.executable).parent.parent
    env["PATH"] = f"{python_prefix / 'bin'}:{env.get('PATH', '')}"
    env["CONDA_PREFIX"] = str(python_prefix)
    aggregation = ("independent-arithmetic-mean" if target == 10
                   else "sequential-summed-time")
    proc = run_capture(
        cmd, cwd=source_root, env=env,
        line_callback=_omnibit_stage_callback(
            app, target, actual_input_bytes, aggregation
        ),
    )
    work.mkdir(parents=True, exist_ok=True)
    (work / "command.json").write_text(json.dumps({"argv": cmd}, indent=2) + "\n")
    (work / "native.log").write_text(proc.stdout, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(f"omnibit/{app} failed; see {work / 'native.log'}")
    rows = _parse_omnibit_multi(proc.stdout, stages)
    for stage in rows:
        _publish_stage(
            "omnibit", app, target, actual_input_bytes, stage, aggregation
        )
    original_rows = rows
    successful = [row for row in original_rows if row["status"] == "ok"]
    if not successful:
        raise RuntimeError(f"all OmniBit stages failed for {app}")
    checkpoints = _parse_omnibit_checkpoints(proc.stdout)
    required = (set() if smoke else
                ({target} if cumulative and target > 10 else
                ({30, 60, 100} if not cumulative else set())))
    missing = sorted(required - checkpoints.keys())
    if missing:
        raise RuntimeError(f"OmniBit checkpoints missing for {app}: {missing}")
    for pct, reported in checkpoints.items():
        elapsed = sum(
            row["time_seconds"] for row in original_rows[: pct // 10]
            if row["status"] == "ok"
        )
        expected = 0.1 / elapsed if elapsed else float("nan")
        if not math.isclose(reported, expected, rel_tol=0.01, abs_tol=0.002):
            raise RuntimeError(
                f"OmniBit {app}/{pct} checkpoint mismatch: reported={reported}, "
                f"recomputed={expected}"
            )
    flags = list(flags_override or _omnibit_flags(options, app))
    rows = _retry_omnibit_oom_stages_once(
        app, item, target, actual_input_bytes, work, original_rows, n_words,
        flags, aggregation,
    )
    successful = [row for row in rows if row["status"] == "ok"]
    stage_mean = sum(row["throughput_gbps"] for row in successful) / len(successful)
    recomputed_checkpoints = {}
    for pct in checkpoints:
        elapsed = sum(
            row["time_seconds"] for row in rows[: pct // 10]
            if row["status"] == "ok"
        )
        if elapsed:
            recomputed_checkpoints[pct] = 0.1 / elapsed
    throughputs = {10: stage_mean, **recomputed_checkpoints}
    output_pcts = (target,) if cumulative or smoke else (10, 30, 60, 100)
    for pct in output_pcts:
        pct_rows = rows if pct == 10 else rows[: pct // 10]
        _save_result(
            "omnibit", app, pct, actual_input_bytes, throughputs[pct], pct_rows, work,
            aggregation=("independent-arithmetic-mean" if pct == 10
                         else "sequential-summed-time"),
            announce=False,
        )
    shutil.rmtree(source_root)
    result = load_result_csv(result_path)
    print(f"Throughput: {result['throughput_gbps']:.9g} GB/s")
    return result


NATIVE_RUNNERS = {
    "bitgen": run_bitgen_native,
    "hyperscan": run_hyperscan_native,
    "ngap": run_ngap_native,
}


def _run_native_cached(system: str, app: str, regex: Path, input_bytes: int,
                       work: Path, icgrep_time_mode: str = "runtime") -> float:
    cached = work / "measurement.csv"
    cached_failure = work / "failure.csv"
    if cached.exists():
        value = float(_read_one_row_csv(cached)["throughput_gbps"])
        print(f"[cache] {system}/{app}/{regex.name}: {value} GB/s")
        return value
    if cached_failure.exists():
        failure = _read_one_row_csv(cached_failure)
        if failure.get("kind") == "timeout":
            raise RuntimeError(failure["error"] + " (cached)")
    try:
        if system == "icgrep":
            value = run_icgrep_native(app, regex, input_bytes, work,
                                      icgrep_time_mode)
        else:
            value = NATIVE_RUNNERS[system](app, regex, input_bytes, work)
    except RuntimeError as exc:
        if "timed out" in str(exc).lower():
            work.mkdir(parents=True, exist_ok=True)
            _write_one_row_csv(
                cached_failure, {"kind": "timeout", "error": str(exc)},
                ["kind", "error"],
            )
        raise
    cached_failure.unlink(missing_ok=True)
    _write_one_row_csv(cached, {"throughput_gbps": value}, ["throughput_gbps"])
    return value


def _write_cumulative(item: dict, target: int, work: Path) -> Path:
    output = work / f"{item['sample_prefix']}.{target}pct.acc"
    lines: list[str] = []
    for pct in _shards()[: target // 10]:
        lines.extend(line.rstrip() for line in _regex_path(item, pct).read_text().splitlines() if line.strip())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def run_omnibit(app: str, target: int, input_bytes: int, work: Path,
                experiment: str = "single-batch", configuration: str = "default",
                flags_override: list[str] | None = None) -> dict:
    """Run and aggregate one OmniBit point for the Overall experiment."""
    item = _workload(app)
    if flags_override is None and configuration == "base":
        flags_override = ["--prof_reshed_fuse"]
    return _run_omnibit_multi(
        app, item, target, input_bytes, work, configuration, experiment,
        flags_override,
    )


def _run_native_overall(system: str, app: str, target: int, input_bytes: int,
                        work: Path, experiment: str,
                        icgrep_time_mode: str = "runtime") -> dict:
    item = _workload(app)
    shards = _shards()
    stages = ((10,) if experiment == "smoke" else
              (shards if target == 10 else shards[: target // 10]))
    rows = []
    independent = target == 10 and (
        experiment in {"smoke", "single-batch"} or system != "ngap"
    )
    if independent:
        for pct in stages:
            try:
                args = (system, app, _regex_path(item, pct), input_bytes,
                        work / f"stage-{pct}")
                value = (_run_native_cached(*args, icgrep_time_mode)
                         if system == "icgrep" else _run_native_cached(*args))
                stage = {"stage_pct": pct, "throughput_gbps": value, "status": "ok"}
                rows.append(stage)
            except RuntimeError as exc:
                print(f"[skip] {system}/{app}/{pct}: {exc}", file=sys.stderr)
                stage = {"stage_pct": pct, "status": "failed", "error": str(exc)}
                rows.append(stage)
            _publish_stage(
                system, app, target, input_bytes, stage,
                "independent-arithmetic-mean",
            )
        successful = [row for row in rows if row["status"] == "ok"]
        if not successful:
            raise RuntimeError(f"all {system} stages failed for {app}")
        # The accepted BitGen Protomata CSV retains its three non-terminating
        # 100 MB shards as numeric zero rows, and the paper plot includes them
        # in the ten-row mean. Preserve that exact treatment only for runtime
        # timeouts; configuration/compile failures remain excluded and visible.
        timed_out = [
            row for row in rows
            if system == "bitgen" and row["status"] != "ok"
            and "timed out" in row.get("error", "").lower()
        ]
        denominator = len(successful) + len(timed_out)
        throughput = sum(row["throughput_gbps"] for row in successful) / denominator
    else:
        regex = _write_cumulative(item, target, work / "inputs")
        args = (system, app, regex, input_bytes, work / f"cumulative-{target}")
        throughput = (_run_native_cached(*args, icgrep_time_mode)
                      if system == "icgrep" else _run_native_cached(*args))
        stage = {"stage_pct": target, "throughput_gbps": throughput, "status": "ok"}
        rows.append(stage)
        _publish_stage(
            system, app, target, input_bytes, stage, "single-cumulative-ruleset"
        )
    return _save_result(
        system, app, target, input_bytes, throughput, rows, work,
        aggregation=("independent-arithmetic-mean" if independent
                     else "single-cumulative-ruleset"),
    )


def run_bitgen(app: str, target: int, input_bytes: int, work: Path,
               experiment: str = "single-batch") -> dict:
    """Run and aggregate one BitGen point for the Overall experiment."""
    return _run_native_overall("bitgen", app, target, input_bytes, work, experiment)


def run_icgrep(app: str, target: int, input_bytes: int, work: Path,
               experiment: str = "single-batch",
               time_mode: str = "runtime") -> dict:
    """Run and aggregate one icgrep point for the Overall experiment."""
    return _run_native_overall("icgrep", app, target, input_bytes, work, experiment,
                               time_mode)


def run_hyperscan(app: str, target: int, input_bytes: int, work: Path,
                  experiment: str = "single-batch") -> dict:
    """Run and aggregate one Hyperscan point for the Overall experiment."""
    return _run_native_overall("hyperscan", app, target, input_bytes, work, experiment)


def run_ngap(app: str, target: int, input_bytes: int, work: Path,
             experiment: str = "single-batch") -> dict:
    """Run and aggregate one ngAP point for the Overall experiment."""
    return _run_native_overall("ngap", app, target, input_bytes, work, experiment)


def _save_result(system: str, app: str, target: int, input_bytes: int,
                 throughput: float, rows: list[dict], work: Path,
                 aggregation: str | None = None, announce: bool = True) -> dict:
    if not math.isfinite(throughput) or throughput <= 0:
        raise RuntimeError(f"invalid aggregate throughput: {throughput}")
    result = {"schema_version": 1, "system": system, "app": app,
              "target_pct": target, "input_bytes": input_bytes,
              "aggregation": aggregation or ("independent-arithmetic-mean" if target == 10
                                                else "sequential-summed-time"),
              "throughput_gbps": throughput, "stages": rows}
    work.mkdir(parents=True, exist_ok=True)
    save_result_csv(work / f"result-{target}.csv", result)
    if announce:
        print(f"Throughput: {throughput:.9g} GB/s")
    return result


RUNNERS = {
    "omnibit": run_omnibit,
    "bitgen": run_bitgen,
    "icgrep": run_icgrep,
    "hyperscan": run_hyperscan,
    "ngap": run_ngap,
}


def run(system: str, app: str, target: int, input_bytes: int, work: Path,
        experiment: str = "single-batch", configuration: str = "default") -> dict:
    """Dispatch through an explicit, experiment-specific system function."""
    if system == "omnibit":
        return run_omnibit(app, target, input_bytes, work, experiment, configuration)
    if system == "icgrep":
        mode = configuration if configuration in {"runtime", "compile"} else "runtime"
        return run_icgrep(app, target, input_bytes, work, experiment, mode)
    return RUNNERS[system](app, target, input_bytes, work, experiment)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=("omnibit", "bitgen", "icgrep", "hyperscan", "ngap"), required=True)
    parser.add_argument("--experiment", choices=("smoke", "overall", "single-batch"),
                        default="single-batch")
    parser.add_argument("--app", required=True)
    parser.add_argument("--target-pct", type=int, choices=(10, 30, 60, 100), required=True)
    parser.add_argument("--configuration", default="default")
    parser.add_argument("--input-bytes", type=int, default=100_000_000)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.system, args.app, args.target_pct, args.input_bytes, args.work_dir,
        args.experiment, args.configuration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
