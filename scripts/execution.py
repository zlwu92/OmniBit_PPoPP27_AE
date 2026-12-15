"""Small, auditable execution layer for paper experiments."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Iterable

from .config import artifact_config, workload
from .jobs import Job, expand_experiment
from .overall_runner import DETAIL_FIELDS, _upsert_detail, load_result_csv
from plots.framework import (APP_ORDER, SYSTEMS, apply_overall_fallbacks,
                             collect_overall, plot_overall,
                             require_overall_coverage, write_overall_data)
from .ui import ProgressDisplay


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _gpu_record(gpu: str) -> dict:
    proc = subprocess.run(
        ["nvidia-smi", "-i", gpu, "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv,noheader"],
        text=True, capture_output=True, check=True,
    )
    fields = [x.strip() for x in proc.stdout.strip().split(",")]
    return dict(zip(("index", "name", "uuid", "memory", "driver"), fields))


def _revision() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root(), text=True,
        capture_output=True, check=False,
    ).stdout.strip() or "nogit"


def _run_id(target: str, result_suffix: str = "") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = re.sub(r"[^A-Za-z0-9_.-]+", "-", result_suffix).strip("-._")
    return f"{stamp}-{target}-{_revision()}" + (f"-{suffix}" if suffix else "")


def _summary_name(target: str, result_suffix: str = "") -> str:
    suffix = re.sub(r"[^A-Za-z0-9_.-]+", "-", result_suffix).strip("-._")
    return (suffix or "results") + ".csv"


def _publish_csv(source: Path, destination: Path) -> None:
    """Atomically refresh a stable reviewer-facing CSV during execution."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _result_csv_path(job: Job, run_dir: Path) -> Path | None:
    if job.experiment == "portability":
        return run_dir / "work" / "portability" / job.app / "result-100.csv"
    if job.experiment == "portability-submitted":
        return (run_dir / "work" / "portability-submitted" / job.app /
                job.configuration / "result-100.csv")
    if job.experiment in {"smoke", "overall", "single_batch"}:
        work_name = (job.app if job.configuration == "default"
                     else f"{job.app}-{job.configuration}")
        return (run_dir / "work" / "overall" / job.system / work_name /
                f"result-{job.target_pct}.csv")
    return None


def _result_csv_path_from_row(row: dict[str, str], run_dir: Path) -> Path | None:
    """Resolve cached results for a completed job absent from a filtered resume."""
    experiment = row.get("experiment", "")
    app = row.get("app", "")
    configuration = row.get("configuration", "default")
    target_pct = row.get("target_pct", "")
    if experiment == "portability":
        return run_dir / "work" / "portability" / app / "result-100.csv"
    if experiment == "portability-submitted":
        return (run_dir / "work" / "portability-submitted" / app /
                configuration / "result-100.csv")
    if experiment in {"smoke", "overall", "single_batch"}:
        work_name = app if configuration == "default" else f"{app}-{configuration}"
        return (run_dir / "work" / "overall" / row.get("system", "") /
                work_name / f"result-{target_pct}.csv")
    return None


def _publish_cached_details(job: Job, run_dir: Path, details_path: Path) -> None:
    result_path = _result_csv_path(job, run_dir)
    if result_path is None or not result_path.exists():
        return
    result = load_result_csv(result_path)
    input_bytes = int(result.get("input_bytes", job.input_bytes))
    aggregation = str(result.get("aggregation", ""))
    for stage in result.get("stages", []):
        _upsert_detail({
            "experiment": job.experiment,
            "system": job.system,
            "configuration": job.configuration,
            "app": job.app,
            "target_pct": job.target_pct,
            "stage_pct": stage.get("stage_pct", ""),
            "input_bytes": stage.get("input_bytes", input_bytes),
            "throughput_gbps": stage.get("throughput_gbps", ""),
            "time_seconds": stage.get("time_seconds", ""),
            "memory_gb": stage.get("memory_gb", ""),
            "match_count": stage.get("match_count", ""),
            "status": stage.get("status", ""),
            "error": stage.get("error", ""),
            "aggregation": aggregation,
        }, path=details_path)


def _command(job: Job, run_dir: Path) -> list[str]:
    root = repo_root()
    item = workload(job.app)
    bitgen = root / "baseline" / "BitGen"
    if job.experiment in {"smoke", "overall", "single_batch"}:
        work_name = (job.app if job.configuration == "default"
                     else f"{job.app}-{job.configuration}")
        experiment = job.experiment.replace("_", "-")
        return [
            sys.executable, "-m", "scripts.overall_runner",
            "--system", job.system, "--app", job.app,
            "--experiment", experiment,
            "--target-pct", str(job.target_pct),
            "--configuration", job.configuration,
            "--input-bytes", str(job.input_bytes),
            "--work-dir", str(run_dir / "work" / "overall" / job.system / work_name),
        ]
    if job.experiment == "breakdown":
        return [
            sys.executable, "-m", "scripts.breakdown_runner",
            "--app", job.app,
            "--configuration", job.configuration,
            "--work-dir", str(run_dir / "work" / "breakdown" / job.app /
                              job.configuration),
        ]
    if job.experiment in {"sensitivity", "scalability"}:
        cmd = [
            sys.executable, "-m", "scripts.parameter_runner",
            "--experiment", job.experiment,
            "--app", job.app,
            "--input-bytes", str(job.input_bytes),
            "--parameter", job.parameter,
            "--parameter-value", str(job.parameter_value),
            "--work-dir", str(run_dir / "work" / job.experiment / job.app),
        ]
        if job.experiment == "scalability":
            cmd += [
                "--source-work-dir",
                str(run_dir / "work" / "scalability" / "shared"),
            ]
        return cmd
    if job.experiment == "portability":
        return [
            sys.executable, "-m", "scripts.portability_runner",
            "--app", job.app,
            "--input-bytes", str(job.input_bytes),
            "--work-dir", str(run_dir / "work" / "portability" / job.app),
        ]
    if job.experiment == "portability-submitted":
        return [
            sys.executable, "-m", "scripts.portability_submitted_runner",
            "--app", job.app,
            "--configuration", job.configuration,
            "--work-dir", str(run_dir / "work" / "portability-submitted" /
                              job.app / job.configuration),
        ]
    if job.system == "bitgen":
        suffix = f'{job.target_pct}pct' + (".acc" if job.target_pct in (10, 30, 60, 100) else "")
        regex = bitgen / "sampled_regexes" / item["bitgen_name"] / f'{item["sample_prefix"]}.{suffix}'
        if job.target_pct == 10 and not regex.exists():
            regex = regex.with_name(regex.name.removesuffix(".acc"))
        source = bitgen / "configs" / "exec" / "exec_tune_best_arpg_1input.yaml"
        # Brill parameters are the accepted-deadline values from the matching
        # per-app stanza in exec_tune_best_arpg_1input.yaml.
        if job.app != "Brill":
            raise NotImplementedError("first executable overall point is Brill 10%")
        return [
            sys.executable, str(bitgen / "scripts" / "run_bitgen.py"),
            "-f", str(regex), "-i", str(bitgen / "datasets" / item["input"]),
            "--input-size", str(job.input_bytes), "--repeat-input", "1", "--multi-input", "1",
            "--split-input", "1", "--regex_num_from_file", "-1", "--parallel_compile_parabix", "1",
            "--parallel_compile_cuda_lto", "0", "--warmup_iters", "1", "--exec_iters", "1",
            "--backend", "cuda", "--app", "Brill", "--parallel_compile_cuda", "1",
            "--regex_group_number", "512", "--cuda-register-num", "64", "--cuda_block_size", "256",
            "--pass-cc-advanced", "1", "--pass-cc-advanced-max", "16", "--pass-short-circuit", "1",
            "--pass-short-circuit-interval", "4", "--pass-short-circuit-syncpoint", "1",
            "--pass-graph-break", "-1", "--check", "0",
        ]
    if job.system == "omnibit":
        if job.app != "Brill":
            raise NotImplementedError("first executable overall workload is Brill")
        ir = root / "data" / "omnibit" / "pablo" / item["omnibit_name"] / f"code_0_sample_{job.target_pct}_pct_acc.pablo"
        if job.target_pct == 10 and not ir.exists():
            ir = ir.with_name("code_0_sample_10_pct.pablo")
        # The accepted 3090 script used 9.3 * 312500 words for Brill.
        n_words = 2_906_250 if job.input_bytes == 100_000_000 else max(1, job.input_bytes // 32)
        cmd = [
            sys.executable, str(root / "src/omnibit/scripts/run_omnibit.py"),
            "--ir", str(ir),
            "--basis_dir", str(root / "data" / "omnibit" / "basis" / item["omnibit_name"]),
            "--app", item["omnibit_name"], "--n", str(n_words),
            "--block_size", "128", "--niters", "1",
        ]
        if job.configuration == "base":
            cmd.append("--prof_reshed_fuse")
        else:
            cmd += ["--use_interleaved_rewrite_pass", "--use_rebalance", "--use_adaptive_cc_store", "--cc_adaptive_mode", "None"]
        return cmd
    raise NotImplementedError(f"adapter not yet enabled for {job.system}")


def _parse(output: str) -> tuple[str, str, str]:
    exact = re.findall(r"^Throughput:\s*([\d.]+)\s*(GB/s|MB/s)", output, re.I | re.M)
    throughput = exact or re.findall(
        r"(?:GPU .*?throughput|throughput)[:=]\s*([\d.]+)\s*(GB/s|MB/s)", output, re.I
    )
    actual_memory = re.findall(r"^Total GPU memory used:\s*([\d.]+)\s*GB", output, re.I | re.M)
    memory = (actual_memory[-1] if actual_memory else None)
    if memory is None:
        match = re.search(r"(?:Estimated GPU buffer memory|GPU .*?memory needed):\s*([\d.]+)\s*GB", output, re.I)
        memory = match.group(1) if match else None
    count = re.search(r"(?:Total matches in final output \(fused GPU\)|GPU total non-zero bits|Total count ref)[:=]\s*([\d.]+)", output, re.I)
    return (
        (f"{float(throughput[-1][0]) / 1000.0:.9g}" if throughput and throughput[-1][1].lower() == "mb/s" else throughput[-1][0]) if throughput else "",
        memory or "",
        count.group(1) if count else "",
    )


def _is_expected_failure(job: Job) -> bool:
    """Return true only for a failure explicitly frozen in experiment config."""
    spec = artifact_config()["experiments"].get(job.experiment, {})
    fields = ("system", "app", "target_pct", "input_bytes", "configuration",
              "parameter", "parameter_value")
    return any(
        all(rule.get(field) == getattr(job, field)
            for field in fields if field in rule)
        for rule in spec.get("expected_failures", [])
    )


def _plot(summary_path: Path, output_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with summary_path.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["status"] == "ok"]
    if not rows:
        raise RuntimeError(f"no successful rows to plot: {summary_path}")
    labels = [f'{row["system"]}\n{row["configuration"]}' for row in rows]
    values = [float(row["throughput_gbps"]) for row in rows]
    fig, ax = plt.subplots(figsize=(max(4.5, len(rows) * 1.35), 3.2))
    bars = ax.bar(labels, values, color=["#09bce5" if r["system"] == "omnibit" else "#f28e2b" for r in rows])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylabel("Throughput (GB/s)")
    ax.set_title(f'{rows[0]["app"]}, cumulative {rows[0]["target_pct"]}%')
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def execute(target: str, gpu: str, jobs: Iterable[Job], result_suffix: str = "",
            resume: Path | None = None, verbose: bool = False) -> Path:
    root = repo_root()
    jobs = list(jobs)
    progress = ProgressDisplay(target, len(jobs), enabled=not verbose)
    matrix_name = "single_batch" if target == "single-batch" else target
    single_target = matrix_name == "single_batch"
    expected_jobs = expand_experiment(artifact_config(), matrix_name, gpu)
    full_matrix = ({job.job_id for job in jobs} ==
                   {job.job_id for job in expected_jobs})
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    experiment_dir = target.replace("-", "_")
    run_dir = (resume.resolve() if resume else
               root / "build" / "ae_runs" / _run_id(target, result_suffix))
    run_dir.mkdir(parents=True, exist_ok=True)
    run_lock = (run_dir / ".run.lock").open("w")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"another AE process is already using {run_dir}") from error
    figure_dir = root / "figures" / experiment_dir
    result_dir = root / "results" / experiment_dir
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    # The artifact source may be mounted read-only for reviewers.  Keep the
    # generated validation report beside the experiment results rather than
    # modifying the repository's reference report under docs/.
    report_path = result_dir / "VALIDATION_REPORT.md"
    reference_report = root / "docs" / "VALIDATION_REPORT.md"
    if not report_path.exists() and reference_report.is_file():
        shutil.copyfile(reference_report, report_path)
    elif not report_path.exists():
        report_path.write_text("# Validation Report\n\n", encoding="utf-8")
    gpu_info = _gpu_record(gpu)
    cuda_module_loading = "LAZY"
    manifest_path = run_dir / "manifest.json"
    prior_validation: dict = {}
    if resume:
        if not manifest_path.exists():
            raise ValueError(f"resume directory has no manifest: {run_dir}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("target") != target:
            raise ValueError(
                f"resume target mismatch: {manifest.get('target')} != {target}"
            )
        manifest.setdefault("resumes", []).append({
            "utc": started_at.isoformat(), "revision": _revision(), "gpu_request": gpu,
        })
        validation_path = run_dir / "validation.json"
        if validation_path.exists():
            prior_validation = json.loads(validation_path.read_text())
    else:
        manifest = {
            "schema_version": 1, "target": target, "created_utc": started_at.isoformat(),
            "gpu_request": gpu, "gpu": gpu_info, "revision": _revision(),
            "result_suffix": result_suffix,
        }
    manifest["cuda_module_loading"] = cuda_module_loading
    single_batch_details: Path | None = None
    if target == "overall":
        single_summary = (root / "results" / "single_batch" /
                          _summary_name("single_batch", result_suffix))
        single_batch_details = single_summary.with_name(
            single_summary.stem + "-details.csv"
        )
        if not single_batch_details.is_file():
            raise RuntimeError(
                "multi-batch reuses OmniBit shard timings from single-batch; "
                f"missing {single_batch_details}. Run single-batch first with the "
                "same --result-suffix."
            )
        manifest["single_batch_details"] = str(single_batch_details.relative_to(root))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    env_lines = [f"{key}={os.environ.get(key, '')}" for key in ("CONDA_DEFAULT_ENV", "CUDA_HOME", "PATH", "PYTHONPATH")]
    env_lines.append(f"CUDA_MODULE_LOADING={cuda_module_loading}")
    (run_dir / "environment.txt").write_text("\n".join(env_lines) + "\n")
    # Numeric outputs and rendered figures have deliberately separate roots.
    # Stable CSVs are created immediately and atomically refreshed after each
    # completed job/stage. Interrupted runs remain resumable through the same
    # CSV-backed run state.
    summary_path = result_dir / _summary_name(target, result_suffix)
    details_path = summary_path.with_name(summary_path.stem + "-details.csv")
    run_summary = run_dir / "run-summary.csv"
    header = ["job_id", "experiment", "system", "configuration", "app", "target_pct",
              "input_bytes", "throughput_gbps", "memory_gb", "match_count",
              "parameter", "parameter_value",
              "successful_stages", "failed_stages", "status", "raw_log", "command"]
    prior_rows: dict[str, dict[str, str]] = {}
    if resume and run_summary.exists():
        with run_summary.open(newline="", encoding="utf-8") as handle:
            prior_rows = {row["job_id"]: row for row in csv.DictReader(handle)
                          if row.get("status") == "ok"}
        for row in prior_rows.values():
            result_path = _result_csv_path_from_row(row, run_dir)
            if result_path is not None and result_path.exists():
                result = load_result_csv(result_path)
                successful = [stage for stage in result["stages"]
                              if stage["status"] == "ok"]
                row["input_bytes"] = str(result["input_bytes"])
                row["throughput_gbps"] = f'{result["throughput_gbps"]:.9f}'
                row["successful_stages"] = ";".join(
                    str(stage["stage_pct"]) for stage in successful
                )
                row["failed_stages"] = ";".join(
                    str(stage["stage_pct"]) for stage in result["stages"]
                    if stage["status"] != "ok"
                )
                memories = [float(stage["memory_gb"]) for stage in successful
                            if stage.get("memory_gb") not in (None, "")]
                if memories:
                    row["memory_gb"] = f"{max(memories):.9g}"
                if successful and successful[-1].get("match_count") not in (None, ""):
                    row["match_count"] = str(successful[-1]["match_count"])
            else:
                raw = run_dir / row["raw_log"]
                if raw.is_file():
                    throughput, memory, count = _parse(
                        raw.read_text(encoding="utf-8", errors="replace")
                    )
                    if throughput:
                        row["throughput_gbps"] = throughput
                    if memory:
                        row["memory_gb"] = memory
                    if count:
                        row["match_count"] = count
    if not resume or not details_path.exists():
        with details_path.open("w", newline="", encoding="utf-8") as handle:
            detail_writer = csv.DictWriter(handle, fieldnames=DETAIL_FIELDS)
            detail_writer.writeheader()
            handle.flush()
            os.fsync(handle.fileno())
    failed_jobs: list[str] = []
    command_mode = "a" if resume else "w"
    with run_summary.open("w", newline="", encoding="utf-8") as sf, \
            (run_dir / "commands.jsonl").open(command_mode, encoding="utf-8") as cf:
        writer = csv.DictWriter(sf, fieldnames=header)
        writer.writeheader()
        for row in prior_rows.values():
            writer.writerow(row)
        sf.flush()
        _publish_csv(run_summary, summary_path)
        for job in jobs:
            if job.job_id in prior_rows:
                if verbose:
                    print(f"[resume] skip completed job {job.job_id}", flush=True)
                _publish_cached_details(job, run_dir, details_path)
                progress.start_job(job.job_id)
                progress.finish_job(True)
                continue
            progress.start_job(job.job_id)
            cmd = _command(job, run_dir)
            record = {"job": asdict(job), "argv": cmd}
            cf.write(json.dumps(record, sort_keys=True) + "\n"); cf.flush()
            raw = run_dir / "raw" / job.system / job.app / f"{job.job_id}.log"
            raw.parent.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["CUDA_MODULE_LOADING"] = cuda_module_loading
            bitgen_root = (root / "baseline" / "BitGen").resolve()
            env["BITGEN_ROOT"] = str(bitgen_root)
            env["PATH"] = ":".join(map(str, (
                bitgen_root / "parabix-devel/build",
                bitgen_root / "hscompile/build",
                bitgen_root / "hyperscan/build/bin",
                bitgen_root / "ngAP/code/build/bin",
                bitgen_root / "VASim",
            ))) + ":" + env.get("PATH", "")
            env["PYTHONPATH"] = (
                f'{root}:{root / "src"}:{root / "src" / "omnibit"}:'
                f'{bitgen_root}:{bitgen_root / "scripts"}'
                + (f':{env["PYTHONPATH"]}' if env.get("PYTHONPATH") else "")
            )
            if verbose:
                print(f"[{job.job_id}] {shlex.join(cmd)}", flush=True)
            job_cwd = root
            env["PYTHONUNBUFFERED"] = "1"
            env["OMNIBIT_AE_LIVE"] = "1"
            env["OMNIBIT_AE_DETAILS_CSV"] = str(details_path)
            env["OMNIBIT_AE_EXPERIMENT"] = job.experiment
            env["OMNIBIT_AE_CONFIGURATION"] = job.configuration
            if single_batch_details is not None:
                env["OMNIBIT_AE_SINGLE_BATCH_DETAILS"] = str(single_batch_details)
            proc = subprocess.Popen(
                cmd, cwd=job_cwd, env=env, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=1,
            )
            output: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                output.append(line)
                if verbose:
                    print(line, end="", flush=True)
                else:
                    progress.feed(line)
            proc.stdout.close()
            returncode = proc.wait()
            stdout = "".join(output)
            raw.write_text(stdout, encoding="utf-8", errors="replace")
            throughput, memory, count = _parse(stdout)
            status = "ok" if returncode == 0 and throughput else (f"process-failed:{returncode}" if returncode else "parse-failed")
            actual_input_bytes = job.input_bytes
            successful_stages = ""
            failed_stages = ""
            if job.experiment in {"smoke", "overall", "single_batch", "portability",
                                  "portability-submitted"}:
                result_csv = _result_csv_path(job, run_dir)
                if result_csv is not None and result_csv.exists():
                    result = load_result_csv(result_csv)
                    actual_input_bytes = int(result["input_bytes"])
                    successful = [stage for stage in result["stages"]
                                  if stage["status"] == "ok"]
                    if successful:
                        memories = [float(stage["memory_gb"]) for stage in successful
                                    if stage.get("memory_gb") not in (None, "")]
                        if memories:
                            memory = max(memories)
                        count = str(successful[-1].get("match_count", count))
                    successful_stages = ";".join(
                        str(row["stage_pct"]) for row in result["stages"]
                        if row["status"] == "ok"
                    )
                    failed_stages = ";".join(
                        str(row["stage_pct"]) for row in result["stages"]
                        if row["status"] != "ok"
                    )
            result_row = {
                "job_id": job.job_id, "experiment": job.experiment, "system": job.system,
                "configuration": job.configuration, "app": job.app, "target_pct": job.target_pct,
                "input_bytes": actual_input_bytes, "throughput_gbps": throughput, "memory_gb": memory,
                "match_count": count, "successful_stages": successful_stages,
                "parameter": job.parameter, "parameter_value": job.parameter_value,
                "failed_stages": failed_stages, "status": status, "raw_log": raw.relative_to(run_dir),
                "command": shlex.join(cmd),
            }
            writer.writerow(result_row)
            sf.flush()
            os.fsync(sf.fileno())
            _publish_csv(run_summary, summary_path)
            if status != "ok":
                failed_jobs.append(job.job_id)
                print(f"[failed] job {job.job_id} ({status}); see {raw}", file=sys.stderr)
            progress.finish_job(status == "ok")
    progress.activity("Collecting results", .92)
    with run_summary.open(encoding="utf-8") as handle:
        completed = sum(1 for _ in handle) - 1
    _publish_csv(run_summary, summary_path)
    # Match counts are checked independently from throughput validation.  A
    # mismatch is useful evidence for the reviewer, but must not hide the
    # completed performance result or abort figure generation.
    match_count_check = None
    if target in {"single-batch", "overall"} and full_matrix:
        match_count_check = result_dir / f"{summary_path.stem}-match-counts.csv"
        subprocess.run([
            sys.executable, "-m", "scripts.check_match_counts",
            "--summary", str(summary_path), "--output", str(match_count_check),
        ], cwd=root, check=True)
    portability_stages: Path | None = None
    published_stage_rows: list[dict[str, object]] = []
    if target in {"portability", "portability-submitted"}:
        portability_stages = summary_path.with_name(summary_path.stem + "-stages.csv")
        with portability_stages.open("w", newline="", encoding="utf-8") as handle:
            stage_writer = csv.DictWriter(handle, fieldnames=[
                "app", "configuration", "stage_pct", "input_bytes", "throughput_gbps",
                "memory_gb", "match_count", "status",
            ])
            stage_writer.writeheader()
            for job in jobs:
                if target == "portability":
                    result_csv = (run_dir / "work" / "portability" / job.app
                                  / "result-100.csv")
                else:
                    result_csv = (run_dir / "work" / "portability-submitted" /
                                  job.app / job.configuration / "result-100.csv")
                if not result_csv.exists():
                    continue
                result = load_result_csv(result_csv)
                for stage in result["stages"]:
                    row = {
                        "app": job.app,
                        "configuration": job.configuration,
                        "stage_pct": stage["stage_pct"],
                        "input_bytes": stage.get("input_bytes", result["input_bytes"]),
                        "throughput_gbps": stage.get("throughput_gbps", ""),
                        "memory_gb": stage.get("memory_gb", ""),
                        "match_count": stage.get("match_count", ""),
                        "status": stage["status"],
                    }
                    stage_writer.writerow(row)
                    published_stage_rows.append(row)
        if target == "portability-submitted":
            selected_path = summary_path.with_name(summary_path.stem + "-selected-stages.csv")
            decision_path = summary_path.with_name(summary_path.stem + "-selection.csv")
            selected_rows: list[dict[str, object]] = []
            decisions: list[dict[str, object]] = []
            for app in APP_ORDER:
                candidates: list[tuple[int, float, str, list[dict[str, object]]]] = []
                configurations = sorted({str(row["configuration"])
                                         for row in published_stage_rows
                                         if row["app"] == app})
                for configuration in configurations:
                    rows = [row for row in published_stage_rows
                            if row["app"] == app and row["configuration"] == configuration]
                    values = [float(row["throughput_gbps"]) for row in rows
                              if row["status"] == "ok" and row["throughput_gbps"] != ""]
                    candidates.append((len(values), sum(values) / len(values) if values else 0.0,
                                       configuration, rows))
                if not candidates:
                    continue
                success_count, mean, configuration, rows = max(candidates)
                selected_rows.extend(rows)
                decisions.append({"app": app, "selected_configuration": configuration,
                                  "successful_stages": success_count,
                                  "mean_throughput_gbps": f"{mean:.9g}"})
            with selected_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "app", "configuration", "stage_pct", "input_bytes", "throughput_gbps",
                    "memory_gb", "match_count", "status",
                ])
                writer.writeheader(); writer.writerows(selected_rows)
            with decision_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "app", "selected_configuration", "successful_stages",
                    "mean_throughput_gbps",
                ])
                writer.writeheader(); writer.writerows(decisions)
    progress.activity("Generating figures", .96)
    if single_target and full_matrix:
        # Portability reuses the freshly measured RTX 3090 OmniBit shards.
        # Publish a stable hand-off file instead of silently falling back to
        # the submitted RTX 3090 numbers.
        portability_dir = result_dir.parent / "portability"
        portability_dir.mkdir(parents=True, exist_ok=True)
        rtx3090_stages = portability_dir / "rtx3090-stages.csv"
        with details_path.open(newline="", encoding="utf-8") as source, \
                rtx3090_stages.open("w", newline="", encoding="utf-8") as output:
            reader = csv.DictReader(source)
            fields = ["app", "configuration", "stage_pct", "input_bytes",
                      "throughput_gbps", "memory_gb", "match_count", "status"]
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                if row.get("system") == "omnibit":
                    writer.writerow({field: row.get(field, "") for field in fields})
    if target == "overall" or single_target:
        figures = []
        if full_matrix:
            percentages = [10] if single_target else [30, 60, 100]
            for mode in ("runtime", "compile"):
                preferences = {
                    **({("omnibit", "Brill"): "x10"}
                       if single_target else {}),
                    **{("icgrep", app): mode for app in APP_ORDER},
                }
                plot_data = collect_overall(
                    run_summary, preferred_configurations=preferences
                )
                apply_overall_fallbacks(
                    plot_data,
                    artifact_config()["experiments"][matrix_name].get(
                        "plot_fallbacks", []
                    ),
                )
                require_overall_coverage(plot_data, percentages)
                mode_results = result_dir / mode
                mode_figures = figure_dir / mode
                write_overall_data(
                    plot_data, mode_results, policy="ae_current"
                )
                figures.extend(
                    str((mode_figures / name).relative_to(root))
                    for name in plot_overall(
                        plot_data, mode_figures, policy="ae_current"
                    )
                )
    elif target == "breakdown":
        breakdown_csv = result_dir / "multi_regex_breakdown_analysis_broken1.csv"
        breakdown_figure = figure_dir / "multi_regex_breakdown_analysis_broken1.pdf"
        subprocess.run([
            sys.executable, "-m", "scripts.collect_breakdown",
            "--summary", str(summary_path),
            "--reference", str(root / "reference/data/breakdown/performance_breakdown.csv"),
            "--base-samples", str(root / "reference/data/breakdown/base_samples.csv"),
            "--original-current", str(result_dir / "original-current.csv"),
            "--csv", str(breakdown_csv),
            "--figure", str(breakdown_figure),
            "--report", str(report_path),
        ], cwd=root, check=True)
        figures = ([str(breakdown_figure.relative_to(root))]
                   if breakdown_figure.exists() else [])
    elif target in {"sensitivity", "scalability"}:
        if full_matrix:
            subprocess.run([
                sys.executable, "-m", "scripts.collect_parameters",
                "--experiment", target, "--summary", str(summary_path),
                "--root", str(root), "--report", str(report_path),
            ], cwd=root, check=True)
            figure_names = {
                "sensitivity": [
                    "multi_regex_ours_sensitivity_eta_gmean_overflow_only.pdf",
                    "multi_regex_ours_sensitivity_cc_threshold_gmean_overflow_only_casestudy.pdf",
                ],
                "scalability": ["multi_regex_ours_scalability_gmean_overflow_only_100mb.pdf"],
            }
            figures = [str((figure_dir / name).relative_to(root))
                       for name in figure_names[target] if (figure_dir / name).exists()]
        else:
            # Per-app validation runs publish their raw/summary CSV only.  The
            # canonical paper CSV/PDF is generated after all components merge.
            figures = []
    elif target == "portability":
        if len(jobs) == 10 and portability_stages is not None:
            collector = [
                sys.executable, "-m", "scripts.collect_portability",
                "--submission-3090",
                str(root / "reference/data/portability/multi_pct_3090_0326.csv"),
                "--submission-pro5000",
                str(root / "reference/data/portability/"
                    "multi_regex_throughput_ours_all_pct_"
                    "NVIDIA_RTX_PRO_5000_Blackwell_0731.csv"),
            ]
            optional_inputs = {
                "--original-3090": result_dir / "original-rtx3090.csv",
                "--original-pro5000": result_dir / "original-pro5000.csv",
            }
            for option, path in optional_inputs.items():
                if path.exists():
                    collector.extend([option, str(path)])
            ae_3090_candidates = [
                Path(os.environ["OMNIBIT_RTX3090_STAGES"])
                if os.environ.get("OMNIBIT_RTX3090_STAGES") else None,
                result_dir / "rtx3090-stages.csv",
                root / "reference/results/portability/rtx3090-stages.csv",
            ]
            ae_3090 = next((path for path in ae_3090_candidates
                            if path is not None and path.is_file()), None)
            if ae_3090 is None:
                raise RuntimeError(
                    "portability requires RTX 3090 OmniBit shard data; run "
                    "single-batch first or set OMNIBIT_RTX3090_STAGES"
                )
            collector.extend(["--ae-3090", str(ae_3090)])
            collector.extend(["--ae-pro5000", str(portability_stages),
                              "--root", str(root), "--report", str(report_path)])
            subprocess.run(collector, cwd=root, check=True)
            figures = [
                str((figure_dir / name).relative_to(root))
                for name in (
                    "portability_analysis_speedup_3090_vs_pro5000.pdf",
                    "portability_analysis_throughput_3090_vs_pro5000.pdf",
                )
                if (figure_dir / name).exists()
            ]
        else:
            figures = []
    elif target == "portability-submitted":
        figures = []
    else:
        output = figure_dir / f"{target}-throughput.pdf"
        _plot(summary_path, output)
        figures = [str(output.relative_to(root))]
    selected_systems = {job.system for job in jobs}
    selected_apps = {job.app for job in jobs}
    jobs_by_id = {job.job_id: job for job in jobs}
    expected_failed_jobs = [job_id for job_id in failed_jobs
                            if _is_expected_failure(jobs_by_id[job_id])]
    unexpected_failed_jobs = [job_id for job_id in failed_jobs
                              if job_id not in expected_failed_jobs]
    if unexpected_failed_jobs:
        validation_status = "partial"
    elif (target == "overall" or single_target) and not full_matrix:
        validation_status = "component-pass"
    elif target == "portability" and len(jobs) != 10:
        validation_status = "component-pass"
    elif target == "portability-submitted" and len(jobs) != 11:
        validation_status = "component-pass"
    else:
        validation_status = "pass"
    completed_at = datetime.now(timezone.utc)
    attempt_wall_seconds = round(time.monotonic() - started_monotonic, 3)
    total_wall_seconds = round(
        float(prior_validation.get("wall_seconds", 0.0)) + attempt_wall_seconds, 3
    )
    (run_dir / "validation.json").write_text(
        json.dumps({"status": validation_status, "jobs": completed,
                    "failed_jobs": failed_jobs,
                    "expected_failed_jobs": expected_failed_jobs,
                    "unexpected_failed_jobs": unexpected_failed_jobs,
                    "started_utc": prior_validation.get("started_utc", started_at.isoformat()),
                    "completed_utc": completed_at.isoformat(),
                    "wall_seconds": total_wall_seconds,
                    "last_attempt_wall_seconds": attempt_wall_seconds,
                    "resume_count": len(manifest.get("resumes", [])),
                    "run_summary": str(run_summary.relative_to(root)),
                    "summary": str(summary_path.relative_to(root)),
                    "figures": figures,
                    "match_count_check": (str(match_count_check.relative_to(root))
                                           if match_count_check else None)}, indent=2) + "\n"
    )
    progress.activity("Writing validation record", .99)
    progress.finish(validation_status in {"pass", "component-pass"})
    fcntl.flock(run_lock, fcntl.LOCK_UN)
    run_lock.close()
    return run_dir
