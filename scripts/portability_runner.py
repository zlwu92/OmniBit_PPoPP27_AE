#!/usr/bin/env python3
"""Run one portability application through the canonical multi-percent path."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess

from .config import artifact_config, runner_options, workload
from .overall_runner import (
    _omnibit_multi_command, _run_omnibit, load_result_csv, run_omnibit,
    save_result_csv,
)


def _cuda_home() -> Path:
    """Prefer CUDA 12.3, then select a toolkit supporting the visible GPU."""
    try:
        import torch
        capability = torch.cuda.get_device_capability(0)
    except Exception:
        capability = (8, 6)
    target = f"sm_{capability[0]}{capability[1]}"

    def supports(nvcc: Path) -> bool:
        if not nvcc.is_file():
            return False
        probe = subprocess.run(
            [str(nvcc), "--list-gpu-code"], capture_output=True, text=True,
        )
        return probe.returncode == 0 and target in probe.stdout.split()

    override = os.environ.get("OMNIBIT_NVCC")
    if override:
        nvcc = Path(override).expanduser().resolve()
        if supports(nvcc):
            return nvcc.parent.parent
        raise RuntimeError(f"OMNIBIT_NVCC={nvcc} does not support {target}")

    versions = ("12.8", "12.3") if capability >= (12, 0) else ("12.3", "12.8")
    candidates: list[Path] = []
    for version in versions:
        candidates.extend((Path.home() / f"cuda-{version}", Path(f"/usr/local/cuda-{version}")))
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]))
    candidates.append(Path("/usr/local/cuda"))
    discovered = shutil.which("nvcc")
    if discovered:
        candidates.append(Path(discovered).resolve().parent.parent)
    for candidate in candidates:
        if supports(candidate / "bin/nvcc"):
            return candidate
    raise FileNotFoundError(f"No installed CUDA compiler supports {target}")


def _selected_gpu_memory_mib() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip() or "0"
    result = subprocess.run(
        ["nvidia-smi", "-i", visible, "--query-gpu=memory.total",
         "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True,
    )
    return int(float(result.stdout.strip().splitlines()[0]))


def _configuration(app: str, memory_mib: int | None = None) -> str:
    if app != "Brill":
        return "none"
    memory = _selected_gpu_memory_mib() if memory_mib is None else memory_mib
    return "none" if memory >= 48_000 else "use_model"


def _flags(app: str, configuration: str) -> list[str]:
    options = runner_options("overall")["omnibit"]
    if app == "Brill" and configuration == "use_model":
        return list(options["flags_by_app"]["Brill"])
    return list(options["flags"])


def command(app: str, input_bytes: int, work: Path,
            configuration: str | None = None) -> list[str]:
    """Return the inner command actually shared with single-batch."""
    item = workload(app)
    options = runner_options("overall")["omnibit"]
    policy = configuration or _configuration(app)
    words = input_bytes // int(options["bytes_per_word"])
    if app == "Brill" and policy == "none":
        words = 2_906_250
    return _omnibit_multi_command(
        work / "source", item, app, 100, words, options, _flags(app, policy),
    )


def _is_oom(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in (
        "out of memory", "cuda_error_out_of_memory", "cumemalloc failed",
        "failed to allocate", "memory allocation failed",
    ))


def _fallback_word_candidates(input_bytes: int) -> list[int]:
    policy = artifact_config()["experiments"]["portability"]["oom_fallback"]
    if not policy.get("enabled", True):
        return []
    bytes_per_word = int(runner_options("overall")["omnibit"]["bytes_per_word"])
    start = input_bytes // bytes_per_word
    step = max(1, int(policy["step_bytes"]) // bytes_per_word)
    minimum = max(1, int(policy["minimum_input_bytes"]) // bytes_per_word)
    return list(range(start - step, minimum - 1, -step))


def _rewrite_results(work: Path, requested_input_bytes: int,
                     stages: list[dict], *, allow_failed: bool = False) -> dict:
    """Rewrite checkpoints after OOM stages are rerun at their maximum size."""
    stages = sorted(stages, key=lambda row: int(row["stage_pct"]))
    if not allow_failed and any(row.get("status") != "ok" for row in stages):
        raise RuntimeError("portability still has failed stages after OOM fallback")
    for target in (10, 30, 60, 100):
        target_rows = stages if target == 10 else stages[: target // 10]
        successful = [row for row in target_rows if row.get("status") == "ok"]
        if not successful:
            raise RuntimeError(f"portability has no successful stages at {target}%")
        if target == 10:
            throughput = (sum(float(row["throughput_gbps"]) for row in successful)
                          / len(successful))
        else:
            elapsed = sum(0.1 / float(row["throughput_gbps"]) for row in successful)
            throughput = 0.1 / elapsed
        payload = {
            "schema_version": 1,
            "system": "omnibit",
            "app": stages[0]["app"],
            "target_pct": target,
            "input_bytes": requested_input_bytes,
            "aggregation": ("independent-arithmetic-mean" if target == 10
                            else "sequential-summed-time"),
            "throughput_gbps": throughput,
            "stages": target_rows,
        }
        save_result_csv(work / f"result-{target}.csv", payload)
    return load_result_csv(work / "result-100.csv")


def _repair_oom_stages(app: str, requested_input_bytes: int, work: Path,
                       policy: str, result: dict) -> dict:
    stages = result["stages"]
    failures = [row for row in stages if row.get("status") != "ok"]
    if not failures:
        return result
    item = workload(app)
    flags = _flags(app, policy)
    by_pct = {int(row["stage_pct"]): dict(row) for row in stages}
    for row in failures:
        pct = int(row["stage_pct"])
        if not _is_oom(str(row.get("error", ""))):
            raise RuntimeError(f"portability {app}/{pct}% failed for a non-OOM reason: {row}")
        for words in _fallback_word_candidates(requested_input_bytes):
            candidate_bytes = words * int(runner_options("overall")["omnibit"]["bytes_per_word"])
            candidate_work = work / "oom-fallback" / f"{pct}pct" / f"n{words}"
            try:
                throughput, memory, count = _run_omnibit(
                    app, item, pct, candidate_bytes, candidate_work,
                    n_words_override=words, flags_override=flags,
                    publish_stage=False,
                )
            except RuntimeError:
                native_log = candidate_work / "native.log"
                text = native_log.read_text(errors="replace") if native_log.exists() else ""
                if _is_oom(text):
                    print(f"[Portability][OOM] {app}/{pct}% n={words} still OOM")
                    continue
                raise
            by_pct[pct] = {
                "app": app,
                "stage_pct": pct,
                "input_bytes": candidate_bytes,
                "throughput_gbps": throughput,
                "time_seconds": 0.1 / throughput,
                "memory_gb": memory,
                "match_count": count,
                "status": "ok",
                "fallback_from_input_bytes": requested_input_bytes,
            }
            print(f"[Portability][OOM] {app}/{pct}% selected n={words} "
                  f"({candidate_bytes} bytes)")
            break
        else:
            raise RuntimeError(f"portability {app}/{pct}% OOM at every configured input size")
    for pct, stage in by_pct.items():
        stage.setdefault("app", app)
        stage.setdefault("input_bytes", requested_input_bytes)
    return _rewrite_results(work, requested_input_bytes, list(by_pct.values()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", required=True)
    parser.add_argument("--input-bytes", type=int, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    cuda_home = _cuda_home()
    os.environ["CUDA_HOME"] = str(cuda_home)
    os.environ["CUDACXX"] = str(cuda_home / "bin/nvcc")
    os.environ["OMNIBIT_NVCC"] = str(cuda_home / "bin/nvcc")
    os.environ["PATH"] = (
        f"{Path(os.sys.executable).parent}:{cuda_home / 'bin'}:"
        f"{os.environ.get('PATH', '')}"
    )
    runtime_home = Path(os.environ.get("OMNIBIT_CUDA_RUNTIME_HOME", str(cuda_home)))
    os.environ["LD_LIBRARY_PATH"] = (
        f"{runtime_home / 'lib64'}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )

    # Reuse the exact single-batch implementation. It invokes --run_100pct,
    # which compiles ten IR modules and executes run_multi_pct_modules().
    policy = _configuration(args.app)
    configuration = "x9.3" if args.app == "Brill" else "default"
    print(f"[Portability] app={args.app} memory_mib={_selected_gpu_memory_mib()} "
          f"configuration={policy}")
    result = run_omnibit(
        args.app, 100, args.input_bytes, args.work_dir,
        experiment="single-batch", configuration=configuration,
        flags_override=_flags(args.app, policy),
    )
    # The shared OmniBit runner has already retried each OOM once at the exact
    # same input/configuration in a clean process.
    if args.app != "Brill":
        result = _repair_oom_stages(args.app, args.input_bytes, args.work_dir, policy, result)
    print(f"Throughput: {result['throughput_gbps']:.9g} GB/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
