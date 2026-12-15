#!/usr/bin/env python3
"""Run one isolated OmniBit sensitivity or scalability point."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from .config import runner_options, workload
from .overall_runner import _omnibit_flags, _prepare_omnibit_source, _root
from .process import run_capture


def _precompiled_modules_available(source: Path, app_name: str) -> bool:
    """Return whether all ten shard modules exist in this isolated run tree."""
    scripts = source / "scripts"
    return all(
        any(scripts.glob(f"pybinded_kernels_{app_name}_{pct}pct*.so"))
        for pct in range(10, 101, 10)
    )


def _discard_relocated_cmake_cache(source: Path) -> None:
    """Drop CMake's absolute-path cache after an AE work tree is moved."""
    build = source / "scripts/build"
    cache = build / "CMakeCache.txt"
    if not cache.is_file():
        return
    expected = str((source / "scripts").resolve())
    home = ""
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
            home = line.split("=", 1)[1]
            break
    if home and Path(home).resolve() != Path(expected):
        cache.unlink()
        shutil.rmtree(build / "CMakeFiles", ignore_errors=True)


def command(experiment: str, app: str, input_bytes: int, parameter: str,
            parameter_value: str, work: Path,
            precompiled: bool = False,
            source_work: Path | None = None) -> list[str]:
    item = workload(app)
    pct = 20 if experiment == "sensitivity" else 10
    if experiment == "scalability":
        # Scalability measures the same full OmniBit configuration as the
        # single-batch experiment.  In particular, Brill uses memory reuse and
        # the model-selected adaptive-CC policy.
        flags = _omnibit_flags(runner_options("overall")["omnibit"], app)
    else:
        flags = ["--use_interleaved_rewrite_pass", "--use_rebalance",
                 "--use_adaptive_cc_store"]
    if experiment == "sensitivity" and parameter == "tau":
        flags += ["--cc_adaptive_mode", "use_model", "--opt3_chain_eta",
                  "0" if app == "Brill" else "20",
                  "--cc_basis_load_threshold", parameter_value]
    elif experiment == "sensitivity":
        flags += ["--cc_adaptive_mode", "None"]
        flags += ["--opt3_chain_eta", parameter_value]
    source_root = (source_work or work) / "source"
    cmd = [
        sys.executable, str(source_root / "scripts/run_omnibit.py"), *flags,
        "--n", str(input_bytes // 32),
        "--ir", str(_root() / "data/omnibit/pablo" / item["omnibit_name"] /
                    f"code_0_sample_{pct}_pct.pablo"),
        "--basis_dir", str(_root() / "data/omnibit/basis" / item["omnibit_name"]),
    ]
    if experiment == "scalability":
        cmd += [
            "--run_precompiled_multi_pct" if precompiled else "--run_100pct",
            "--app", item["omnibit_name"],
        ]
    if experiment == "sensitivity":
        cmd += ["--app", item["omnibit_name"]]
    return cmd


def _scalability_stages(output: str) -> dict[int, float]:
    return {
        int(pct): float(value)
        for pct, value in re.findall(
            r"\[MultiPct\]\s+(\d+)pct throughput:\s*([\d.eE+-]+)\s*GB/s",
            output,
        )
    }


def _write_scalability_stages(work: Path, app: str, input_bytes: int,
                              stages: dict[int, float]) -> float:
    if not stages:
        raise RuntimeError("no successful multi-percent stages found in output")
    mean = sum(stages.values()) / len(stages)
    path = work / f"scalability-stages-{input_bytes}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["app", "input_bytes", *[f"{pct}pct" for pct in range(10, 101, 10)],
              "mean_gbps"]
    row = {"app": app, "input_bytes": input_bytes, "mean_gbps": f"{mean:.9g}"}
    row.update({f"{pct}pct": f"{stages[pct]:.9g}" if pct in stages else ""
                for pct in range(10, 101, 10)})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)
    return mean


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=("sensitivity", "scalability"), required=True)
    parser.add_argument("--app", required=True)
    parser.add_argument("--input-bytes", type=int, required=True)
    parser.add_argument("--parameter", default="")
    parser.add_argument("--parameter-value", default="")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--source-work-dir",
        type=Path,
        help="shared source/build sandbox; result files remain under --work-dir",
    )
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    source_work = (args.source_work_dir.resolve() if args.source_work_dir else work)
    if (not args.command_only
            and not (source_work / "source/scripts/run_omnibit.py").is_file()):
        _prepare_omnibit_source(source_work)
    if not args.command_only:
        _discard_relocated_cmake_cache(source_work / "source")
    item = workload(args.app)
    precompiled = (
        args.experiment == "scalability"
        and _precompiled_modules_available(source_work / "source", item["omnibit_name"])
    )
    cmd = command(args.experiment, args.app, args.input_bytes, args.parameter,
                  args.parameter_value, work, precompiled=precompiled,
                  source_work=source_work)
    if args.command_only:
        print(" ".join(cmd))
        return 0
    cuda_home = Path("/usr/local/cuda-12.3")
    if not (cuda_home / "bin/nvcc").is_file():
        fallback = Path.home() / "cuda-12.3"
        cuda_home = fallback if (fallback / "bin/nvcc").is_file() else cuda_home
    env = os.environ.copy()
    env["CUDA_HOME"] = str(cuda_home)
    env["CUDACXX"] = str(cuda_home / "bin/nvcc")
    env["PATH"] = f"{Path(sys.executable).parent}:{cuda_home / 'bin'}:{env.get('PATH', '')}"
    runtime_home = Path(env.get("OMNIBIT_CUDA_RUNTIME_HOME", str(cuda_home)))
    env["LD_LIBRARY_PATH"] = f"{runtime_home / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}"
    proc = run_capture(cmd, cwd=source_work / "source", env=env)
    if proc.returncode:
        return proc.returncode
    if args.experiment == "scalability":
        mean = _write_scalability_stages(
            work, args.app, args.input_bytes, _scalability_stages(proc.stdout)
        )
        print(f"Throughput: {mean:.9g} GB/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
