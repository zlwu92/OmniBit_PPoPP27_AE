#!/usr/bin/env python3
"""Reproduce the submitted per-IR portability producer with explicit policies."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .config import runner_options, workload
from .overall_runner import (_parse_omnibit, _prepare_omnibit_source, _root,
                             _save_result)
from .portability_runner import _cuda_home


PCTS = tuple(range(10, 101, 10))


def _selected_gpu_memory_mib() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip() or "0"
    result = subprocess.run(
        ["nvidia-smi", "-i", visible, "--query-gpu=memory.total",
         "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True,
    )
    return int(float(result.stdout.strip().splitlines()[0]))


def _words(app: str) -> int:
    if app != "Brill":
        return 3_125_000
    # Preserve the submitted 9.3x special case on smaller GPUs, but use the
    # complete 100 MB input on cards in the >=48 GB class.
    return 3_125_000 if _selected_gpu_memory_mib() >= 48_000 else 2_906_250


def _flags(app: str, configuration: str) -> list[str]:
    options = runner_options("overall")["omnibit"]
    if app == "Brill" and configuration == "use_model":
        return list(options["flags_by_app"]["Brill"])
    return list(options["flags"])


def _command(source: Path, app: str, pct: int, n_words: int,
             configuration: str) -> list[str]:
    item = workload(app)
    return [
        sys.executable, str(source / "scripts/run_omnibit.py"),
        *_flags(app, configuration),
        "--n", str(n_words),
        "--ir", str(_root() / "data/omnibit/pablo" / item["omnibit_name"] /
                    f"code_0_sample_{pct}_pct.pablo"),
        "--basis_dir", str(_root() / "data/omnibit/basis" / item["omnibit_name"]),
        "--app", item["omnibit_name"],
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", required=True)
    parser.add_argument("--configuration", choices=("none", "use_model"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    cuda_home = _cuda_home()
    env = os.environ.copy()
    runtime_home = Path(env.get("OMNIBIT_CUDA_RUNTIME_HOME", str(cuda_home)))
    env.update({
        "CUDA_HOME": str(cuda_home),
        "CUDACXX": str(cuda_home / "bin/nvcc"),
        "OMNIBIT_NVCC": str(cuda_home / "bin/nvcc"),
        "PATH": f"{Path(sys.executable).parent}:{cuda_home / 'bin'}:{env.get('PATH', '')}",
        "LD_LIBRARY_PATH": f"{runtime_home / 'lib64'}:{env.get('LD_LIBRARY_PATH', '')}",
    })
    source = _prepare_omnibit_source(args.work_dir)
    n_words = _words(args.app)
    stages: list[dict] = []
    commands: list[list[str]] = []
    for pct in PCTS:
        cmd = _command(source, args.app, pct, n_words, args.configuration)
        commands.append(cmd)
        print(f"[PortabilitySubmitted] {pct}%: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(
            cmd, cwd=source, env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        print(proc.stdout, end="")
        try:
            throughput, memory, count = _parse_omnibit(proc.stdout)
            if proc.returncode or not throughput:
                raise RuntimeError(f"exit={proc.returncode}, throughput missing")
            stages.append({
                "stage_pct": pct, "throughput_gbps": float(throughput),
                "memory_gb": float(memory) if memory is not None else "",
                "match_count": count, "status": "ok",
            })
        except Exception as error:
            stages.append({"stage_pct": pct, "status": "failed", "error": str(error)})
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
    successful = [stage for stage in stages if stage["status"] == "ok"]
    if not successful:
        raise RuntimeError(f"all submitted-mode stages failed for {args.app}")
    mean = sum(stage["throughput_gbps"] for stage in successful) / len(successful)
    _save_result(
        "omnibit", args.app, 100, n_words * 32, mean, stages, args.work_dir,
        aggregation="independent-arithmetic-mean",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
