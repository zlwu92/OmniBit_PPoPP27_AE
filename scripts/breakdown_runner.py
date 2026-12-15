#!/usr/bin/env python3
"""Run one submitted Figure 14 optimization configuration."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .config import runner_options, workload
from .overall_runner import _prepare_omnibit_source, _root
from .process import run_capture


def command(app: str, configuration: str, work: Path) -> list[str]:
    options = runner_options("breakdown")
    item = workload(app)
    pct = int(options["sample_pct_by_app"][app])
    input_words = int(options["input_words_by_app"][app])
    source = work / "source"
    return [
        sys.executable,
        str(source / "scripts/run_omnibit.py"),
        *options["flags_by_configuration"][configuration],
        "--n", str(input_words),
        "--ir", str(_root() / "data/omnibit/pablo" / item["omnibit_name"] /
                     f"code_0_sample_{pct}_pct.pablo"),
        "--basis_dir", str(_root() / "data/omnibit/basis" / item["omnibit_name"]),
    ]


def run(app: str, configuration: str, work: Path, command_only: bool = False) -> dict:
    work = work.resolve()
    if not command_only:
        _prepare_omnibit_source(work)
    cmd = command(app, configuration, work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "command.json").write_text(
        json.dumps({"argv": cmd, "app": app, "configuration": configuration}, indent=2) + "\n"
    )
    if command_only:
        print(json.dumps({"argv": cmd}, indent=2))
        return {"argv": cmd}

    configured_cuda = Path(str(runner_options("breakdown")["cuda_home"])).expanduser()
    cuda_candidates = (configured_cuda, Path.home() / configured_cuda.name)
    cuda_home = next((path for path in cuda_candidates if (path / "bin/nvcc").is_file()), None)
    if cuda_home is None:
        raise RuntimeError("OmniBit breakdown requires CUDA 12.3 nvcc")
    env = os.environ.copy()
    env["CUDA_HOME"] = str(cuda_home)
    env["CUDACXX"] = str(cuda_home / "bin/nvcc")
    # Generated CMake files invoke `python` to query pybind11 and EXT_SUFFIX.
    # Keep that interpreter identical to the one running the experiment.
    python_bin = Path(sys.executable).parent
    env["PATH"] = f'{python_bin}:{cuda_home / "bin"}:{env.get("PATH", "")}'
    runtime_home = Path(env.get("OMNIBIT_CUDA_RUNTIME_HOME", str(cuda_home)))
    env["LD_LIBRARY_PATH"] = f'{runtime_home / "lib64"}:{env.get("LD_LIBRARY_PATH", "")}'
    proc = run_capture(cmd, cwd=work / "source", env=env)
    (work / "native.log").write_text(proc.stdout, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(f"breakdown/{app}/{configuration} failed; see {work / 'native.log'}")

    # The submitted producer used re.search(), i.e. the first reported value.
    throughput = re.search(r"Throughput:\s*([\d.]+)\s*GB/s", proc.stdout)
    memory = re.search(r"Estimated GPU buffer memory:\s*([\d.]+)\s*GB", proc.stdout)
    count = re.search(
        r"Total matches in final output \(fused GPU\):\s*([\d.]+)", proc.stdout
    )
    if not throughput:
        raise RuntimeError(f"throughput missing in {work / 'native.log'}")
    raw = float(throughput.group(1))
    chunks = int(runner_options("breakdown")["base_sequential_chunks"])
    effective = raw / chunks if configuration == "base" else raw
    result = {
        "schema_version": 1,
        "app": app,
        "configuration": configuration,
        "sample_pct": int(runner_options("breakdown")["sample_pct_by_app"][app]),
        "input_words": int(runner_options("breakdown")["input_words_by_app"][app]),
        "base_sequential_chunks": chunks if configuration == "base" else 1,
        "throughput_gbps": effective,
        "raw_throughput_gbps": raw,
        "memory_gb": float(memory.group(1)) if memory else None,
        "match_count": count.group(1) if count else "",
    }
    (work / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Throughput: {effective:.9g} GB/s")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app", required=True)
    parser.add_argument("--configuration", choices=tuple(
        runner_options("breakdown")["flags_by_configuration"]), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    run(args.app, args.configuration, args.work_dir, args.command_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
