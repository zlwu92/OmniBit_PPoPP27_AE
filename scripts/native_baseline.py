"""Run one BitGen-family measurement through its native configuration driver."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import signal
import subprocess

import yaml

from .config import runner_options, workload


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _bitgen_root() -> Path:
    """Return the BitGen experiment closure packaged inside this artifact."""
    return (_root() / "baseline/BitGen").resolve()


def _workload(name: str) -> dict:
    return workload(name)


def _cuda_home(options: dict) -> Path:
    """Resolve the paper CUDA toolkit without assuming a system-wide install."""
    configured_value = options["bitgen_cuda_home"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip() or "0"
    capability = subprocess.run(
        ["nvidia-smi", "-i", visible, "--query-gpu=compute_cap",
         "--format=csv,noheader,nounits"],
        check=False, text=True, capture_output=True,
    )
    if capability.returncode == 0:
        match = re.search(r"\d+", capability.stdout)
        if match and int(match.group()) >= 12:
            configured_value = options.get(
                "bitgen_cuda_home_compute_major_12", configured_value
            )
    configured = Path(str(configured_value)).expanduser()
    version = configured.name.removeprefix("cuda-")
    candidates = [
        os.environ.get("BITGEN_CUDA_HOME"),
        str(configured),
        str(Path.home() / f"cuda-{version}"),
    ]
    for candidate in candidates:
        if candidate and (Path(candidate).expanduser() / "bin/nvcc").is_file():
            return Path(candidate).expanduser().resolve()
    raise RuntimeError(
        f"BitGen requires CUDA {version}; set BITGEN_CUDA_HOME or install it "
        f"under /usr/local/cuda-{version} or ~/cuda-{version}"
    )


def _throughput(path: Path, take_max: bool = False) -> float:
    with path.open(newline="", encoding="utf-8") as handle:
        values = [float(row["throughput"]) for row in csv.DictReader(handle)
                  if row.get("name") == "run_regex" and row.get("throughput")]
    if not values:
        raise RuntimeError(f"run_regex throughput not found in {path}")
    # The accepted Hyperscan producer run_pct_samples_hs() selects the best
    # throughput across hs, hs_2, hs_4, and hs_8. Other producers call the
    # common reader, which returns the first run_regex row.
    return max(values) if take_max else values[0]


def _run_native(system: str, app: str, regex: Path, input_bytes: int, work_dir: Path,
                icgrep_time_mode: str | None = None) -> float:
    root = _root()
    bitgen = _bitgen_root()
    item = _workload(app)
    regex = regex.resolve()
    work_dir = work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    options = runner_options("overall")
    app_cfg = {
        "conifg_name": "ae_single_app",
        "root": str((bitgen / "datasets").resolve()) + "/",
        "apps": [{
            "name": item["bitgen_name"], "type": "file",
            "regex": item["experiment_regex"], "input": item["input"],
        }],
    }
    exec_configs = options["native_exec_configs"]
    source_exec = bitgen / "configs/exec" / exec_configs[system]
    exec_cfg = yaml.safe_load(source_exec.read_text(encoding="utf-8"))
    exec_cfg["common_params"]["input-size"] = input_bytes
    app_path = work_dir / "app.yaml"
    exec_path = work_dir / "exec.yaml"
    result_path = work_dir / "native.csv"
    app_path.write_text(yaml.safe_dump(app_cfg, sort_keys=False), encoding="utf-8")
    exec_path.write_text(yaml.safe_dump(exec_cfg, sort_keys=False), encoding="utf-8")

    env = os.environ.copy()
    env["BITGEN_ROOT"] = str(bitgen)
    env["SAVE_PATH"] = str(result_path)
    # run_config.sh executes a script under baseline/BitGen/scripts, so Python's
    # implicit sys.path starts there rather than at the vendored project root.
    # Pin the artifact copy first; otherwise an editable external BitGen install
    # can silently supply a different parser or dependency implementation.
    python_path = [str(bitgen), str(bitgen / "scripts"), str(root)]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(python_path)
    if system == "icgrep":
        mode = icgrep_time_mode or "runtime"
        if mode not in {"runtime", "compile"}:
            raise ValueError(f"unsupported icgrep time mode: {mode}")
        env["BITGEN_ICGREP_TIME_MODE"] = mode
    if system == "bitgen":
        cuda_home = _cuda_home(options)
        nvcc = cuda_home / "bin/nvcc"
        if not nvcc.is_file():
            raise RuntimeError(f"BitGen CUDA compiler not found: {nvcc}")
        env["CUDA_HOME"] = str(cuda_home)
        env["PATH"] = f"{cuda_home / 'bin'}:{env.get('PATH', '')}"
        # CUDA_HOME selects the producer compiler.  Do not prepend that
        # toolkit's runtime libraries: the artifact installs PyTorch cu128,
        # which must load the matching CUDA 12.8 nvJitLink at process start.
        runtime_home = Path(env.get("OMNIBIT_CUDA_RUNTIME_HOME", str(cuda_home)))
        runtime_lib = runtime_home / "lib64"
        env["LD_LIBRARY_PATH"] = f"{runtime_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    native_bins = (
        bitgen / "parabix-devel/build",
        bitgen / "hscompile/build",
        bitgen / "hyperscan/build/bin",
        bitgen / "ngAP/code/build/bin",
        bitgen / "VASim",
    )
    env["PATH"] = ":".join(map(str, native_bins)) + ":" + env.get("PATH", "")
    cmd = [str(bitgen / "scripts/run_config.sh"), str(app_path), str(exec_path), str(regex)]
    if system == "bitgen" and regex.name.endswith(".acc"):
        cmd.append("--check=0")
    cumulative = regex.name.endswith(".acc")
    if system == "bitgen" and app == "Protomata":
        timeout_key = ("bitgen_protomata_cumulative_timeout_seconds" if cumulative
                       else "bitgen_protomata_timeout_seconds")
    else:
        timeout_key = ("cumulative_native_timeout_seconds" if cumulative
                       else "native_timeout_seconds")
    timeout = int(options.get(timeout_key, 600))
    # Native converters create transient files (for example generated_code
    # and automata_0.anml) in their current directory. Keep those files in the
    # per-stage workspace so the packaged source tree remains read-only.
    proc = subprocess.Popen(
        cmd, cwd=work_dir, env=env, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # run_config.sh starts several layers of Python/shell children. Killing
        # only the wrapper leaves the CUDA job running, so terminate its whole
        # process group before the next shard starts.
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            tail, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            tail, _ = proc.communicate()
        # TimeoutExpired.output can be bytes even when Popen uses text=True.
        # Normalize both fragments before retaining the diagnostic log.
        def as_text(value):
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
            return value or ""

        output = as_text(exc.output) + as_text(tail)
        (work_dir / "native.log").write_text(output, encoding="utf-8", errors="replace")
        (work_dir / "command.json").write_text(
            json.dumps({"argv": cmd, "system": system, "app": app,
                        "regex": str(regex), "input_bytes": input_bytes,
                        "timeout_seconds": timeout}, indent=2) + "\n"
        )
        raise RuntimeError(
            f"{system}/{app} timed out after {timeout}s; see {work_dir / 'native.log'}"
        ) from exc
    (work_dir / "native.log").write_text(output, encoding="utf-8", errors="replace")
    (work_dir / "command.json").write_text(
        json.dumps({"argv": cmd, "system": system, "app": app,
                    "regex": str(regex), "input_bytes": input_bytes,
                    "timeout_seconds": timeout}, indent=2) + "\n"
    )
    if proc.returncode or not result_path.exists():
        raise RuntimeError(f"{system}/{app} failed; see {work_dir / 'native.log'}")
    value = _throughput(result_path, take_max=(system == "hyperscan"))
    print(output, end="")
    print(f"Throughput: {value:.9g} MB/s")
    return value / 1000.0


def run_bitgen(app: str, regex: Path, input_bytes: int, work_dir: Path) -> float:
    """Execute one BitGen workload using its accepted per-app CUDA config."""
    return _run_native("bitgen", app, regex, input_bytes, work_dir)


def run_icgrep(app: str, regex: Path, input_bytes: int, work_dir: Path,
               time_mode: str = "runtime") -> float:
    """Execute one icgrep workload through BitGen's native icgrep config."""
    return _run_native("icgrep", app, regex, input_bytes, work_dir,
                       icgrep_time_mode=time_mode)


def run_hyperscan(app: str, regex: Path, input_bytes: int, work_dir: Path) -> float:
    """Execute one Hyperscan workload and retain its best native run."""
    return _run_native("hyperscan", app, regex, input_bytes, work_dir)


def run_ngap(app: str, regex: Path, input_bytes: int, work_dir: Path) -> float:
    """Execute one ngAP workload through BitGen's native ngAP config."""
    return _run_native("ngap", app, regex, input_bytes, work_dir)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=tuple(runner_options("overall")["native_exec_configs"]), required=True)
    parser.add_argument("--app", required=True)
    parser.add_argument("--regex", type=Path, required=True)
    parser.add_argument("--input-bytes", type=int, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--icgrep-time-mode", choices=("runtime", "compile"),
                        default="runtime")
    args = parser.parse_args()
    runners = {
        "bitgen": run_bitgen, "icgrep": run_icgrep,
        "hyperscan": run_hyperscan, "ngap": run_ngap,
    }
    if args.system == "icgrep":
        run_icgrep(args.app, args.regex, args.input_bytes, args.work_dir,
                   args.icgrep_time_mode)
    else:
        runners[args.system](args.app, args.regex, args.input_bytes, args.work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
