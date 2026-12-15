"""Reviewer-facing CLI contract; experiment adapters are added stage by stage."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import re
from typing import Sequence

from .config import artifact_config, host_profile, load_experiments
from .jobs import expand_experiment, filter_jobs
from .execution import execute
from .ui import show_banner


EXPERIMENTS = {
    "single-batch": "Figure 13a: independent 10% regex-batch throughput",
    "multi-batch": "Figure 13b--d: cumulative 30/60/100% throughput",
    "overall": "Alias of multi-batch",
    "breakdown": "Figure 14 and kernel-count analysis",
    "sensitivity": "Figures 15 and 16: eta/tau sensitivity",
    "scalability": "Figure 17: input-size scalability",
    "portability": "Figure 18: RTX 3090 / RTX PRO 5000 portability",
    "portability-submitted": "Figure 18: submitted per-IR producer validation",
    "main": "All principal RTX 3090 experiments",
}

MAIN_EXPERIMENTS = ("single_batch", "overall", "breakdown", "sensitivity", "scalability")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _gpu_inventory() -> dict[str, object]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "error": "nvidia-smi not found"}
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
        check=False,
        text=True,
        capture_output=True,
    )
    return {
        "available": result.returncode == 0,
        "returncode": result.returncode,
        "gpus": [line.strip() for line in result.stdout.splitlines() if line.strip()],
        "stderr": result.stderr.strip(),
    }


def _gpu_rows() -> list[dict[str, object]]:
    if shutil.which("nvidia-smi") is None:
        raise RuntimeError("nvidia-smi not found")
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
        check=False, text=True, capture_output=True,
    )
    if result.returncode:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise RuntimeError(f"nvidia-smi cannot query the GPU: {detail}")
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        index, name, memory = (part.strip() for part in line.split(",", 2))
        match = re.search(r"\d+", memory)
        rows.append({"index": index, "name": name,
                     "memory_mib": int(match.group()) if match else 0})
    if not rows:
        raise RuntimeError("no NVIDIA GPU detected")
    return rows


def _model_matches(name: object, model: object) -> bool:
    actual = re.sub(r"\s+", " ", str(name)).strip().lower()
    expected = re.sub(r"\s+", " ", str(model)).strip().lower()
    return expected in actual


def select_gpu_index(requested: str | None, preferred_model: str | None = None,
                     inventory: list[dict[str, object]] | None = None,
                     experiment: str | None = None) -> str:
    """Resolve a physical GPU index by experiment role, not host ordering."""
    rows = inventory if inventory is not None else _gpu_rows()
    if requested is not None:
        for row in rows:
            if str(row["index"]) == str(requested):
                return str(row["index"])
        raise RuntimeError(f"requested GPU index {requested} is not available")
    config = artifact_config()
    portability_targets = {"portability", "portability-submitted"}
    if experiment in portability_targets:
        required = config["experiments"]["portability"].get("gpus", [])
        candidates = [row for row in rows
                      if any(_model_matches(row["name"], model) for model in required)]
        if not candidates:
            available = ", ".join(f'{row["index"]}:{row["name"]}' for row in rows)
            raise RuntimeError(
                "portability requires one of " + ", ".join(map(str, required))
                + f"; available: {available}"
            )
    else:
        primary = config.get("reference", {}).get("primary_gpu")
        exact = [row for row in rows if primary and _model_matches(row["name"], primary)]
        if exact:
            candidates = exact
        else:
            portability_models = config["experiments"]["portability"].get("gpus", [])
            general = [row for row in rows if not any(
                _model_matches(row["name"], model) for model in portability_models
            )]
            candidates = general or rows
            if preferred_model:
                preferred = [row for row in candidates
                             if _model_matches(row["name"], preferred_model)]
                candidates = preferred or candidates
    selected = max(candidates, key=lambda row: (int(row["memory_mib"]), -int(row["index"])))
    return str(selected["index"])


def _doctor() -> int:
    doctor = _repo_root() / "scripts" / "doctor.sh"
    return subprocess.run([str(doctor)], cwd=_repo_root(), check=False).returncode


def _doctor_json() -> int:
    root = _repo_root()
    report = {
        "artifact_root": str(root),
        "bitgen": str((root / "baseline" / "BitGen").resolve()),
        "bitgen_exists": (root / "baseline" / "BitGen").is_dir(),
        "omnibit": str((root / "src" / "omnibit").resolve()),
        "omnibit_exists": (root / "src" / "omnibit").is_dir(),
        "python": sys.version.split()[0],
        "gpu": _gpu_inventory(),
        "stage": "source-extracted-matrix-dry-run",
    }
    print(json.dumps(report, indent=2))
    return 0 if report["bitgen_exists"] and report["omnibit_exists"] else 1


def _list() -> int:
    for name, description in EXPERIMENTS.items():
        print(f"{name:12} {description}")
    return 0


def _runtime_preflight() -> int:
    missing = [name for name in ("yaml", "matplotlib")
               if importlib.util.find_spec(name) is None]
    if missing:
        print(f"ERROR: AE Python environment is missing: {', '.join(missing)}; "
              "run ./scripts/setup.sh first", file=sys.stderr)
        return 2
    return 0


def _csv_set(value: str | None) -> set[str] | None:
    return {item.strip() for item in value.split(",") if item.strip()} if value else None


def _jobs(target: str, gpu: str, apps: str | None, systems: str | None,
          percentages: str | None = None, configurations: str | None = None,
          parameters: str | None = None):
    root = _repo_root()
    config = load_experiments(root / "configs" / "experiments.yaml")
    aliases = {"single-batch": "single_batch", "multi-batch": "overall"}
    targets = (list(MAIN_EXPERIMENTS)
               if target == "main" else [aliases.get(target, target)])
    jobs = []
    for name in targets:
        jobs.extend(expand_experiment(config, name, gpu))
    jobs = filter_jobs(jobs, _csv_set(apps), _csv_set(systems))
    selected_configurations = _csv_set(configurations)
    if selected_configurations:
        jobs = [job for job in jobs if job.configuration in selected_configurations]
    selected_parameters = _csv_set(parameters)
    if selected_parameters:
        jobs = [job for job in jobs if job.parameter in selected_parameters]
    selected_pct = ({10} if target == "single-batch" else
                    {int(x) for x in _csv_set(percentages) or ()})
    if selected_pct:
        jobs = [job for job in jobs if job.target_pct in selected_pct]
    return jobs


def _plan(target: str, gpu: str, apps: str | None, systems: str | None,
          percentages: str | None = None, configurations: str | None = None,
          parameters: str | None = None) -> int:
    jobs = _jobs(target, gpu, apps, systems, percentages, configurations, parameters)
    summary = {"target": target, "gpu": gpu, "job_count": len(jobs), "mode": "dry-run"}
    print(json.dumps(summary, sort_keys=True))
    for job in jobs:
        print(json.dumps(job.to_dict(), sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ae")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the paper experiments")
    sub.add_parser("doctor", help="inspect dependencies without changing state")
    smoke = sub.add_parser("smoke", help="run the short end-to-end validation")
    smoke.add_argument("--gpu")
    smoke.add_argument("--host-profile")
    smoke.add_argument("--dry-run", action="store_true")
    smoke.add_argument("--verbose", action="store_true",
                       help="show native compiler/runtime logs instead of the progress UI")
    run = sub.add_parser("run", help="run, collect, validate, and plot an experiment")
    run.add_argument("experiment", choices=tuple(EXPERIMENTS))
    run.add_argument("--gpu")
    run.add_argument("--host-profile", help="override automatic hostname profile")
    run.add_argument("--apps", help="comma-separated app filter")
    run.add_argument("--systems", help="comma-separated system filter")
    run.add_argument("--percentages", help="comma-separated percentage filter")
    run.add_argument("--configurations", help="comma-separated configuration filter")
    run.add_argument("--parameters", help="comma-separated parameter-family filter, e.g. tau")
    run.add_argument("--result-suffix", default="", help="suffix for result files, e.g. my3090")
    run.add_argument("--resume", type=Path,
                     help="resume an interrupted build/ae_runs/<run> directory")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--verbose", action="store_true",
                     help="show native compiler/runtime logs instead of the progress UI")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        return _list()
    if args.command == "doctor":
        return _doctor()
    preflight = _runtime_preflight()
    if preflight:
        return preflight
    profile = host_profile(args.host_profile)
    try:
        gpu = select_gpu_index(args.gpu, profile.get("gpu_model"),
                               experiment=("smoke" if args.command == "smoke"
                                           else args.experiment))
    except RuntimeError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    if args.command == "smoke":
        if args.dry_run:
            return _plan("smoke", gpu, None, None)
        jobs = _jobs("smoke", gpu, None, None)
        if not args.verbose:
            show_banner("smoke")
        run_dir = execute("smoke", gpu, jobs, profile["result_suffix"],
                          **({"verbose": True} if args.verbose else {}))
        print(run_dir)
        return 0 if json.loads((run_dir / "validation.json").read_text())["status"] == "pass" else 1
    systems = args.systems
    if systems is None and profile.get("systems"):
        systems = ",".join(profile["systems"])
    result_suffix = args.result_suffix or profile["result_suffix"]
    if args.dry_run:
        return _plan(args.experiment, gpu, args.apps, systems, args.percentages,
                     args.configurations, args.parameters)
    if args.experiment == "main":
        if args.resume:
            print("ERROR: --resume applies to one experiment; resume it with its "
                  "run_<experiment>.sh wrapper", file=sys.stderr)
            return 2
        failed = []
        if not args.verbose:
            show_banner("main")
        for target in MAIN_EXPERIMENTS:
            jobs = _jobs(target, gpu, args.apps, systems, args.percentages,
                         args.configurations, args.parameters)
            if not jobs:
                print(f"[main] no jobs selected for {target}; skipping", file=sys.stderr)
                continue
            run_dir = execute(target, gpu, jobs, result_suffix,
                              **({"verbose": True} if args.verbose else {}))
            print(run_dir)
            status = json.loads((run_dir / "validation.json").read_text())["status"]
            if status not in {"pass", "component-pass"}:
                failed.append(target)
        if failed:
            print(f"ERROR: failed experiments: {', '.join(failed)}", file=sys.stderr)
            return 1
        return 0
    jobs = _jobs(args.experiment, gpu, args.apps, systems, args.percentages,
                 args.configurations, args.parameters)
    if not jobs:
        print("ERROR: job filter selected no work", file=sys.stderr)
        return 2
    if not args.verbose:
        show_banner(args.experiment)
    run_dir = execute(args.experiment, gpu, jobs, result_suffix, resume=args.resume,
                      **({"verbose": True} if args.verbose else {}))
    print(run_dir)
    return 0 if json.loads((run_dir / "validation.json").read_text())["status"] in {
        "pass", "component-pass"
    } else 1


if __name__ == "__main__":
    raise SystemExit(main())

