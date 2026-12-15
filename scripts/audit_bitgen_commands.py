#!/usr/bin/env python3
"""Verify that AE BitGen single-batch jobs invoke the original experiment semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


CORE = (
    "bitgen/from_icgrep.py",
    "scripts/run_bitgen.py",
    "scripts/run_config.py",
    "scripts/run_config.sh",
    "configs/app/full/app_full.yaml",
    "configs/exec/exec_tune_best_arpg_1input.yaml",
)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _app(rows: list[dict], name: str) -> dict:
    aliases = {"Bro": "Bro217"}
    wanted = aliases.get(name, name)
    return next(row for row in rows if row["name"] == wanted)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--ae", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    hashes = []
    for relative in CORE:
        original = _hash(args.original / relative)
        packaged = _hash(args.ae / "baseline/BitGen" / relative)
        hashes.append({"file": relative, "original": original,
                       "ae": packaged, "equal": original == packaged})

    source_apps = yaml.safe_load(
        (args.original / "configs/app/full/app_full.yaml").read_text()
    )["apps"]
    source_exec = yaml.safe_load(
        (args.original / "configs/exec/exec_tune_best_arpg_1input.yaml").read_text()
    )
    jobs = []
    work = args.run_dir / "work/overall/bitgen"
    for command_path in sorted(work.glob("*/stage-*/command.json")):
        record = json.loads(command_path.read_text())
        app = command_path.parents[1].name
        stage = int(command_path.parent.name.removeprefix("stage-"))
        argv = record["argv"]
        app_cfg = yaml.safe_load(Path(argv[1]).read_text())
        exec_cfg = yaml.safe_load(Path(argv[2]).read_text())
        regex = Path(argv[3])
        expected_app = _app(source_apps, app)
        actual_app = app_cfg["apps"][0]
        expected_scheme = [row for row in source_exec["schemes"]
                           if expected_app["name"] in row.get("app", [])]
        actual_scheme = [row for row in exec_cfg["schemes"]
                         if expected_app["name"] in row.get("app", [])]
        checks = {
            "wrapper": Path(argv[0]).name == "run_config.sh",
            "one_app": len(app_cfg["apps"]) == 1,
            "app_record": actual_app == expected_app,
            "common_params": exec_cfg["common_params"] == source_exec["common_params"],
            "scheme": actual_scheme == expected_scheme and len(actual_scheme) == 1,
            "regex": regex.name.endswith(f".{stage}pct"),
        }
        jobs.append({"app": app, "stage_pct": stage, "checks": checks,
                     "equal": all(checks.values()), "command": argv})

    report = {
        "schema_version": 1,
        "core_files": hashes,
        "jobs": jobs,
        "ok": bool(jobs) and all(row["equal"] for row in hashes + jobs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    print(f"core={len(hashes)}, jobs={len(jobs)}, ok={report['ok']}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
