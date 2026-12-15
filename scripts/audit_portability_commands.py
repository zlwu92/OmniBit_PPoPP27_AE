#!/usr/bin/env python3
"""Audit AE Figure 18 commands against run_multi_regex_throughput(all_pct=True)."""

from __future__ import annotations

from pathlib import Path

from .config import artifact_config, workload
from .jobs import expand_experiment
from .portability_runner import _configuration, command


def semantic(argv: list[str]) -> tuple[str, ...]:
    result: list[str] = []
    index = 1
    while index < len(argv):
        value = argv[index]
        if value in {"--ir", "--basis_dir"}:
            result.extend([value, Path(argv[index + 1]).name])
            index += 2
        elif value.endswith("run_omnibit.py"):
            result.append(Path(value).name)
            index += 1
        else:
            result.append(value)
            index += 1
    return tuple(result)


def expected(app: str) -> list[str]:
    item = workload(app)
    flags = ["--use_interleaved_rewrite_pass", "--use_rebalance"]
    if app == "Brill" and _configuration(app) == "use_model":
        flags += ["--use_mem_reuse", "--use_adaptive_cc_store",
                  "--cc_adaptive_mode", "use_model"]
    else:
        flags += ["--use_adaptive_cc_store", "--cc_adaptive_mode", "None"]
    words = "2906250" if app == "Brill" and _configuration(app) == "none" else "3125000"
    return [
        "python", "scripts/run_omnibit.py", "--run_100pct", *flags,
        "--n", words,
        "--ir", "code_0_sample_10_pct.pablo",
        "--basis_dir", item["omnibit_name"],
        "--app", item["omnibit_name"],
    ]


def main() -> int:
    jobs = expand_experiment(artifact_config(), "portability", "0")
    failures = []
    work = Path("/tmp/ae-portability-audit")
    for job in jobs:
        actual = semantic(command(job.app, job.input_bytes, work))
        wanted = semantic(expected(job.app))
        if actual != wanted:
            failures.append((job.app, job.target_pct, wanted, actual))
    print(f"portability command audit: {len(jobs) - len(failures)}/{len(jobs)} exact")
    for failure in failures[:5]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
