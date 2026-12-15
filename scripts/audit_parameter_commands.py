#!/usr/bin/env python3
"""Audit AE sensitivity/scalability argv against the submitted producers."""

from __future__ import annotations

from pathlib import Path

from .config import artifact_config, workload
from .jobs import expand_experiment
from .parameter_runner import command


def logical(argv: list[str]) -> list[str]:
    result = ["<python>", "<runner>"]
    index = 2
    while index < len(argv):
        token = argv[index]
        if token == "--ir":
            path = Path(argv[index + 1]); result += [token, f"{path.parent.name}/{path.name}"]; index += 2
        elif token == "--basis_dir":
            result += [token, Path(argv[index + 1]).name]; index += 2
        elif token == "--use_memreuse":
            result.append("--use_mem_reuse"); index += 1
        else:
            result.append(token); index += 1
    return result


def original(job) -> list[str]:
    item = workload(job.app); tag = item["omnibit_name"]
    if job.experiment == "scalability" and job.input_bytes == 100_000_000:
        return [
            "python", "-m", "scripts.overall_runner",
            "--system", "omnibit", "--app", job.app,
            "--experiment", "single-batch", "--target-pct", "10",
            "--configuration", "x4" if job.app == "Brill" else "default",
            "--input-bytes", "100000000", "--work-dir", "<work>",
        ]
    flags = ["--use_interleaved_rewrite_pass", "--use_rebalance", "--use_adaptive_cc_store"]
    if job.experiment == "sensitivity" and job.parameter == "tau":
        flags += ["--cc_adaptive_mode", "use_model", "--opt3_chain_eta",
                  "0" if job.app == "Brill" else "20",
                  "--cc_basis_load_threshold", str(job.parameter_value)]
    else:
        flags += ["--cc_adaptive_mode", "None"]
        if job.experiment == "sensitivity":
            flags += ["--opt3_chain_eta", str(job.parameter_value)]
    # Frozen Brill sensitivity rows have the no-reuse 22.1125 GB estimate;
    # the later legacy-spelling branch in run_configs.py was not their producer.
    pct = 20 if job.experiment == "sensitivity" else 10
    cmd = ["python", "scripts/run_gParBit.py", *flags, "--n", str(job.input_bytes // 32),
           "--ir", f"../BitGen/.tmp1/samples/{tag}/code_0_sample_{pct}_pct.pablo",
           "--basis_dir", f"../BitGen/.basis/{tag}"]
    if job.experiment == "sensitivity":
        cmd += ["--app", tag]
    return cmd


def corrected_scalability(job) -> list[str]:
    """Reference for the finalized, intentionally corrected AE workload.

    The submitted producer ran one 10% IR for 5--40 MB and copied an unrelated
    ten-shard single-batch mean into its 100 MB column.  The finalized AE
    instead runs the same ten-shard full configuration at every input size, so
    exact argv equality to that legacy producer is neither expected nor a
    useful correctness criterion.
    """
    item = workload(job.app)
    tag = item["omnibit_name"]
    flags = ["--use_interleaved_rewrite_pass", "--use_rebalance"]
    if job.app == "Brill":
        flags += ["--use_mem_reuse", "--use_adaptive_cc_store",
                  "--cc_adaptive_mode", "use_model"]
    else:
        flags += ["--use_adaptive_cc_store", "--cc_adaptive_mode", "None"]
    return [
        "python", "scripts/run_omnibit.py", *flags,
        "--n", str(job.input_bytes // 32),
        "--ir", f"data/omnibit/pablo/{tag}/code_0_sample_10_pct.pablo",
        "--basis_dir", f"data/omnibit/basis/{tag}",
        "--run_100pct", "--app", tag,
    ]


def main() -> int:
    config = artifact_config()
    failed = False
    for experiment in ("sensitivity", "scalability"):
        jobs = expand_experiment(config, experiment, "0")
        matched = 0; exceptions = []; documented = []
        for job in jobs:
            ae = command(job.experiment, job.app, job.input_bytes, job.parameter,
                         str(job.parameter_value), Path("/ae-work"))
            expected = (original(job) if experiment == "sensitivity"
                        else corrected_scalability(job))
            if logical(ae) == logical(expected):
                matched += 1
            else:
                exceptions.append(f"{job.app}/{job.input_bytes}")
        label = ("submitted-command exact"
                 if experiment == "sensitivity"
                 else "final corrected-policy exact")
        print(f"{experiment}: {matched}/{len(jobs)} {label}; "
              f"documented={documented}; exceptions={exceptions}")
        failed |= bool(exceptions)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
