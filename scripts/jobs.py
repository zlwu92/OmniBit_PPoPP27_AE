"""Deterministic expansion of paper experiments into atomic jobs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Iterable


@dataclass(frozen=True)
class Job:
    job_id: str
    experiment: str
    system: str
    app: str
    target_pct: int
    input_bytes: int
    gpu: str
    configuration: str = "default"
    parameter: str = ""
    parameter_value: float | int | str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _values(value: Any, default: Iterable[Any]) -> list[Any]:
    if value == "all" or value is None:
        return list(default)
    return list(value)


def _job(**fields: Any) -> Job:
    identity = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return Job(job_id=hashlib.sha256(identity.encode()).hexdigest()[:12], **fields)


def _input_bytes(spec: dict[str, Any], system: str, app: str, pct: int,
                 default: int) -> int:
    """Resolve target-aware paper input exceptions from shared configuration."""
    value = default
    for override in spec.get("input_overrides", []):
        if override.get("system") != system:
            continue
        if override.get("apps") and app not in override["apps"]:
            continue
        if override.get("percentages") and pct not in override["percentages"]:
            continue
        value = int(override["input_bytes"])
    return value


def expand_experiment(config: dict[str, Any], name: str, gpu: str) -> list[Job]:
    reference = config["reference"]
    spec = config["experiments"][name]
    apps = _values(spec.get("apps"), reference["apps"])
    systems = list(spec.get("systems", ["omnibit"]))
    percentages = list(spec.get("percentages", reference["percentages"]))
    input_sizes = list(spec.get("input_bytes", [reference["input_bytes"]]))
    configurations = list(spec.get("configurations", ["default"]))
    jobs: list[Job] = []

    if name == "sensitivity":
        for parameter, sweep in spec["sweeps"].items():
            sweep_apps = _values(sweep.get("apps"), apps)
            for app in sweep_apps:
                for pct in percentages:
                    for value in sweep["values"]:
                        jobs.append(_job(
                            experiment=name, system="omnibit", app=app,
                            target_pct=int(pct), input_bytes=_input_bytes(
                                spec, "omnibit", app, int(pct), int(input_sizes[0])
                            ),
                            gpu=gpu, configuration="full", parameter=parameter,
                            parameter_value=value,
                        ))
        return jobs

    for system in systems:
        system_configs = configurations
        configuration_overrides = spec.get("configuration_overrides", {}).get(system, {})
        system_input_sizes = spec.get("system_input_bytes", {}).get(system, input_sizes)
        if not isinstance(system_input_sizes, list):
            system_input_sizes = [system_input_sizes]
        if name == "smoke" and system == "bitgen":
            system_configs = ["default"]
        for app in apps:
            app_configs = configuration_overrides.get(
                app, configuration_overrides.get("*", system_configs)
            )
            for pct in percentages:
                for input_bytes in system_input_sizes:
                    for configuration in app_configs:
                        jobs.append(_job(
                            experiment=name, system=system, app=app,
                            target_pct=int(pct), input_bytes=_input_bytes(
                                spec, system, app, int(pct), int(input_bytes)
                            ),
                            gpu=gpu, configuration=configuration,
                        ))
    return jobs


def filter_jobs(
    jobs: list[Job], apps: set[str] | None, systems: set[str] | None
) -> list[Job]:
    return [
        job for job in jobs
        if (not apps or job.app in apps) and (not systems or job.system in systems)
    ]
