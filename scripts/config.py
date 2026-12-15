"""Configuration loading for the reviewer-facing experiment framework."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import socket
from typing import Any


def load_experiments(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        import yaml

        data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Unsupported experiment config: {path}")
    if not isinstance(data.get("experiments"), dict):
        raise ValueError(f"Missing experiments mapping: {path}")
    workload_name = data.get("workload_config")
    if not isinstance(workload_name, str):
        raise ValueError(f"Missing workload_config: {path}")
    workloads = json.loads((path.parent / workload_name).read_text(encoding="utf-8"))
    if workloads.get("schema_version") != 1:
        raise ValueError(f"Unsupported workload config: {path.parent / workload_name}")
    data["workloads"] = workloads
    reference = data.setdefault("reference", {})
    reference["apps"] = [app["name"] for app in workloads["applications"]]
    reference["percentages"] = list(workloads["reported_percentages"])
    reference["input_bytes"] = int(workloads["input_bytes"])
    return data


@lru_cache(maxsize=1)
def artifact_config() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    return load_experiments(root / "configs" / "experiments.yaml")


def workload(name: str) -> dict[str, Any]:
    for item in artifact_config()["workloads"]["applications"]:
        if item["name"] == name:
            return item
    raise KeyError(f"unknown workload: {name}")


def runner_options(experiment: str) -> dict[str, Any]:
    return artifact_config()["runner_options"][experiment]


def host_profile(name: str | None = None) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "configs" / "hosts.yaml").read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported host profile config")
    profiles = data["profiles"]
    hostname = socket.gethostname().split(".", 1)[0]
    if name:
        if name not in profiles:
            raise KeyError(f"unknown host profile: {name}")
        selected = name
    else:
        selected = next(
            (key for key, value in profiles.items() if hostname in value.get("hostnames", [])),
            "default",
        )
    profile = dict(profiles[selected])
    profile.update({"name": selected, "hostname": hostname})
    if not profile.get("result_suffix"):
        profile["result_suffix"] = hostname
    return profile
