"""Subprocess helpers that retain output while forwarding it live."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Callable, Sequence


def run_live(
    command: Sequence[str], *, line_callback: Callable[[str], None] | None = None,
    **kwargs,
) -> subprocess.CompletedProcess[str]:
    """Capture combined output and forward each line for the outer AE UI."""
    env = dict(kwargs.pop("env", None) or os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    process = subprocess.Popen(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        **kwargs,
    )
    lines: list[str] = []
    assert process.stdout is not None
    for line in process.stdout:
        lines.append(line)
        if line_callback is not None:
            line_callback(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    process.stdout.close()
    return subprocess.CompletedProcess(command, process.wait(), "".join(lines))


def run_capture(command: Sequence[str], **kwargs) -> subprocess.CompletedProcess[str]:
    """Use live forwarding inside the AE UI and the legacy capture API elsewhere."""
    env = dict(kwargs.pop("env", None) or os.environ)
    line_callback = kwargs.pop("line_callback", None)
    if env.get("OMNIBIT_AE_LIVE") == "1":
        return run_live(command, env=env, line_callback=line_callback, **kwargs)
    completed = subprocess.run(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **kwargs,
    )
    if line_callback is not None:
        for line in completed.stdout.splitlines(keepends=True):
            line_callback(line)
    return completed
