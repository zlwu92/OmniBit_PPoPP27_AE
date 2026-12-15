"""Small dependency-free terminal UI for reviewer-facing AE runs."""

from __future__ import annotations

import os
import re
import sys


RESET = "\033[0m"
BOLD = "\033[1m"
NAVY = "\033[38;5;25m"
CYAN = "\033[38;5;45m"
GREEN = "\033[38;5;40m"
DIM = "\033[2m"

LOGO = (
    "  ██████╗ ███╗   ███╗███╗   ██╗██╗██████╗ ██╗████████╗\n"
    " ██╔═══██╗████╗ ████║████╗  ██║██║██╔══██╗██║╚══██╔══╝\n"
    " ██║   ██║██╔████╔██║██╔██╗ ██║██║██████╔╝██║   ██║   \n"
    " ██║   ██║██║╚██╔╝██║██║╚██╗██║██║██╔══██╗██║   ██║   \n"
    " ╚██████╔╝██║ ╚═╝ ██║██║ ╚████║██║██████╔╝██║   ██║   \n"
    "  ╚═════╝ ╚═╝     ╚═╝╚═╝  ╚═══╝╚═╝╚═════╝ ╚═╝   ╚═╝   "
)

STAGES = (
    "IR analysis",
    "Optimization passes",
    "Code generation",
    "Compile binary",
    "Execute",
)

STAGE_PATTERNS = (
    (0, re.compile(r"parsing ir|pdg construction|cfg construction|liveness analysis|load(?:ing)? ir", re.I)),
    (1, re.compile(r"scheduler|\bpass\b|rewrite|rebalance|partition|memioallocation|layering", re.I)),
    (2, re.compile(r"codegen|code gen|generat(?:e|ing|ed).*(?:kernel|host|cuda)|cmakelists", re.I)),
    (3, re.compile(r"\bcmake\b|\bninja\b|\bnvcc\b|\bmake(?:\[|:|\s)|build(?:ing)?|linking|compil", re.I)),
    (4, re.compile(r"throughput|timing data|kernel launch|run_regex|execut(?:e|ing)|warmup", re.I)),
)


def _color(text: str, code: str, enabled: bool) -> str:
    return f"{code}{text}{RESET}" if enabled else text


def show_banner(experiment: str) -> None:
    """Print the reviewer banner once, immediately before a real run."""
    color = sys.stdout.isatty() and os.environ.get("TERM", "") != "dumb"
    print(_color(LOGO, NAVY + BOLD, color))
    print(_color("        Scalable Bitstream Execution on GPUs", CYAN + BOLD, color))
    print(_color(f"        Artifact Evaluation · {experiment}", DIM, color), flush=True)


class ProgressDisplay:
    """Render one quiet progress line while preserving full output in raw logs."""

    def __init__(self, target: str, total: int, enabled: bool = True) -> None:
        self.target = target
        self.total = max(total, 1)
        self.enabled = enabled
        self.tty = enabled and sys.stdout.isatty() and os.environ.get("TERM", "") != "dumb"
        self.completed = 0
        self.stage = 0
        self.label = "Preparing"
        self.job = ""
        self._last_plain = ""
        self._ticks = 0

    def start_job(self, job_id: str) -> None:
        self.stage, self.label, self.job = 0, STAGES[0], job_id
        self._render(force=True)

    def feed(self, line: str) -> None:
        if not self.enabled:
            return
        detected = None
        for stage, pattern in STAGE_PATTERNS:
            if pattern.search(line):
                detected = stage
        changed = detected is not None and detected > self.stage
        if changed:
            self.stage = detected
            self.label = STAGES[detected]
        self._ticks += 1
        if changed or self._ticks % 12 == 0:
            self._render(force=changed)

    def finish_job(self, ok: bool) -> None:
        self.completed += 1
        self.stage = len(STAGES) - 1
        self.label = "Completed" if ok else "Failed (continuing)"
        self._render(force=True)

    def activity(self, label: str, fraction: float) -> None:
        self.completed = self.total
        self.label = label
        self.stage = len(STAGES) - 1
        self._render(force=True, override=fraction)

    def finish(self, ok: bool) -> None:
        if not self.enabled:
            return
        self.label = "Complete" if ok else "Completed with failures"
        self._render(force=True, override=1.0)
        if self.tty:
            print()

    def _fraction(self) -> float:
        within = self.stage / len(STAGES)
        return min(0.90, 0.90 * (self.completed + within) / self.total)

    def _render(self, force: bool = False, override: float | None = None) -> None:
        if not self.enabled:
            return
        fraction = self._fraction() if override is None else override
        width = 28
        filled = min(width, round(width * fraction))
        bar = "█" * filled + "░" * (width - filled)
        percent = round(fraction * 100)
        job = f" · {self.job}" if self.job and fraction < .91 else ""
        plain = f"[{bar}] {percent:3d}% · {self.label}{job}"
        if self.tty:
            rendered_bar = _color("█" * filled, GREEN, True) + _color(
                "░" * (width - filled), DIM, True
            )
            stage = _color(self.label, CYAN + BOLD, True)
            sys.stdout.write(f"\r\033[2K[{rendered_bar}] {percent:3d}% · {stage}{job}")
            sys.stdout.flush()
        elif force and plain != self._last_plain:
            print(plain, flush=True)
            self._last_plain = plain
