"""
Hoist loop-body variable declarations out of the top-level tid loop.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable, Optional

from utils.logger import default_logger


DECL_RE = re.compile(
    r"^(?P<indent>\s*)(?P<type>(?:unsigned\s+)?(?:int|uint32_t))\s+"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<expr>[^;]*?)\s*;"
    r"(?P<trail>\s*//.*)?$"
)


class KernelLoopHoistPass:
    def __init__(self, logger=default_logger) -> None:
        self.logger = logger

    def apply(self, kernels_dir: Path, kernel_ids: Optional[Iterable[int]] = None) -> None:
        kernels_path = Path(kernels_dir)
        if not kernels_path.exists():
            self.logger.warn(f"[KernelHoist] kernels_dir not found: {kernels_path}")
            return
        ids = set(kernel_ids) if kernel_ids is not None else None
        for cu in sorted(p for p in kernels_path.glob("*.cu") if p.is_file()):
            if ids is not None:
                m = re.search(r"_(\d+)\.cu$", cu.name)
                if not m or int(m.group(1)) not in ids:
                    continue
            self._rewrite_file(cu)

    def _rewrite_file(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        out_lines: list[str] = []
        i = 0
        changed = False
        while i < len(lines):
            line = lines[i]
            if "for (int tid" in line:
                loop_start = i
                depth = 0
                j = i
                while j < len(lines):
                    depth += lines[j].count("{") - lines[j].count("}")
                    if j > loop_start and depth == 0:
                        break
                    j += 1
                loop_end = j if j < len(lines) else len(lines) - 1
                loop_lines = lines[loop_start:loop_end + 1]
                new_loop_lines, loop_changed = self._hoist_in_loop(loop_lines)
                out_lines.extend(new_loop_lines)
                changed = changed or loop_changed
                i = loop_end + 1
            else:
                out_lines.append(line)
                i += 1
        if changed:
            path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            self.logger.info(f"[KernelHoist] Updated {path}")

    def _hoist_in_loop(self, loop_lines: list[str]) -> tuple[list[str], bool]:
        loop_indent = re.match(r"^(\s*)", loop_lines[0]).group(1)
        depth = 0
        hoisted: list[str] = []
        seen: set[str] = set()
        new_lines: list[str] = []
        changed = False
        for line in loop_lines:
            depth_before = depth
            match = None
            if depth_before == 1:
                match = DECL_RE.match(line)
            if match:
                name = match.group("name")
                if name not in seen:
                    hoisted.append(f"{loop_indent}{match.group('type')} {name};")
                    seen.add(name)
                indent = match.group("indent")
                expr = match.group("expr").strip()
                trail = match.group("trail") or ""
                line = f"{indent}{name} = {expr};{trail}"
                changed = True
            new_lines.append(line)
            depth += line.count("{") - line.count("}")
        if hoisted:
            return hoisted + new_lines, True
        return new_lines, changed
