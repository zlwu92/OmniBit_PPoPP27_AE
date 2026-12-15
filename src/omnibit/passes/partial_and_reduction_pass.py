# passes/partial_and_reduction_pass.py
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .base_pass import PassBase
from utils.ir_types import IRInstruction
from utils.logger import default_logger


class PartialAndReductionPass(PassBase):
    """
    Reduce cross-kernel global vars by introducing partial AND reductions.

    For a pure AND-chain instruction like:
        m14 = (a & b & c & d)
    if operands come from multiple kernels, we build partial ANDs per kernel:
        tmp_k = (a & b)         (in kernel k)
        m14 = (tmp_k & c & d)   (in m14's kernel)

    This keeps the kernel count unchanged while reducing the number of
    globals that must cross kernels.
    """

    def __init__(self, logger=None) -> None:
        super().__init__("partial-and-reduction", logger or default_logger)

    def apply(self, instrs: List[object], context: Dict | None = None) -> Dict:
        context = context or {}
        non_mutating = bool(context.get("non_mutating", False))
        assign = (
            context.get("sync_partition_rebalance")
            or context.get("sync_partition_longest_path")
            or context.get("sync_partition_assignment")
        )
        if not assign:
            self.logger.info("[PartialAndReduction] No assignment provided; skipping.")
            return context

        def_map: Dict[str, int] = {}
        for ins in instrs:
            lhs = getattr(ins, "lhs", "")
            if lhs:
                def_map[lhs] = getattr(ins, "idx", None)

        new_instrs: List[object] = []
        new_assign = dict(assign)
        next_new_idx = -1
        log_lines: List[str] = []

        for ins in instrs:
            lhs = getattr(ins, "lhs", "")
            rhs = getattr(ins, "rhs", "")
            idx = getattr(ins, "idx", None)
            if idx is None or not self._is_and_chain(rhs):
                new_instrs.append(ins)
                continue

            ins_kernel = assign.get(idx)
            if ins_kernel is None:
                new_instrs.append(ins)
                continue

            operands = self._extract_vars_ordered(rhs)
            if len(operands) < 2:
                new_instrs.append(ins)
                continue

            groups: Dict[int, List[str]] = defaultdict(list)
            for var in operands:
                def_idx = def_map.get(var)
                var_kernel = assign.get(def_idx, ins_kernel) if def_idx is not None else ins_kernel
                groups[var_kernel].append(var)

            replacements: Dict[int, str] = {}
            for k, vars_in_k in sorted(groups.items()):
                if k == ins_kernel or len(vars_in_k) < 2:
                    continue
                tmp_name = f"{lhs}_and_k{k}_{abs(next_new_idx)}"
                tmp_rhs = "(" + " & ".join(vars_in_k) + ")"
                tmp_ins = IRInstruction(tmp_name, tmp_rhs, next_new_idx)
                tmp_ins.kernel_group = k
                new_assign[next_new_idx] = k
                next_new_idx -= 1
                new_instrs.append(tmp_ins)
                replacements[k] = tmp_name
                log_lines.append(
                    f"[PartialAndReduction] {tmp_name} = {tmp_rhs} (kernel {k})"
                )

            if replacements:
                new_ops: List[str] = []
                seen: Set[str] = set()
                for var in operands:
                    def_idx = def_map.get(var)
                    var_kernel = assign.get(def_idx, ins_kernel) if def_idx is not None else ins_kernel
                    if var_kernel in replacements:
                        tmp = replacements[var_kernel]
                        if tmp not in seen:
                            new_ops.append(tmp)
                            seen.add(tmp)
                        continue
                    if var not in seen:
                        new_ops.append(var)
                        seen.add(var)
                new_rhs = "(" + " & ".join(new_ops) + ")"
                if non_mutating:
                    new_ins = IRInstruction(lhs, new_rhs, idx)
                    if hasattr(ins, "kernel_group"):
                        new_ins.kernel_group = getattr(ins, "kernel_group")
                    new_instrs.append(new_ins)
                else:
                    ins.rhs = new_rhs
                    new_instrs.append(ins)
                log_lines.append(
                    f"[PartialAndReduction] {lhs} rewritten to {new_rhs} (kernel {ins_kernel})"
                )
            else:
                new_instrs.append(ins)

        log_path = Path("logs/partial_and_reduction.log")
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_lines:
                log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        except Exception as exc:
            self.logger.warn(f"[PartialAndReduction] Failed to write log: {exc}")

        context["partial_and_reduction_instrs"] = new_instrs
        context["partial_and_reduction_assign"] = new_assign
        return context

    def _is_and_chain(self, rhs: str) -> bool:
        if rhs is None:
            return False
        if "pablo." in rhs or "Advance" in rhs or "MatchStar" in rhs:
            return False
        if "|" in rhs or "~" in rhs or "?" in rhs:
            return False
        return "&" in rhs

    def _extract_vars_ordered(self, rhs: str) -> List[str]:
        import re

        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rhs or "")
        skip = {"pablo", "Advance", "MatchStar", "True", "False"}
        out: List[str] = []
        seen: Set[str] = set()
        for t in tokens:
            if t in skip:
                continue
            if t not in seen:
                out.append(t)
                seen.add(t)
        return out
