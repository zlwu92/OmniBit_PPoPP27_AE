# passes/mem_io_allocation_pass.py
from __future__ import annotations

import heapq
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional, Any
import re

from .base_pass import PassBase
from utils.logger import default_logger


class MemIOAllocationPass(PassBase):
    """
    Analyze fused kernels and propose I/O allocation strategies.

    Responsibilities:
      1) Build a CC__ dependency map from kernel0 so later kernels can choose
         to recompute CC outputs instead of spilling them to global memory.
      2) Compute per-kernel global-variable liveness ranges and estimate the
         maximum number of globals that must be simultaneously alive.
      3) Produce a reuse plan (slot assignment) so multiple globals can share
         a single buffer when their live ranges do not overlap.
    """

    def __init__(self, logger=None):
        super().__init__("mem-io-allocation", logger or default_logger)

    def apply(self, instrs: List[object], context: Dict) -> List[object]:
        kernel_groups: Optional[List[List[object]]] = context.get("kernel_groups")
        if not kernel_groups:
            self.logger.warn("MemIOAllocationPass: no kernel_groups in context; skipping.")
            return instrs
        context["kernel_groups"] = kernel_groups
        include_cc_in_reuse = bool(context.get("mem_reuse_include_cc", False))

        pdg_data = context.get("pdg")
        if not pdg_data or len(pdg_data) < 5:
            self.logger.warn("MemIOAllocationPass: pdg data missing; skipping.")
            return instrs

        succs, preds, def_map, uses_by_idx, uses_by_var = pdg_data[:5]
        idx_to_instr = {getattr(ins, "idx", i): ins for i, ins in enumerate(instrs)}

        report_lines: List[str] = []

        cc_map = self._extract_cc_dependency_plan(kernel_groups, idx_to_instr, report_lines)
        context["cc_recompute_plan"] = cc_map
        context["cc_dependency_chains"] = {
            name: meta.get("chain_exprs", []) for name, meta in cc_map.items()
        }

        matchstar_inputs = self._collect_matchstar_inputs(kernel_groups)
        final_outputs = self._collect_final_outputs(kernel_groups)

        global_candidates = self._determine_global_vars(
            kernel_groups, def_map, uses_by_var, final_outputs, include_cc_in_reuse
        )
        global_candidates |= set(matchstar_inputs.keys())
        global_candidates |= final_outputs

        context["allocated_global_vars"] = global_candidates
        context["mem_reuse_include_cc"] = include_cc_in_reuse
        report_lines.append(f"[MemIOAlloc] mem_reuse_include_cc={include_cc_in_reuse}")
        report_lines.append(f"[MemIOAlloc] global candidates: {sorted(global_candidates)}")

        if matchstar_inputs:
            for var in sorted(matchstar_inputs.keys()):
                report_lines.append(
                    f"[MemIOAlloc] matchstar-dependent kernels for {var}: {sorted(matchstar_inputs[var])}"
                )
                
        live_ranges, kernel_globals = self._compute_global_live_ranges(
            kernel_groups,
            def_map,
            uses_by_var,
            global_candidates,
            report_lines,
            matchstar_inputs,
            final_outputs,
            include_cc_in_reuse,
        )
        (
            max_concurrent,
            slot_assignment,
            kernel_slot_usage,
        ) = self._assign_reuse_slots(kernel_groups, live_ranges)

        context["global_live_ranges"] = live_ranges
        context["kernel_global_usage"] = kernel_globals
        context["max_concurrent_globals"] = max_concurrent
        context["global_var_slots"] = slot_assignment
        context["kernel_slot_usage"] = kernel_slot_usage

        self._log_summary(
            max_concurrent,
            slot_assignment,
            kernel_globals,
            live_ranges,
            kernel_groups,
            report_lines,
        )
        self._flush_report(report_lines, context)
        return context

    # ------------------------------------------------------------------ #
    # CC dependency analysis
    # ------------------------------------------------------------------ #

    def _extract_cc_dependency_plan(
        self,
        kernel_groups: List[List[object]],
        idx_to_instr: Dict[int, object],
        report_lines: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Inspect kernel0 to recover each CC__'s dependency chain. Later kernels
        can consult this dictionary to decide whether recomputation is cheaper
        than spilling intermediate CC values.
        """
        plan: Dict[str, Dict[str, Any]] = {}
        if not kernel_groups or not kernel_groups[0]:
            return plan

        first_kernel = kernel_groups[0]
        basis_pattern = re.compile(r"basis(?:\[(\d+)\]|(\d+))")

        for inst in first_kernel:
            lhs = getattr(inst, "lhs", "")
            # skip CC__ outputs
            if not (lhs and lhs.startswith("CC__")):
                continue
            dependency_chain = getattr(inst, "dependency_chain", None)
            if not dependency_chain:
                continue

            raw_producers: List[Dict[str, Any]] = []
            dep_indices: Set[int] = set()
            raw_chain_exprs: List[Dict[str, Any]] = []
            cc_basis: Set[int] = set()
            seen_indices: Set[int] = set()
            for node in dependency_chain:
                idx = node.get("idx")
                if idx is None:
                    continue
                if idx in seen_indices:
                    continue
                seen_indices.add(idx)
                dep_indices.add(idx)
                full_inst = idx_to_instr.get(idx)
                lhs_name = getattr(full_inst, "lhs", node.get("lhs"))
                rhs_expr = getattr(full_inst, "rhs", "")
                rhs_basis: Set[int] = set()
                for match in basis_pattern.finditer(rhs_expr):
                    val = match.group(1) or match.group(2)
                    if val is not None:
                        idx_int = int(val)
                        rhs_basis.add(idx_int)
                        cc_basis.add(idx_int)
                raw_chain_exprs.append(
                    {
                        "idx": idx,
                        "lhs": lhs_name,
                        "rhs": rhs_expr,
                        "basis": sorted(rhs_basis),
                    }
                )
                raw_producers.append(
                    {
                        "idx": idx,
                        "lhs": lhs_name,
                        "rhs": rhs_expr,
                        "op": node.get("op_detail") or node.get("op"),
                        "deps": list(node.get("deps", []) or []),
                        "inst": full_inst,
                    }
                )

            producers = sorted(raw_producers, key=lambda item: item.get("idx", 0))
            chain_exprs = sorted(raw_chain_exprs, key=lambda item: item.get("idx", 0))

            plan[lhs] = {
                "producers": producers,
                "producer_indices": dep_indices,
                "root_idx": dependency_chain[-1].get("idx"),
                "chain_exprs": chain_exprs,
                "basis_inputs": sorted(cc_basis),
            }
        for cc_name, meta in plan.items():
            report_lines.append(f"[MemIOAlloc] {cc_name} dependency chain:")
            for node in meta["producers"]:
                report_lines.append(
                    f"    [{node.get('idx')}] {node.get('lhs')} = {node.get('rhs')} "
                    f"(op={node.get('op')}, deps={node.get('deps')})"
                )
        report_lines.append(
            f"MemIOAllocationPass: captured dependency plans for {len(plan)} CC outputs."
        )
        return plan

    # ------------------------------------------------------------------ #
    # Global variable liveness + reuse
    # ------------------------------------------------------------------ #

    def _determine_global_vars(
        self,
        kernel_groups: List[List[object]],
        def_map: Dict[str, int],
        uses_by_var: Dict[str, List[int]],
        final_outputs: Optional[Set[str]] = None,
        include_cc_in_reuse: bool = False,
    ) -> Set[str]:
        idx_to_kernel: Dict[int, int] = {}
        for gid, kernel in enumerate(kernel_groups):
            for ins in kernel:
                idx = getattr(ins, "idx", None)
                if idx is not None:
                    idx_to_kernel[idx] = gid
        global_set: Set[str] = set()
        for var, def_idx in def_map.items():
            if var.startswith("CC__") and not include_cc_in_reuse:
                continue
            def_gid = idx_to_kernel.get(def_idx, 0)
            for use_idx in uses_by_var.get(var, []):
                use_gid = idx_to_kernel.get(use_idx)
                if use_gid is not None and use_gid > def_gid:
                    global_set.add(var)
                    break
        return global_set

    def _collect_matchstar_inputs(
        self, kernel_groups: List[List[object]]
    ) -> Dict[str, Set[int]]:
        """
        Identify MatchStar inputs that must remain live across kernels.
        Returns var -> set of kernel ids where it feeds a MatchStar.
        """
        matchstar_inputs: Dict[str, Set[int]] = {}
        for gid, kernel in enumerate(kernel_groups):
            for ins in kernel:
                rhs = getattr(ins, "rhs", "") or ""
                # if "MatchStar" not in rhs:
                #     continue
                # uses = getattr(ins, "uses", None) or []
                # for name in uses:
                #     if not name or name.startswith("CC__"):
                #         continue
                #     matchstar_inputs.setdefault(name, set()).add(gid)
                if "MatchStar" in rhs:
                    uses = getattr(ins, "uses", None) or []
                    for name in uses:
                        if not name or name.startswith("CC__"):
                            continue
                        matchstar_inputs.setdefault(name, set()).add(gid)
                io = getattr(ins, "kernel_io", None) or {}
                for dep in io.get("matchstar_deps", []) or []:
                    for name in list(dep.get("inputs") or dep.get("args") or []):
                        if not name or name.startswith("CC__"):
                            continue
                        matchstar_inputs.setdefault(name, set()).add(gid)
        return matchstar_inputs

    def _collect_final_outputs(
        self, kernel_groups: List[List[object]]
    ) -> Set[str]:
        """
        Only treat the final program outputs (last instruction(s) of the final kernel)
        as mandatory globals.
        """
        final_outputs: Set[str] = set()
        if not kernel_groups:
            return final_outputs
        last_kernel = kernel_groups[-1]
        if not last_kernel:
            return final_outputs
        last_inst = last_kernel[-1]
        lhs = getattr(last_inst, "lhs", None)
        if lhs:
            final_outputs.add(lhs)
        return final_outputs

    def _compute_global_live_ranges(
        self,
        kernel_groups: List[List[object]],
        def_map: Dict[str, int],
        uses_by_var: Dict[str, List[int]],
        allocated_globals: Set[str],
        report_lines: List[str],
        matchstar_inputs: Optional[Dict[str, Set[int]]] = None,
        final_outputs: Optional[Set[str]] = None,
        include_cc_in_reuse: bool = False,
    ) -> Tuple[Dict[str, Tuple[int, int]], Dict[int, Set[str]]]:
        idx_to_kernel: Dict[int, int] = {}
        for gid, kernel in enumerate(kernel_groups):
            for ins in kernel:
                idx = getattr(ins, "idx", None)
                if idx is not None:
                    idx_to_kernel[idx] = gid

        live_ranges: Dict[str, Tuple[int, int]] = {}
        kernel_globals: Dict[int, Set[str]] = {gid: set() for gid in range(len(kernel_groups))}

        var_order: List[str] = []
        final_outputs = final_outputs or set()
        last_kernel_id = len(kernel_groups) - 1
        finals = final_outputs or set()

        for var, def_idx in def_map.items():
            if var.startswith("CC__") and not include_cc_in_reuse and var not in final_outputs:
                continue
            var_order.append(var)
            start_gid = idx_to_kernel.get(def_idx, 0)
            end_gid = start_gid
            for user_idx in uses_by_var.get(var, []):
                use_gid = idx_to_kernel.get(user_idx)
                if use_gid is None:
                    continue
                end_gid = max(end_gid, use_gid)
            extra_gids = matchstar_inputs.get(var, set()) if matchstar_inputs else set()
            for gid in extra_gids:
                # end_gid = max(end_gid, min(gid + 1, len(kernel_groups) - 1))
                end_gid = max(end_gid, gid)
            if var in finals:
                end_gid = max(end_gid, last_kernel_id)
            if var in allocated_globals and (start_gid < end_gid or var in finals):
                live_ranges[var] = (start_gid, end_gid)
                for gid in range(start_gid, end_gid + 1):
                    kernel_globals.setdefault(gid, set()).add(var)
        last_kernel_id = len(kernel_groups) - 1
        finals = final_outputs or set()
        order_map, _ = self._compute_var_order(live_ranges, kernel_groups)
        for gid, globals_set in kernel_globals.items():
            ordered = sorted(
                globals_set,
                key=lambda v: order_map.get(v, (gid, 0)),
            )
            report_lines.append(f"[MemIOAlloc] kernel {gid} live globals: {ordered}")
        for var, (start, end) in list(live_ranges.items()):
            if (
                start == end == last_kernel_id
                and var not in finals
                and var not in (matchstar_inputs or {})
            ):
                kernel_globals.get(last_kernel_id, set()).discard(var)
                del live_ranges[var]
                continue
            report_lines.append(f"[MemIOAlloc] {var} live range: [{start}, {end}]")

        return live_ranges, kernel_globals

    def _assign_reuse_slots(
        self,
        kernel_groups: List[List[object]],
        live_ranges: Dict[str, Tuple[int, int]],
    ) -> Tuple[int, Dict[str, int], Dict[int, List[Dict[str, Any]]]]:
        """
        Walk kernels sequentially; assign/recycle slots in the exact order
        variables become live. This mirrors the user's requirement that slot
        allocation follow kernel/instruction order.
        """
        if not live_ranges:
            return 0, {}, {}

        order_map, _ = self._compute_var_order(live_ranges, kernel_groups)
        start_events: Dict[int, List[str]] = defaultdict(list)
        end_events: Dict[int, List[str]] = defaultdict(list)
        for var, (start, end) in live_ranges.items():
            start_events[start].append(var)
            end_events[end].append(var)

        free_slots: List[int] = []
        active: Dict[str, int] = {}
        assignment: Dict[str, int] = {}
        kernel_slot_usage: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        slot_history: Dict[int, Optional[str]] = {}
        next_slot = 0
        max_concurrent = 0

        for gid in range(len(kernel_groups)):
            for var in sorted(
                start_events.get(gid, []),
                key=lambda v: order_map.get(v, (gid, 0)),
            ):
                if free_slots:
                    slot_id = heapq.heappop(free_slots)
                else:
                    slot_id = next_slot
                    next_slot += 1
                reused_from = slot_history.get(slot_id)
                assignment[var] = slot_id
                active[var] = slot_id
                kernel_slot_usage[gid].append(
                    {
                        "var": var,
                        "slot": slot_id,
                        "reused": reused_from is not None,
                        "from": reused_from,
                    }
                )
                max_concurrent = max(max_concurrent, len(active))

            for var in sorted(
                end_events.get(gid, []),
                key=lambda v: order_map.get(v, (gid, 0)),
            ):
                slot_id = active.pop(var, None)
                if slot_id is not None:
                    heapq.heappush(free_slots, slot_id)
                    slot_history[slot_id] = var

        return max_concurrent, assignment, kernel_slot_usage

    def _compute_var_order(
        self,
        live_ranges: Dict[str, Tuple[int, int]],
        kernel_groups: List[List[object]],
    ) -> Tuple[Dict[str, Tuple[int, int]], List[str]]:
        """
        Produce a deterministic ordering for globals, based on the first
        kernel/instruction where they appear. Returned value is both a map
        used for sorting and the explicit ordered list.
        """
        order_map: Dict[str, Tuple[int, int]] = {}
        ordered_vars: List[str] = []
        counter = 0
        for gid, kernel in enumerate(kernel_groups):
            for ins in kernel:
                names: List[str] = []
                lhs = getattr(ins, "lhs", None)
                if lhs:
                    names.append(lhs)
                uses = getattr(ins, "uses", []) or []
                for u in uses:
                    names.append(u)
                for name in names:
                    if name in live_ranges and name not in order_map:
                        order_map[name] = (gid, counter)
                        ordered_vars.append(name)
                        counter += 1

        for var in live_ranges:
            if var not in order_map:
                order_map[var] = (len(kernel_groups), counter)
                ordered_vars.append(var)
                counter += 1
        return order_map, ordered_vars

    def _log_summary(
        self,
        max_concurrent: int,
        slot_assignment: Dict[str, int],
        kernel_globals: Dict[int, Set[str]],
        live_ranges: Dict[str, Tuple[int, int]],
        kernel_groups: List[List[object]],
        report_lines: List[str],
    ) -> None:
        order_map, ordered_vars = self._compute_var_order(live_ranges, kernel_groups)
        for gid, vars_set in kernel_globals.items():
            ordered = sorted(
                vars_set,
                key=lambda v: order_map.get(v, (gid, 0)),
            )
            report_lines.append(
                f"[MemIOAllocation] kernel={gid} requires globals={ordered}"
            )
        report_lines.append("[MemIOAllocation] slot assignment:")
        for var in ordered_vars:
            if var in slot_assignment:
                report_lines.append(f"{var} -> slot {slot_assignment[var]}")
        
        total_globals = len(live_ranges)
        report_lines.append(
            "[MemIOAllocation] globals summary: "
            f"{total_globals} tracked vars -> reuse within {max_concurrent} slots."
        )
        self.logger.info(
            f"[MemIOAllocation] globals summary: "
            f"{total_globals} tracked vars -> reuse within {max_concurrent} slots."
        )

    def _flush_report(self, lines: List[str], context: Dict) -> None:
        if not lines:
            return
        out_path = context.get("mem_io_report_path")
        path = Path(out_path) if out_path else Path("results/mem_io_allocation.log")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        self.logger.info(f"[MemIOAlloc] report written to {path}")
