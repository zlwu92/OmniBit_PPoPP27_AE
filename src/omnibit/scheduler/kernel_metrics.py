from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

from utils.logger import default_logger
import os
import re

class KernelMetricsReporter:
    """
    Collects per-kernel metrics (estimated register usage, globals that must spill to
    memory) and persists them as CSV for later analysis/comparison across fusion
    strategies.
    """

    def __init__(self, csv_path: str = "results/kernel_metrics.csv", logger=None):
        self.csv_path = Path(csv_path)
        self.logger = logger or default_logger

    def collect(
        self,
        kernels: List[List[object]],
        instrs: List[object],
        pdg_data,
        liveness_ctx: Optional[Dict],
        strategy: str,
    ) -> None:
        if not kernels:
            return

        unpacked = self._unpack_pdg(pdg_data) if pdg_data is not None else None
        if unpacked is not None:
            succs, preds, def_map, uses_by_idx, uses_by_var = unpacked
            force_all_globals = False
        else:
            def_map, uses_by_idx, uses_by_var = self._build_simple_def_use(instrs)
            succs = preds = {}
            force_all_globals = True if pdg_data is None else False
        # Disabled advance958_debug.log logging.
        # try:
        #     log_path = Path("logs/advance958_debug.log")
        #     log_path.parent.mkdir(parents=True, exist_ok=True)
        #     for ins in instrs:
        #         lhs = getattr(ins, "lhs", "") or ""
        #         rhs_raw = getattr(ins, "rhs", "") or ""
        #         if lhs == "advance958" or "pablo.Advance(1, 1)" in rhs_raw or "pablo.Advance(1,1)" in rhs_raw:
        #             idx = getattr(ins, "idx", None)
        #             lines = [
        #                 "[kernel_metrics.collect][pdg_unpack]",
        #                 f"strategy={strategy}",
        #                 f"pdg_data_is_none={pdg_data is None}",
        #                 f"idx={idx}",
        #                 f"lhs={lhs}",
        #                 f"rhs={rhs_raw}",
        #                 f"uses_attr={list(getattr(ins, 'uses', []) or [])}",
        #                 f"uses_by_idx={list(uses_by_idx.get(idx, []))}",
        #                 "",
        #             ]
        #             with log_path.open("a", encoding="utf-8") as handle:
        #                 handle.write("\n".join(lines) + "\n")
        # except Exception:
        #     pass

        live_in = (liveness_ctx or {}).get("live_in", {}) if liveness_ctx else {}
        live_out = (liveness_ctx or {}).get("live_out", {}) if liveness_ctx else {}
        has_liveness = bool(live_in or live_out)

        idx_to_instr = {getattr(ins, "idx", i): ins for i, ins in enumerate(instrs)}
        idx_to_kernel: Dict[int, int] = {}
        for gid, kernel in enumerate(kernels):
            for ins in kernel:
                idx = getattr(ins, "idx", None)
                if idx is not None:
                    idx_to_kernel[idx] = gid

        reg_counts: List[int] = []
        kernel_global_vars: Dict[int, Set[str]] = {}
        allocated_global_vars: Set[str] = set()

        final_kernel_idx = len(kernels) - 1
        final_kernel_last_lhs = None
        if kernels and kernels[-1]:
            final_kernel_last_lhs = getattr(kernels[-1][-1], "lhs", None)

        for gid, kernel in enumerate(kernels):
            kernel_global_vars[gid] = set()
            reg_set: Set[str] = set()

            for ins in kernel:
                idx = getattr(ins, "idx", None)
                if idx is None:
                    continue

                reg_set |= set(live_out.get(idx, set()))
                reg_set |= set(live_in.get(idx, set()))

                lhs = getattr(ins, "lhs", None)
                if not lhs:
                    continue

                if not has_liveness and lhs:
                    reg_set.add(lhs)

                if lhs not in allocated_global_vars:
                    if force_all_globals:
                        allocated_global_vars.add(lhs)
                    elif self._needs_global(lhs, idx, gid, idx_to_kernel, uses_by_idx, uses_by_var):
                        allocated_global_vars.add(lhs)
                if gid == final_kernel_idx and lhs == final_kernel_last_lhs:
                    allocated_global_vars.add(lhs)
                if lhs in allocated_global_vars:
                    kernel_global_vars[gid].add(lhs)

            reg_counts.append(len(reg_set))

        if not reg_counts:
            return

        total_regs = sum(reg_counts)
        max_regs = max(reg_counts)
        min_regs = min(reg_counts)
        avg_regs = total_regs / len(reg_counts) if reg_counts else 0.0
        global_mem_count = len(allocated_global_vars)
        default_logger.info("starting to annotate instruction io...");
        self._annotate_instruction_io(
            instrs=instrs,
            idx_to_kernel=idx_to_kernel,
            def_map=def_map,
            uses_by_idx=uses_by_idx,
            allocated_global_vars=allocated_global_vars,
        )

        row = {
            "strategy": strategy,
            "num_kernels": len(kernels),
            "total_reg_usage": total_regs,
            "max_reg_usage": max_regs,
            "min_reg_usage": min_regs,
            "avg_reg_usage": f"{avg_regs:.2f}",
            "global_mem_var_count": global_mem_count,
        }

        if strategy != "base_split_all" and strategy != "base":
            total_var_count = 0
            for gid, reg_cnt in enumerate(reg_counts):
                vars_set = kernel_global_vars.get(gid, set())
                vars_list = ",".join(sorted(vars_set))
                # self.logger.info(
                #     f"[KernelMetrics] strategy={strategy} kernel={gid} regs={reg_cnt} "
                #     f"globals_count={len(vars_set)} globals=[{vars_list or '-'}]"
                # )
                total_var_count += len(vars_set)

            self.logger.info(
                f"[KernelMetrics] strategy={strategy} summary: total_regs={total_regs}, "
                f"max={max_regs}, min={min_regs}, avg={avg_regs:.2f}, "
                f"global_vars={global_mem_count}, total_vars={total_var_count}"
            )

        self._write_row(row)

    def _needs_global(
        self,
        var: str,
        def_idx: int,
        def_gid: int,
        idx_to_kernel: Dict[int, int],
        uses_by_idx: Dict[int, List[str]],
        uses_by_var: Dict[str, List[int]],
    ) -> bool:
        consumer_idxs = set(uses_by_var.get(var, []))
        if not consumer_idxs:
            for u_idx, vars_used in uses_by_idx.items():
                if var in vars_used:
                    consumer_idxs.add(u_idx)

        for u_idx in consumer_idxs:
            if u_idx == -1:
                continue
            use_gid = idx_to_kernel.get(u_idx)
            if use_gid is not None and use_gid > def_gid:
                return True
        return False

    def _write_row(self, row: Dict[str, object]) -> None:
        try:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = list(row.keys())
            header_line = ",".join(fieldnames)
            need_header = True

            if self.csv_path.exists():
                existing_text = self.csv_path.read_text()
                first_line = existing_text.splitlines()[0].strip() if existing_text else ""
                if first_line == header_line:
                    need_header = False
                elif first_line:
                    # Existing file lacks header: prepend header once
                    self.csv_path.write_text(header_line + "\n" + existing_text)
                    need_header = False
                else:
                    need_header = True

            with self.csv_path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if need_header:
                    writer.writeheader()
                writer.writerow(row)
            self.logger.info(
                f"KernelMetricsReporter: appended metrics row for strategy={row.get('strategy')}"
            )
        except Exception as exc:
            self.logger.warn(f"KernelMetricsReporter failed to write CSV: {exc}")

    def _unpack_pdg(self, pdg_data) -> Optional[Tuple[Dict, Dict, Dict, Dict, Dict]]:
        if not isinstance(pdg_data, tuple) or len(pdg_data) < 4:
            return None
        succs = pdg_data[0]
        preds = pdg_data[1] if len(pdg_data) > 1 else {}
        def_map = pdg_data[2] if len(pdg_data) > 2 else {}
        uses_by_idx = pdg_data[3] if len(pdg_data) > 3 else {}
        uses_by_var = pdg_data[4] if len(pdg_data) > 4 else {}
        return succs, preds, def_map, uses_by_idx, uses_by_var

    def _build_simple_def_use(
        self, instrs: List[object]
    ) -> Tuple[Dict[str, int], Dict[int, List[str]], Dict[str, List[int]]]:
        def_map: Dict[str, int] = {}
        uses_by_idx: Dict[int, List[str]] = {}
        uses_by_var: Dict[str, List[int]] = {}
        for offset, ins in enumerate(instrs):
            idx = getattr(ins, "idx", offset)
            lhs = getattr(ins, "lhs", None)
            if lhs is not None:
                def_map[lhs] = idx
            uses = list(getattr(ins, "uses", []) or [])
            uses_by_idx[idx] = uses
            for var in uses:
                uses_by_var.setdefault(var, []).append(idx)
        return def_map, uses_by_idx, uses_by_var

    def _annotate_instruction_io(
        self,
        instrs: List[object],
        idx_to_kernel: Dict[int, int],
        def_map: Dict[str, int],
        uses_by_idx: Dict[int, List[str]],
        allocated_global_vars: Set[str],
    ) -> None:
        idx_to_instr = {getattr(ins, "idx", offset): ins for offset, ins in enumerate(instrs)}
        matchstar_meta: Dict[int, Dict[str, object]] = {}
        dep_memo: Dict[int, List[Dict[str, object]]] = {}
        cc_dependents_by_idx: Dict[int, Set[str]] = {}
        advance_consumers_by_idx: Dict[int, List[Dict[str, object]]] = {}
        self.logger.info("[KernelMetrics] _annotate_instruction_io: begin matchstar scan")
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            rhs = getattr(ins, "rhs", "")
            if isinstance(rhs, str) and rhs.strip().startswith("pablo.MatchStar"):
                args = self._extract_matchstar_operands(rhs)
                match_inputs = getattr(ins, "uses", None) or uses_by_idx.get(idx, [])
                meta = {
                    "producer_idx": idx,
                    "output": getattr(ins, "lhs", None),
                    "args": args,
                    "inputs": list(match_inputs) if match_inputs else [],
                }
                matchstar_meta[idx] = meta
                try:
                    ins.matchstar_meta = meta
                except Exception:
                    pass
                for pos, input_var in enumerate(match_inputs or []):
                    def_idx = def_map.get(input_var)
                    if def_idx is None:
                        continue
                    producer = idx_to_instr.get(def_idx)
                    if producer is None:
                        continue
                    prod_info = getattr(producer, "kernel_io", None) or {"inputs": {}, "output": "global"}
                    consumers = list(prod_info.get("matchstar_consumers", []))
                    consumers.append(
                        {
                            "consumer_matchstar": meta.get("output"),
                            "position": pos,
                            "matchstar_idx": idx,
                        }
                    )
                    prod_info["matchstar_consumers"] = consumers
                    producer.kernel_io = prod_info

        self.logger.info("[KernelMetrics] _annotate_instruction_io: begin per-instruction IO")
        for offset, ins in enumerate(instrs):
            idx = getattr(ins, "idx", offset)
            gid = idx_to_kernel.get(idx, getattr(ins, "kernel_group", None))
            uses = getattr(ins, "uses", None) or uses_by_idx.get(idx, [])
            io_info = getattr(ins, "kernel_io", None) or {"inputs": {}, "output": "global"}
            # Disabled advance958_debug.log logging.
            # try:
            #     lhs = getattr(ins, "lhs", "") or ""
            #     rhs_raw = getattr(ins, "rhs", "") or ""
            #     is_target = (
            #         lhs == "advance958"
            #         or "pablo.Advance(1, 1)" in rhs_raw
            #         or "pablo.Advance(1,1)" in rhs_raw
            #     )
            #     if is_target:
            #         log_path = Path("logs/advance958_debug.log")
            #         log_path.parent.mkdir(parents=True, exist_ok=True)
            #         lines = [
            #             "[kernel_metrics._annotate_instruction_io][before]",
            #             f"idx={idx}",
            #             f"lhs={lhs}",
            #             f"rhs={rhs_raw}",
            #             f"uses_attr={list(getattr(ins, 'uses', []) or [])}",
            #             f"uses_by_idx={list(uses_by_idx.get(idx, []))}",
            #             f"prev_inputs={sorted((io_info.get('inputs') or {}).keys())}",
            #             "",
            #         ]
            #         with log_path.open("a", encoding="utf-8") as handle:
            #             handle.write("\n".join(lines) + "\n")
            # except Exception:
            #     pass

            input_map = {}
            matchstar_deps: List[Dict[str, object]] = []
            for pos, var in enumerate(uses):
                def_idx = def_map.get(var)
                if def_idx is None:
                    input_map[var] = "global"
                    continue
                prod_gid = idx_to_kernel.get(def_idx)
                if prod_gid is not None and gid is not None and prod_gid == gid:
                    input_map[var] = "register"
                else:
                    input_map[var] = "global"
                prod_ins = idx_to_instr.get(def_idx)
                if prod_ins is not None and self._is_advance_instruction(ins):
                    consumers = advance_consumers_by_idx.setdefault(def_idx, [])
                    consumers.append(
                        {
                            "consumer_idx": idx,
                            "consumer_kernel": gid,
                            "input_var": var,
                            "position": pos,
                        }
                    )
                if (
                    prod_ins is not None
                    and isinstance(getattr(prod_ins, "rhs", ""), str)
                    and getattr(prod_ins, "rhs", "").strip().startswith("pablo.MatchStar")
                    and prod_gid is not None
                    and gid is not None
                    and prod_gid != gid
                ):
                    meta = matchstar_meta.get(def_idx, {}).copy()
                    if meta:
                        matchstar_deps.append(
                            {
                                "var": var,
                                "producer_idx": def_idx,
                                "producer_kernel": prod_gid,
                                "output": meta.get("output"),
                                "args": list(meta.get("args", [])),
                                "inputs": list(meta.get("inputs", [])),
                            }
                        )
            if input_map:
                io_info["inputs"] = input_map
            if matchstar_deps:
                io_info["matchstar_deps"] = matchstar_deps
            lhs = getattr(ins, "lhs", None)
            if lhs:
                io_info["output"] = "global" if lhs in allocated_global_vars else "register"
            ins.kernel_io = io_info
            # Disabled advance958_debug.log logging.
            # try:
            #     lhs = getattr(ins, "lhs", "") or ""
            #     rhs_raw = getattr(ins, "rhs", "") or ""
            #     is_target = (
            #         lhs == "advance958"
            #         or "pablo.Advance(1, 1)" in rhs_raw
            #         or "pablo.Advance(1,1)" in rhs_raw
            #     )
            #     if is_target:
            #         log_path = Path("logs/advance958_debug.log")
            #         log_path.parent.mkdir(parents=True, exist_ok=True)
            #         lines = [
            #             "[kernel_metrics._annotate_instruction_io][after]",
            #             f"idx={idx}",
            #             f"lhs={lhs}",
            #             f"rhs={rhs_raw}",
            #             f"inputs={sorted((io_info.get('inputs') or {}).keys())}",
            #             f"output={io_info.get('output')}",
            #             "",
            #         ]
            #         with log_path.open("a", encoding="utf-8") as handle:
            #             handle.write("\n".join(lines) + "\n")
            # except Exception:
            #     pass
            lhs = getattr(ins, "lhs", None)
            
            @staticmethod
            def _enable_cc_dependency_chain() -> bool:
                app_name = os.getenv("DEPENBIT_APP_NAME", "")
                pct_text = os.getenv("DEPENBIT_PCTID", "")
                try:
                    pctid = int(pct_text)
                except Exception:
                    pctid = None
                return app_name == "Pro" and pctid == 60
            
            # if lhs and isinstance(lhs, str) and lhs.startswith("CC__"):
            # dep_chain = self._collect_dependency_chain(
            #     idx,
            #     idx_to_instr,
            #     def_map,
            #     uses_by_idx,
            #     dep_memo,
            # )
            # if dep_chain:
            #     try:
            #         ins.dependency_chain = dep_chain
            #     except Exception:
            #         pass
            if _enable_cc_dependency_chain():
                if lhs and isinstance(lhs, str) and lhs.startswith("CC__"):
                    dep_chain = self._collect_dependency_chain(
                        idx,
                        idx_to_instr,
                        def_map,
                        uses_by_idx,
                        dep_memo,
                    )
                    if dep_chain:
                        try:
                            ins.dependency_chain = dep_chain
                        except Exception:
                            pass
            else:
                dep_chain = self._collect_dependency_chain(
                        idx,
                    idx_to_instr,
                    def_map,
                    uses_by_idx,
                    dep_memo,
                )
                if dep_chain:
                    try:
                        ins.dependency_chain = dep_chain
                    except Exception:
                        pass
        self.logger.info("[KernelMetrics] _annotate_instruction_io: begin cc_dependents pass")
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            dependents = cc_dependents_by_idx.get(idx)
            if dependents:
                try:
                    ins.cc_dependents = sorted(dependents)
                except Exception:
                    pass
                lhs = getattr(ins, "lhs", None)
                if lhs and isinstance(lhs, str) and lhs.startswith("CC__"):
                    for node in dep_chain:
                        dep_idx = node.get("idx")
                        if dep_idx is None:
                            continue
                        cc_dependents_by_idx.setdefault(dep_idx, set()).add(lhs)
        self.logger.info("[KernelMetrics] _annotate_instruction_io: begin advance_consumers pass")
        for def_idx, consumers in advance_consumers_by_idx.items():
            producer = idx_to_instr.get(def_idx)
            if producer is None:
                continue
            prod_info = getattr(producer, "kernel_io", None) or {"inputs": {}, "output": "global"}
            prod_info["advance_consumers"] = consumers
            producer.kernel_io = prod_info
        self.logger.info("[KernelMetrics] _annotate_instruction_io: done")

    def _extract_matchstar_operands(self, rhs: str) -> List[str]:
        if not isinstance(rhs, str):
            return []
        marker = "MatchStar"
        start = rhs.find(marker)
        if start == -1:
            return []
        start = rhs.find("(", start)
        if start == -1:
            return []
        depth = 0
        args: List[str] = []
        current: List[str] = []
        for ch in rhs[start + 1 :]:
            if ch == "(":
                depth += 1
                current.append(ch)
                continue
            if ch == ")":
                if depth == 0:
                    arg = "".join(current).strip()
                    if arg:
                        args.append(arg)
                    break
                depth -= 1
                current.append(ch)
                continue
            if ch == "," and depth == 0:
                arg = "".join(current).strip()
                if arg:
                    args.append(arg)
                current = []
            else:
                current.append(ch)
        return args

    def _collect_dependency_chain(
        self,
        idx: int,
        idx_to_instr: Dict[int, object],
        def_map: Dict[str, int],
        uses_by_idx: Dict[int, List[str]],
        memo: Dict[int, List[Dict[str, object]]],
    ) -> List[Dict[str, object]]:
        if idx in memo:
            return memo[idx]
        inst = idx_to_instr.get(idx)
        if inst is None:
            memo[idx] = []
            return []
        chain: List[Dict[str, object]] = []
        deps = getattr(inst, "uses", None) or uses_by_idx.get(idx, [])
        direct_deps: List[int] = []
        for var in deps or []:
            dep_idx = def_map.get(var)
            if dep_idx is None:
                continue
            direct_deps.append(dep_idx)
            chain.extend(
                self._collect_dependency_chain(dep_idx, idx_to_instr, def_map, uses_by_idx, memo)
            )
        chain.append(
            {
                "idx": idx,
                "lhs": getattr(inst, "lhs", None),
                "rhs": getattr(inst, "rhs", None),
                "op": getattr(getattr(inst, "op_type", None), "name", None),
                "op_detail": getattr(inst, "op_detail", None),
                "deps": list(direct_deps),
            }
        )
        memo[idx] = chain
        return chain

    @staticmethod
    def _is_advance_instruction(ins: object) -> bool:
        rhs = getattr(ins, "rhs", "")
        if not isinstance(rhs, str):
            return False
        stripped = rhs.strip()
        return stripped.startswith("pablo.Advance")
