from __future__ import annotations

from typing import Dict, List, Set, Any, Optional, Tuple
from collections import defaultdict, deque
from pathlib import Path
import re

from .base_pass import PassBase
from utils.logger import default_logger
from analysis.program_dependent_graph import PDGBuilder
from scheduler.kernel_metrics import KernelMetricsReporter
from utils.ir_types import OpType

ADVANCE_RE = re.compile(r"\bpablo\.Advance\s*\(")
MATCHSTAR_RE = re.compile(r"\bpablo\.MatchStar\s*\(")
BASIS_RE = re.compile(r"\bbasis(\d+)\b")
IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")


class AdvanceChainPass(PassBase):
    """
    Find advance chains whose dependency closure contains only
    Advance + simple boolean ops (& | ~ ? :) and no MatchStar.
    Chain leaves must be basis inputs.
    """

    def __init__(self, logger=None) -> None:
        super().__init__("advance-chain-pass", logger or default_logger)
        self.metrics_reporter = KernelMetricsReporter(logger=self.logger)

    def apply(self, instrs: List[object], context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        context = context or {}
        pdg_tuple = context.get("pdg") or context.get("pdg_tuple")
        instrs_for_pdg = context.get("pdg_instrs") or instrs
        # self.logger.info(
        #     "[AdvanceChainPass] input sizes: "
        #     f"instrs={len(instrs)} pdg_instrs={len(instrs_for_pdg)} "
        #     f"pdg_tuple_type={type(pdg_tuple).__name__}"
        # )
        if isinstance(pdg_tuple, tuple) and len(pdg_tuple) >= 2:
            succs, preds = pdg_tuple[0], pdg_tuple[1]
        else:
            builder = PDGBuilder(logger=self.logger)
            succs, preds, _def_map, _uses_by_idx, _uses_by_var, topo_order, _csr = builder.build(instrs_for_pdg)
        idx_to_inst: Dict[int, object] = {
            getattr(ins, "idx", i): ins for i, ins in enumerate(instrs_for_pdg)
        }

        kernel_list = context.get("kernel_list") or context.get("kernel_groups")
        fused_kernel_list = self._fuse_kernel_list(kernel_list)
        if fused_kernel_list:
            self._attach_kernel_io(fused_kernel_list)
            context["use_fusion_all_test"] = len(fused_kernel_list) == 1
        else:
            context["use_fusion_all_test"] = False
        final_output_idx = self._get_final_output_idx(kernel_list)

        chains: List[Dict[str, Any]] = []
        for idx, inst in idx_to_inst.items():
            rhs = getattr(inst, "rhs", "") or ""
            detail = getattr(inst, "op_detail", "") or ""
            op = getattr(inst, "op_type", None)
            is_advance = (
                op == OpType.ADVANCE
                or detail.upper() == "ADVANCE"
                or ADVANCE_RE.search(rhs) is not None
            )
            if not is_advance:
                continue
            chain_nodes = self._collect_chain_nodes(idx, preds)
            if not chain_nodes:
                continue
            if self._has_matchstar(chain_nodes, idx_to_inst):
                continue
            if not self._all_allowed_ops(chain_nodes, idx_to_inst):
                continue
            basis_inputs = self._collect_basis_inputs(chain_nodes, idx_to_inst)
            if not basis_inputs:
                continue
            advance_count = self._count_advances(chain_nodes, idx_to_inst)
            output_slice = []
            if final_output_idx is not None:
                output_slice = self._collect_output_slice(idx, final_output_idx, succs, preds)
            chains.append(
                {
                    "advance_idx": idx,
                    "advance_lhs": getattr(inst, "lhs", "") or "",
                    "chain_nodes": sorted(chain_nodes),
                    "basis_inputs": sorted(basis_inputs),
                    "chain_len": len(chain_nodes),
                    "advance_count": advance_count,
                    "output_target_idx": final_output_idx,
                    "output_slice_nodes": sorted(output_slice) if output_slice else [],
                }
            )
        chain_by_advance = self._build_chain_index(chains)
        cover_chains, cover_non_chain = self._greedy_cover_from_output(
            final_output_idx=final_output_idx,
            chain_by_advance=chain_by_advance,
            idx_to_inst=idx_to_inst,
            preds=preds,
        )

        log_path = Path(context.get("advance_chain_log_path", "logs/advance_no_matchstar_chains.log"))
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
            lines: List[str] = ["[AdvanceChainPass] chains (no MatchStar):"]
            # lines.append(
            #     "[AdvanceChainPass] input sizes: "
            #     f"instrs={len(instrs)} pdg_instrs={len(instrs_for_pdg)} "
            #     f"pdg_tuple_type={type(pdg_tuple).__name__}"
            # )
            if kernel_list:
                # lines.append("[AdvanceChainPass] kernel_list snapshot:")
                for kid, kern in enumerate(kernel_list):
                    idxs = [
                        getattr(ins, "idx", None)
                        for ins in (kern or [])
                        if getattr(ins, "idx", None) is not None
                    ]
                    idx_str = ", ".join(f"{i:04d}" for i in idxs)
                #     lines.append(f"[AdvanceChainPass]   kernel#{kid} ({len(idxs)}): {idx_str}")
                # lines.append("[AdvanceChainPass] kernel_list full:")
                for kid, kern in enumerate(kernel_list):
                    # lines.append(f"[AdvanceChainPass] -- Kernel #{kid} -- ({len(kern)})")
                    for ins in kern:
                        idx = getattr(ins, "idx", None)
                        lhs = getattr(ins, "lhs", "") or ""
                        rhs = getattr(ins, "rhs", "") or ""
                        idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                        # lines.append(f"[AdvanceChainPass]   [{idx_str}] {lhs} = {rhs}")
            if fused_kernel_list:
                lines.append("[AdvanceChainPass] fused kernel_list:")
                for kid, kern in enumerate(fused_kernel_list):
                    lines.append(f"[AdvanceChainPass] -- Kernel #{kid} -- ({len(kern)})")
                    for ins in kern:
                        idx = getattr(ins, "idx", None)
                        lhs = getattr(ins, "lhs", "") or ""
                        rhs = getattr(ins, "rhs", "") or ""
                        idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                        lines.append(f"[AdvanceChainPass]   [{idx_str}] {lhs} = {rhs}")
            nodes_in_pdg = set(succs.keys()) | set(preds.keys())
            edge_count = sum(len(vs) for vs in succs.values())
            # lines.append(
            #     f"[AdvanceChainPass] pdg nodes={len(nodes_in_pdg)} edges={edge_count}"
            # )
            if not nodes_in_pdg:
                # lines.append(
                #     f"[AdvanceChainPass] pdg succs_keys={len(succs)} preds_keys={len(preds)}"
                # )
                pass
            if nodes_in_pdg:
                sample_nodes = ", ".join(
                    f"{i:04d}" for i in sorted(nodes_in_pdg)[:50]
                )
                # lines.append(f"[AdvanceChainPass] pdg node sample: {sample_nodes}")
                # lines.append("[AdvanceChainPass] pdg dump:")
                for node in sorted(nodes_in_pdg):
                    inst = idx_to_inst.get(node)
                    lhs = getattr(inst, "lhs", "") if inst is not None else ""
                    rhs = getattr(inst, "rhs", "") if inst is not None else ""
                    preds_list = sorted(preds.get(node, set()))
                    succs_list = sorted(succs.get(node, set()))
                    pred_str = ", ".join(f"{i:04d}" for i in preds_list)
                    succ_str = ", ".join(f"{i:04d}" for i in succs_list)
                    idx_str = f"{node:04d}" if isinstance(node, int) else "----"
                    # lines.append(f"[AdvanceChainPass]   [{idx_str}] {lhs} = {rhs}")
                    # lines.append(f"[AdvanceChainPass]     preds: {pred_str}")
                    # lines.append(f"[AdvanceChainPass]     succs: {succ_str}")
                if False and final_output_idx is not None:
                    lines.append("[AdvanceChainPass] reverse dependency walk from output:")
                    seen_rev: Set[int] = set()
                    stack_rev = [final_output_idx]
                    while stack_rev:
                        cur = stack_rev.pop()
                        if cur in seen_rev:
                            continue
                        seen_rev.add(cur)
                        inst = idx_to_inst.get(cur)
                        lhs = getattr(inst, "lhs", "") if inst is not None else ""
                        rhs = getattr(inst, "rhs", "") if inst is not None else ""
                        idx_str = f"{cur:04d}" if isinstance(cur, int) else "----"
                        lines.append(f"[AdvanceChainPass]   [{idx_str}] {lhs} = {rhs}")
                        for p in sorted(preds.get(cur, set()), reverse=True):
                            if p not in seen_rev:
                                stack_rev.append(p)
            # NOTE: chain and reverse-dependency logs temporarily disabled.
            if False:
                for entry in chains:
                    lines.append(
                        f"[AdvanceChainPass] advance idx={entry['advance_idx']} lhs={entry['advance_lhs']}"
                    )
                    lines.append(
                        f"[AdvanceChainPass]   chain_len={entry['chain_len']} advance_count={entry['advance_count']}"
                    )
                    lines.append(f"[AdvanceChainPass]   basis={entry['basis_inputs']}")
                    lines.append(f"[AdvanceChainPass]   nodes={entry['chain_nodes']}")
                    for node_idx in entry["chain_nodes"]:
                        inst = idx_to_inst.get(node_idx)
                        if inst is None:
                            continue
                        rhs = getattr(inst, "rhs", "") or ""
                        detail = getattr(inst, "op_detail", "") or ""
                        op = getattr(inst, "op_type", None)
                        is_advance = (
                            op == OpType.ADVANCE
                            or detail.upper() == "ADVANCE"
                            or ADVANCE_RE.search(rhs) is not None
                        )
                        tag = "[ADV]" if is_advance else "[   ]"
                        lhs = getattr(inst, "lhs", "") or ""
                        idx_str = f"{node_idx:04d}" if isinstance(node_idx, int) else "----"
                        lines.append(f"[AdvanceChainPass]   {tag} [{idx_str}] {lhs} = {rhs}")
                    if entry.get("output_slice_nodes"):
                        lines.append(
                            f"[AdvanceChainPass]   output_slice target={entry['output_target_idx']} "
                            f"len={len(entry['output_slice_nodes'])}"
                        )
                        for node_idx in entry["output_slice_nodes"]:
                            inst = idx_to_inst.get(node_idx)
                            if inst is None:
                                continue
                            rhs = getattr(inst, "rhs", "") or ""
                            is_advance = (
                                getattr(inst, "op_type", None) == OpType.ADVANCE
                                or (getattr(inst, "op_detail", "") or "").upper() == "ADVANCE"
                                or ADVANCE_RE.search(rhs) is not None
                            )
                            tag = "[ADV]" if is_advance else "[   ]"
                            lhs = getattr(inst, "lhs", "") or ""
                            idx_str = f"{node_idx:04d}" if isinstance(node_idx, int) else "----"
                            lines.append(f"[AdvanceChainPass]   {tag} [{idx_str}] {lhs} = {rhs}")
                if final_output_idx is not None:
                    lines.append("[AdvanceChainPass] greedy cover from final output:")
                    lines.append(
                        f"[AdvanceChainPass]   output_idx={final_output_idx} "
                        f"chains_used={len(cover_chains)} non_chain_nodes={len(cover_non_chain)}"
                    )
                    for entry in cover_chains:
                        lines.append(
                            f"[AdvanceChainPass]   chain advance_idx={entry['advance_idx']} "
                            f"len={entry['chain_len']} nodes={entry['chain_nodes']}"
                        )
                    if cover_non_chain:
                        nc_list = ", ".join(f"{i:04d}" for i in sorted(cover_non_chain))
                        lines.append(f"[AdvanceChainPass]   non_chain_nodes: {nc_list}")
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            pass

        if fused_kernel_list:
            self._collect_metrics(
                fused_kernel_list,
                instrs_for_pdg,
                pdg_tuple,
                context,
                log_path=log_path,
            )

        context["advance_no_matchstar_chains"] = chains
        context["advance_no_matchstar_cover"] = {
            "output_idx": final_output_idx,
            "chain_advances": [e["advance_idx"] for e in cover_chains],
            "non_chain_nodes": sorted(cover_non_chain),
        }
        if fused_kernel_list is not None:
            context["advance_chain_fused_kernel_list"] = fused_kernel_list
        return context

    def _fuse_kernel_list(
        self, kernel_list: Optional[List[List[object]]]
    ) -> Optional[List[List[object]]]:
        if not kernel_list:
            return None
        fused: List[object] = []
        for kern in kernel_list:
            fused.extend(kern or [])
        return [fused]

    def _attach_kernel_io(self, kernel_list: List[List[object]]) -> None:
        for kern in kernel_list:
            for ins in kern:
                lhs = getattr(ins, "lhs", "") or ""
                rhs = getattr(ins, "rhs", "") or ""
                inputs: Dict[str, str] = {}
                for name in IDENT_RE.findall(rhs):
                    if name in ("pablo", "Advance", "MatchStar", "Match"):
                        continue
                    if BASIS_RE.match(name):
                        continue
                    if name == lhs:
                        continue
                    inputs[name] = "global"
                if inputs or lhs:
                    setattr(
                        ins,
                        "kernel_io",
                        {
                            "inputs": inputs,
                            "output": "global" if lhs else "none",
                        },
                    )

    def _collect_metrics(
        self,
        kernel_list: List[List[object]],
        instrs_for_pdg: List[object],
        pdg_tuple: Optional[tuple],
        context: Dict[str, Any],
        log_path: Path,
    ) -> None:
        assign: Dict[int, int] = {}
        instr_list: List[Dict[str, Any]] = []
        for gid, kernel in enumerate(kernel_list):
            for ins in kernel:
                idx = getattr(ins, "idx", None)
                if idx is None:
                    continue
                assign[idx] = gid
                instr_list.append(
                    {
                        "idx": idx,
                        "lhs": getattr(ins, "lhs", "") or "",
                        "rhs": getattr(ins, "rhs", "") or "",
                        "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
                    }
                )
        metrics_def_map, metrics_uses_by_idx, metrics_uses_by_var = self._build_def_use_from_rhs(
            instrs_for_pdg
        )
        for ins in instrs_for_pdg:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            if idx in metrics_uses_by_idx:
                try:
                    ins.uses = list(metrics_uses_by_idx[idx])
                except Exception:
                    pass
        if isinstance(pdg_tuple, tuple) and len(pdg_tuple) >= 6:
            topo_order = pdg_tuple[5]
            csr = pdg_tuple[6] if len(pdg_tuple) > 6 else {}
        else:
            topo_order = [ins.get("idx") for ins in instr_list if ins.get("idx") is not None]
            csr = {}
        metrics_pdg_data = (
            {},
            {},
            metrics_def_map,
            metrics_uses_by_idx,
            metrics_uses_by_var,
            topo_order,
            csr,
        )
        liveness_ctx = context.get("liveness_ctx") or context.get("live_ctx")
        try:
            self.metrics_reporter.collect(
                kernels=kernel_list,
                instrs=list(instrs_for_pdg),
                pdg_data=metrics_pdg_data,
                liveness_ctx=liveness_ctx,
                strategy="advance_chain",
            )
        except Exception as exc:
            self.logger.warn(f"[AdvanceChainPass] metrics collection failed: {exc}")
        try:
            kernel_io_globals: Dict[int, List[str]] = defaultdict(list)
            kernel_io_inputs: Dict[int, List[str]] = defaultdict(list)
            for gid, kernel in enumerate(kernel_list):
                for ins in kernel:
                    io_info = getattr(ins, "kernel_io", None) or {}
                    inputs = io_info.get("inputs", {}) or {}
                    for name, storage in inputs.items():
                        if storage == "global":
                            kernel_io_inputs[gid].append(name)
                    if io_info.get("output", "global") != "global":
                        continue
                    lhs = getattr(ins, "lhs", None)
                    if lhs:
                        kernel_io_globals[gid].append(lhs)
            log_lines = ["[AdvanceChainPass] kernel_io globals:"]
            for gid in sorted(kernel_io_globals.keys()):
                unique = sorted(set(kernel_io_globals[gid]))
                log_lines.append(
                    f"[AdvanceChainPass] kernel {gid} kernel_io globals ({len(unique)}): {', '.join(unique)}"
                )
            log_lines.append("[AdvanceChainPass] kernel_io inputs:")
            for gid in sorted(kernel_io_inputs.keys()):
                unique = sorted(set(kernel_io_inputs[gid]))
                log_lines.append(
                    f"[AdvanceChainPass] kernel {gid} kernel_io inputs ({len(unique)}): {', '.join(unique)}"
                )
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(log_lines) + "\n")
        except Exception as exc:
            self.logger.warn(f"[AdvanceChainPass] Failed to write kernel_io globals: {exc}")
        try:
            _peak, _counts, kernel_globals = self._peak_kernel_globals(
                assign, instr_list, skip_kernel0=False
            )
            log_lines = ["[AdvanceChainPass] final kernel globals:"]
            all_globals: Set[str] = set()
            max_kernel = None
            max_count = -1
            for k in sorted(kernel_globals.keys()):
                all_globals.update(kernel_globals[k])
                if len(kernel_globals[k]) > max_count:
                    max_count = len(kernel_globals[k])
                    max_kernel = k
                line = (
                    f"[AdvanceChainPass] kernel {k} globals ({len(kernel_globals[k])}): "
                    f"{self._format_globals(kernel_globals[k])}"
                )
                log_lines.append(line)
            log_lines.append(f"[AdvanceChainPass] total globals: {len(all_globals)}")
            if max_kernel is not None:
                log_lines.append(
                    f"[AdvanceChainPass] max kernel globals: {max_count} (kernel {max_kernel})"
                )
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(log_lines) + "\n")
        except Exception as exc:
            self.logger.warn(f"[AdvanceChainPass] Failed to log final kernel globals: {exc}")

    def _extract_vars(self, expr: str) -> List[str]:
        if not expr:
            return []
        vars_ = []
        for name in IDENT_RE.findall(expr):
            if name in ("pablo", "Advance", "MatchStar", "Match"):
                continue
            if BASIS_RE.match(name):
                continue
            vars_.append(name)
        return vars_

    def _build_def_use_from_rhs(
        self, instrs: List[object]
    ) -> Tuple[Dict[str, int], Dict[int, Set[str]], Dict[str, Set[int]]]:
        def_map: Dict[str, int] = {}
        uses_by_idx: Dict[int, Set[str]] = defaultdict(set)
        uses_by_var: Dict[str, Set[int]] = defaultdict(set)
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            lhs = getattr(ins, "lhs", "") or ""
            rhs = getattr(ins, "rhs", "") or ""
            if idx is None:
                continue
            if lhs:
                def_map[lhs] = idx
            for var in self._extract_vars(rhs):
                uses_by_idx[idx].add(var)
                uses_by_var[var].add(idx)
        return def_map, uses_by_idx, uses_by_var

    def _peak_kernel_globals(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        skip_kernel0: bool = True,
    ) -> Tuple[int, Dict[int, int], Dict[int, Set[str]]]:
        def_map: Dict[str, int] = {}
        uses_by_var: Dict[str, Set[int]] = defaultdict(set)
        for ins in instr_list:
            idx = ins.get("idx")
            if idx is None:
                continue
            lhs = ins.get("lhs") or ""
            if lhs:
                def_map[lhs] = idx
            rhs = ins.get("rhs") or ""
            for var in self._extract_vars(rhs):
                uses_by_var[var].add(idx)

        global_vars: Set[str] = set()
        for var, def_idx in def_map.items():
            if def_idx not in assign:
                continue
            for use_idx in uses_by_var.get(var, set()):
                if use_idx not in assign:
                    continue
                if assign.get(def_idx) != assign.get(use_idx):
                    global_vars.add(var)
                    break
        if assign:
            max_gid = max(assign.values())
            last_idx = None
            for idx, gid in assign.items():
                if gid == max_gid:
                    if last_idx is None or idx > last_idx:
                        last_idx = idx
            if last_idx is not None:
                idx_to_lhs = {idx: lhs for lhs, idx in def_map.items()}
                last_lhs = idx_to_lhs.get(last_idx)
                if last_lhs:
                    global_vars.add(last_lhs)

        kernel_globals: Dict[int, Set[str]] = defaultdict(set)
        for ins in instr_list:
            idx = ins.get("idx")
            if idx is None or idx not in assign:
                continue
            gid = assign[idx]
            if skip_kernel0 and gid == 0:
                continue
            lhs = ins.get("lhs") or ""
            if lhs and lhs in global_vars:
                kernel_globals[gid].add(lhs)
            rhs = ins.get("rhs") or ""
            for var in self._extract_vars(rhs):
                if var in global_vars:
                    kernel_globals[gid].add(var)

        counts = {gid: len(vars_) for gid, vars_ in kernel_globals.items()}
        peak = max(counts.values()) if counts else 0
        return peak, counts, kernel_globals

    def _format_globals(self, globals_set: Set[str]) -> str:
        def _key(name: str) -> tuple:
            return (0, name) if name.startswith("CC__") else (1, name)
        return ", ".join(sorted(globals_set, key=_key))

    def _build_chain_index(
        self, chains: List[Dict[str, Any]]
    ) -> Dict[int, Dict[str, Any]]:
        chain_by_advance: Dict[int, Dict[str, Any]] = {}
        for entry in chains:
            if "advance_idx" in entry:
                chain_by_advance[entry["advance_idx"]] = entry
        return chain_by_advance

    def _greedy_cover_from_output(
        self,
        final_output_idx: Optional[int],
        chain_by_advance: Dict[int, Dict[str, Any]],
        idx_to_inst: Dict[int, object],
        preds: Dict[int, Set[int]] | Dict[int, List[int]],
    ) -> Tuple[List[Dict[str, Any]], Set[int]]:
        cover_chains: List[Dict[str, Any]] = []
        cover_non_chain: Set[int] = set()
        covered: Set[int] = set()
        if final_output_idx is None:
            return cover_chains, cover_non_chain
        stack = [final_output_idx]
        while stack:
            cur = stack.pop()
            if cur in covered:
                continue
            inst = idx_to_inst.get(cur)
            rhs = getattr(inst, "rhs", "") if inst is not None else ""
            detail = getattr(inst, "op_detail", "") if inst is not None else ""
            op = getattr(inst, "op_type", None)
            is_adv = (
                op == OpType.ADVANCE
                or (detail or "").upper() == "ADVANCE"
                or ADVANCE_RE.search(rhs) is not None
            )
            if is_adv and cur in chain_by_advance:
                entry = chain_by_advance[cur]
                cover_chains.append(entry)
                for n in entry.get("chain_nodes", []):
                    covered.add(n)
                continue
            covered.add(cur)
            cover_non_chain.add(cur)
            for p in preds.get(cur, set()):
                if p not in covered:
                    stack.append(p)
        return cover_chains, cover_non_chain

    def _get_final_output_idx(self, kernel_list: Optional[List[List[object]]]) -> Optional[int]:
        if not kernel_list:
            return None
        last_kernel = kernel_list[-1] if kernel_list else None
        if not last_kernel:
            return None
        last_inst = last_kernel[-1] if last_kernel else None
        if last_inst is None:
            return None
        return getattr(last_inst, "idx", None)

    def _collect_output_slice(
        self,
        start_idx: int,
        target_idx: int,
        succs: Dict[int, Set[int]],
        preds: Dict[int, Set[int]],
    ) -> List[int]:
        reachable_from_start: Set[int] = set()
        queue = deque([start_idx])
        while queue:
            cur = queue.popleft()
            if cur in reachable_from_start:
                continue
            reachable_from_start.add(cur)
            for s in succs.get(cur, set()):
                if s not in reachable_from_start:
                    queue.append(s)

        reachable_to_target: Set[int] = set()
        queue = deque([target_idx])
        while queue:
            cur = queue.popleft()
            if cur in reachable_to_target:
                continue
            reachable_to_target.add(cur)
            for p in preds.get(cur, set()):
                if p not in reachable_to_target:
                    queue.append(p)

        slice_nodes = reachable_from_start & reachable_to_target
        return sorted(slice_nodes)

    def _count_advances(self, nodes: Set[int], idx_to_inst: Dict[int, object]) -> int:
        count = 0
        for idx in nodes:
            inst = idx_to_inst.get(idx)
            if inst is None:
                continue
            rhs = getattr(inst, "rhs", "") or ""
            detail = getattr(inst, "op_detail", "") or ""
            op = getattr(inst, "op_type", None)
            is_advance = (
                op == OpType.ADVANCE
                or detail.upper() == "ADVANCE"
                or ADVANCE_RE.search(rhs) is not None
            )
            if is_advance:
                count += 1
        return count

    def _collect_chain_nodes(self, start_idx: int, preds: Dict[int, Set[int]]) -> Set[int]:
        seen: Set[int] = set()
        queue = deque([start_idx])
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            for p in preds.get(cur, set()):
                if p >= 0 and p not in seen:
                    queue.append(p)
        return seen

    def _has_matchstar(self, nodes: Set[int], idx_to_inst: Dict[int, object]) -> bool:
        for idx in nodes:
            inst = idx_to_inst.get(idx)
            if inst is None:
                continue
            rhs = getattr(inst, "rhs", "") or ""
            detail = getattr(inst, "op_detail", "") or ""
            op = getattr(inst, "op_type", None)
            if (
                op == OpType.MATCH_STAR
                or "MATCHSTAR" in detail.upper()
                or MATCHSTAR_RE.search(rhs) is not None
            ):
                return True
        return False

    def _all_allowed_ops(self, nodes: Set[int], idx_to_inst: Dict[int, object]) -> bool:
        for idx in nodes:
            inst = idx_to_inst.get(idx)
            if inst is None:
                continue
            rhs = getattr(inst, "rhs", "") or ""
            detail = getattr(inst, "op_detail", "") or ""
            op = getattr(inst, "op_type", None)
            if (
                op == OpType.MATCH_STAR
                or "MATCHSTAR" in detail.upper()
                or MATCHSTAR_RE.search(rhs) is not None
            ):
                return False
            if (
                op == OpType.ADVANCE
                or detail.upper() == "ADVANCE"
                or ADVANCE_RE.search(rhs) is not None
            ):
                continue
            if not self._rhs_allowed(rhs):
                return False
        return True

    def _rhs_allowed(self, rhs: str) -> bool:
        expr = rhs or ""
        if ADVANCE_RE.search(expr):
            return True
        if MATCHSTAR_RE.search(expr):
            return False
        expr = re.sub(r"\b(pablo|Advance|MatchStar|Match)\b", "", expr)
        expr = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", "", expr)
        expr = re.sub(r"\b\d+\b", "", expr)
        expr = re.sub(r"[\s\(\)]", "", expr)
        expr = re.sub(r"[~&|?:]", "", expr)
        return expr == ""

    def _collect_basis_inputs(self, nodes: Set[int], idx_to_inst: Dict[int, object]) -> Set[int]:
        basis_set: Set[int] = set()
        for idx in nodes:
            inst = idx_to_inst.get(idx)
            if inst is None:
                continue
            rhs = getattr(inst, "rhs", "") or ""
            for m in BASIS_RE.finditer(rhs):
                basis_set.add(int(m.group(1)))
        return basis_set
