# passes/sync_partition_pass.py
from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple, Any, Optional

from .base_pass import PassBase
from scheduler.kernel_metrics import KernelMetricsReporter
from utils.logger import default_logger
from pathlib import Path
import re

from common.opt3_params import OPT3_CHAIN_ETA_DEFAULT, resolve_opt3_chain_eta


class SyncPartitionPass(PassBase):
    """
    Partition a sync-aware PDG into kernels using two graph-theoretic formulations:

      A) Minimum layering via longest-path DP on the sync-DAG.
      B) Minimum path cover on the compatibility DAG via maximum bipartite matching.

    The pass consumes a sync-aware PDG context (as produced by build_ilp_inputs)
    and writes assignments to the context:

      - context["sync_partition_longest_path"]
      - context["sync_partition_path_cover"]

    Each assignment is a Dict[int, int] mapping instruction idx -> kernel id.
    """

    def __init__(self, logger=None) -> None:
        super().__init__("sync-partition", logger or default_logger)
        self.metrics_reporter = KernelMetricsReporter(logger=self.logger)

    def apply(self, instrs: List[object], 
              context: Dict = None
            ) -> Dict:
        # Preserve whether caller passed in any context before this pass mutates it.
        no_input_context = not bool(context)
        context = context or {}
        log_dir = Path(__file__).resolve().parents[1] / "logs"
        log_path = log_dir / "sync_partition_assignments.log"
        dp_log = log_dir / "sync_partition_dp.log"
        rebalance_log = log_dir / "sync_partition_rebalance.log"
        rebalance_split_log = log_dir / "sync_partition_rebalance_split.log"
        pre_stage4_log = log_dir / "sync_partition_pre_stage4.log"
        post_stage4_log = log_dir / "sync_partition_post_stage4.log"
        block_reorder_log = log_dir / "sync_partition_block_reorder.log"
        opt2_stage1_log = log_dir / "sync_partition_opt2_stage1.log"
        opt2_stage2_log = log_dir / "sync_partition_opt2_stage2.log"
        opt3_log = log_dir / "sync_partition_opt3.log"
        no_rebalance_tagged_log = log_dir / "sync_partition_no_rebalance_kernel_list.log"
        partial_and_log = rebalance_log
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
            dp_log.write_text("", encoding="utf-8")
            rebalance_log.write_text("", encoding="utf-8")
            rebalance_split_log.write_text("", encoding="utf-8")
            pre_stage4_log.write_text("", encoding="utf-8")
            post_stage4_log.write_text("", encoding="utf-8")
            block_reorder_log.write_text("", encoding="utf-8")
            partial_and_log.write_text("", encoding="utf-8")
            opt2_stage1_log.write_text("", encoding="utf-8")
            opt2_stage2_log.write_text("", encoding="utf-8")
            opt3_log.write_text("", encoding="utf-8")
            no_rebalance_tagged_log.write_text("", encoding="utf-8")
        except Exception as exc:
            self.logger.warn(f"[SyncPartition] Failed to clear log {log_path}: {exc}")
        # Build sync-aware PDG locally to avoid any ILP dependency.
        from analysis.program_dependent_graph_with_sync import SyncEdgePDGBuilder

        builder = SyncEdgePDGBuilder(logger=self.logger)
        succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr = builder.build(instrs)
        try:
            builder.print_pdg()
        except Exception as exc:
            self.logger.warn(f"SyncPartitionPass: print_pdg failed: {exc}")
        edge_weights = getattr(builder, "edge_weights", {})
        # self._verify_external_assignment(
        #     Path("scripts/fused_kernel_insts.csv"),
        #     edge_weights=edge_weights,
        # )
        instr_source = getattr(builder, "last_instrs", instrs)
        context["sync_partition_pdg"] = (succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr)
        context["sync_partition_pdg_instrs"] = instr_source
        instr_list = [
            {
                "idx": getattr(ins, "idx", None),
                "lhs": getattr(ins, "lhs", ""),
                "rhs": getattr(ins, "rhs", ""),
                "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
            }
            for ins in instr_source
            if getattr(ins, "idx", None) is not None
        ]
        valid_nodes = {entry["idx"] for entry in instr_list if entry.get("idx") is not None}
        topo_order = [v for v in topo_order if v in valid_nodes]

        if not topo_order:
            topo_order = self._topo_sort(succs, preds)

        # self._dump_pdg_topo(
        #     topo_order=topo_order,
        #     preds=preds,
        #     succs=succs,
        #     instr_list=instr_list,
        # )

        lp_assign = self._longest_path_layering(topo_order, preds, edge_weights)
        context["sync_partition_longest_path"] = lp_assign
        self._log_assignment(
            lp_assign,
            instr_list,
            prefix="[SyncPartition][DP]",
            # log_path=dp_log,
            log_path=log_path,
            append=True,
        )
        chain_infos = context.get("interleaved_chain_info") or []
        chain_stats = context.get("interleaved_chain_stats") or {}
        if chain_infos:
            chain_targets = {info.get("target") for info in chain_infos if info.get("target")}
            chain_lengths = [len(info.get("positions", [])) for info in chain_infos]
            max_len = max(chain_lengths) if chain_lengths else 0
            targets_in_instrs = {
                entry.get("lhs") for entry in instr_list if entry.get("lhs") in chain_targets
            }
            missing_targets = sorted(chain_targets - targets_in_instrs)
            log_lines = [
                "[SyncPartition][ChainRewrite] summary:",
                f"[SyncPartition][ChainRewrite] chains={len(chain_infos)} max_len={max_len} lengths={chain_lengths}",
                f"[SyncPartition][ChainRewrite] reduction_targets_found={len(targets_in_instrs)}",
            ]
            if chain_stats:
                log_lines.append(
                    "[SyncPartition][ChainStats] "
                    f"count={chain_stats.get('count')} "
                    f"max_len={chain_stats.get('max_len')} "
                    f"lengths={chain_stats.get('lengths')}"
                )
            if missing_targets:
                log_lines.append(
                    f"[SyncPartition][ChainRewrite] reduction_targets_missing={missing_targets}"
                )
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(log_lines) + "\n\n\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition] Failed to write chain summary: {exc}")

        enable_rebalance = (
            context and "rebalance_kernel_partition" in context and bool(context["rebalance_kernel_partition"])
        )
        enable_partial_and = (
            context and "enable_partial_and_reduction" in context and bool(context["enable_partial_and_reduction"])
        )
        rebalance_strategy = context.get("rebalance_strategy", "opt1") if isinstance(context, dict) else "opt1"
        # opt1: size-balance -> chain refinement -> peak/global minimization, with optional partial-AND.
        if enable_rebalance and rebalance_strategy == "opt1":
            
            self.logger.info(
                f"[SyncPartition] enable_partial_and_reduction={enable_partial_and}, "
                f"context_keys={list(context.keys()) if isinstance(context, dict) else 'N/A'}"
            )
            try:
                with rebalance_log.open("a", encoding="utf-8") as handle:
                    handle.write(
                        "[SyncPartition] enable_partial_and_reduction="
                        f"{enable_partial_and}, "
                        f"context_keys={list(context.keys()) if isinstance(context, dict) else 'N/A'}\n"
                    )
            except Exception:
                pass
            max_per_kernel = context.get("rebalance_max_instr_per_kernel")
            if max_per_kernel is None:
                mode = context.get("rebalance_max_mode", "half_max")
                kernel_sizes = [len([1 for _, gid in lp_assign.items() if gid == k]) for k in set(lp_assign.values())]
                if mode == "avg":
                    max_per_kernel = max(1, sum(kernel_sizes) // max(1, len(kernel_sizes)))
                    self.logger.info(f"[SyncPartition] rebalance_max_mode=avg, {kernel_sizes=}, {len(kernel_sizes)=}")
                    max_per_kernel = 200
                else:
                    max_per_kernel = max(1, max(kernel_sizes) // 2)
                self.logger.info(
                    f"[SyncPartition] rebalance_max_instr_per_kernel not set, "
                    f"defaulting to {max_per_kernel} (mode={mode})"
                )
            peak_before, counts_before, globals_before = self._peak_kernel_globals(lp_assign, instr_list, skip_kernel0=True)
            context["sync_partition_peak_globals_before"] = peak_before
            peak_kernels = [k for k, v in counts_before.items() if v == peak_before]
            self.logger.info(
                f"[SyncPartition] peak globals before rebalance (skip k0): {peak_before}, "
                f"peak_kernels={peak_kernels}, counts={counts_before}"
            )
            # for k in peak_kernels:
            #     self.logger.info(
            #         f"[SyncPartition] peak kernel {k} globals: {self._format_globals(globals_before.get(k, set()))}"
            #     )
            rebalance_assign = self._rebalance_kernel_partition(
                base_assign=lp_assign,
                instr_list=instr_list,
                instrs_obj=list(instr_source),
                succs=succs,
                edge_weights=edge_weights,
                max_per_kernel=int(max_per_kernel),
                topo_order=topo_order,
                enable_partial_and=enable_partial_and,
            )
            if enable_partial_and:
                try:
                    tmp_assign, tmp_instrs, _ = self._partial_and_reduce(
                        list(instr_source),
                        rebalance_assign,
                        non_mutating=True,
                        log_path=None,
                        log_prefix=None,
                    )
                    tmp_list = [
                        {
                            "idx": getattr(ins, "idx", None),
                            "lhs": getattr(ins, "lhs", ""),
                            "rhs": getattr(ins, "rhs", ""),
                            "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
                        }
                        for ins in tmp_instrs
                        if getattr(ins, "idx", None) is not None
                    ]
                    peak_after, counts_after, globals_after = self._peak_kernel_globals(
                        tmp_assign, tmp_list, skip_kernel0=True
                    )
                except Exception as exc:
                    self.logger.warn(f"[SyncPartition] partial-and peak eval failed: {exc}")
                    peak_after, counts_after, globals_after = self._peak_kernel_globals(
                        rebalance_assign, instr_list, skip_kernel0=True
                    )
            else:
                peak_after, counts_after, globals_after = self._peak_kernel_globals(
                    rebalance_assign, instr_list, skip_kernel0=True
                )
            context["sync_partition_peak_globals_after"] = peak_after
            peak_kernels = [k for k, v in counts_after.items() if v == peak_after]
            self.logger.info(
                f"[SyncPartition] peak globals after rebalance (skip k0): {peak_after}, "
                f"peak_kernels={peak_kernels}, counts={counts_after}"
            )
            # for k in peak_kernels:
            #     self.logger.info(
            #         f"[SyncPartition] peak kernel {k} globals: {self._format_globals(globals_after.get(k, set()))}"
            #     )
            context["sync_partition_rebalance"] = rebalance_assign
            self._log_assignment(
                rebalance_assign,
                instr_list,
                prefix="[SyncPartition][Rebalance]",
                log_path=rebalance_log,
                append=True,
            )
            
            if enable_partial_and:
                try:
                    final_assign, instr_source, par_ctx = self._partial_and_reduce(
                        list(instr_source),
                        final_assign,
                        non_mutating=False,
                        log_path=partial_and_log,
                        log_prefix="[SyncPartition][PartialAnd]",
                    )
                    context.update(par_ctx)
                except Exception as exc:
                    self.logger.warn(f"[SyncPartition] partial-and reduction failed: {exc}")
        
        
        elif enable_rebalance and rebalance_strategy == "opt2":
            from passes.rebalance_opt2 import rebalance_opt2

            self._log_assignment(
                lp_assign,
                instr_list,
                prefix="[SyncPartition][Rebalance][opt2][Pre]",
                log_path=log_path,
                append=True,
            )
            chain_infos = context.get("interleaved_chain_info") or []
            chain_targets = [info.get("target") for info in chain_infos if info.get("target")]
            partial_targets = {
                info.get("target")
                for info in chain_infos
                if info.get("target") and info.get("is_partial")
            }
            partial_generated_lhs = set()
            for info in chain_infos:
                if not info.get("is_partial"):
                    continue
                for entry in info.get("generated_instrs") or []:
                    lhs = entry.get("lhs") if isinstance(entry, dict) else None
                    if lhs:
                        partial_generated_lhs.add(lhs)
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        "[SyncPartition][opt2][Pre][debug] "
                        f"chain_targets={len(chain_targets)}, "
                        f"partial_targets={len(partial_targets)}, "
                        f"partial_generated_lhs={len(partial_generated_lhs)}\n"
                    )
            except Exception:
                pass
            if chain_targets:
                log_lines = ["[SyncPartition][opt2][Pre] chain-type classification:"]
                for entry in instr_list:
                    idx = entry.get("idx")
                    lhs = entry.get("lhs") or ""
                    rhs = entry.get("rhs") or ""
                    if idx is None or not lhs:
                        tag = "non-chain"
                    else:
                        tag = "non-chain"
                        partial_lhs_hit = False
                        if lhs in partial_generated_lhs:
                            partial_lhs_hit = True
                        if not partial_lhs_hit:
                            for t in partial_targets:
                                if lhs == t or lhs.startswith(f"{t}_"):
                                    partial_lhs_hit = True
                                    break
                        partial_hit = False
                        for target in chain_targets:
                            if lhs == target or lhs.startswith(f"{target}_"):
                                tag = "chain"
                                partial_hit = (
                                    target in partial_targets or lhs in partial_generated_lhs
                                )
                                break
                        if tag == "chain" and partial_hit:
                            tag = "chain (partial)"
                    idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                    log_lines.append(
                        f"[SyncPartition][opt2][Pre]   [{idx_str}] {lhs} = {rhs} -> {tag}"
                    )
                    if tag == "non-chain" and partial_lhs_hit:
                        log_lines.append(
                            f"[SyncPartition][opt2][Pre][debug]   [{idx_str}] {lhs} "
                            f"matched partial but target not in chain_targets"
                        )
                try:
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write("\n".join(log_lines) + "\n")
                except Exception as exc:
                    self.logger.warn(f"[SyncPartition] Failed to write opt2 pre classification: {exc}")
            # Clear opt2 logs before each run
            try:
                Path("logs/sync_partition_opt2_stage1.log").write_text("", encoding="utf-8")
                Path("logs/sync_partition_opt2_stage2.log").write_text("", encoding="utf-8")
                Path("logs/sync_partition_opt2_stage3.log").write_text("", encoding="utf-8")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition] Failed to clear opt2 logs: {exc}")
            rebalance_assign = rebalance_opt2(
                lp_assign=lp_assign,
                instr_list=instr_list,
                succs=succs,
                edge_weights=edge_weights,
                chain_infos=context.get("interleaved_chain_info") or [],
                logger=self.logger,
                stage1_log=Path("logs/sync_partition_opt2_stage1.log"),
                stage2_log=Path("logs/sync_partition_opt2_stage2.log"),
                stage3_log=Path("logs/sync_partition_opt2_stage3.log"),
            )
            context["sync_partition_rebalance"] = rebalance_assign
            self._log_assignment(
                rebalance_assign,
                instr_list,
                prefix="[SyncPartition][Rebalance][opt2]",
                log_path=rebalance_log,
                append=True,
            )
            # Opt2 analysis under opt3 resource model (L1 stream threshold).
            try:
                l1_cache_bytes = 131072  # 128 KB
                l1_line_bytes = 128
                active_warps = 35
                eta = 2.0
                if isinstance(context, dict):
                    l1_cache_bytes = int(context.get("l1_cache_bytes", l1_cache_bytes))
                    l1_line_bytes = int(context.get("l1_line_bytes", l1_line_bytes))
                    active_warps = int(context.get("active_warps", active_warps))
                    eta = float(context.get("l1_eta", eta))
                model_threshold = int(
                    max(1, (eta * l1_cache_bytes) // max(1, (active_warps * l1_line_bytes)))
                )
                _peak, counts, globals_map = self._peak_kernel_globals(
                    rebalance_assign, instr_list, skip_kernel0=True
                )
                lines = [
                    "[SyncPartition][opt2][Opt3Model] per-kernel global vars (skip k0):",
                    f"[SyncPartition][opt2][Opt3Model] threshold={model_threshold} "
                    f"(C_L1={l1_cache_bytes} L={l1_line_bytes} A={active_warps} eta={eta})",
                ]
                for gid in sorted(globals_map.keys()):
                    vars_set = globals_map.get(gid, set())
                    tag = "OK" if len(vars_set) <= model_threshold else "EXCEED"
                    lines.append(
                        f"  k{gid}: globals={len(vars_set)} {tag} "
                        f"{{{self._format_globals(vars_set)}}}"
                    )
                if isinstance(context, dict):
                    context["_opt2_opt3model_lines"] = lines
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][opt2] opt3 model log failed: {exc}")
        elif enable_rebalance and rebalance_strategy == "opt3":
            chain_infos = context.get("interleaved_chain_info") or []
            # Clear opt2 logs before each opt3 run (opt3 uses opt2 as base).
            try:
                Path("logs/sync_partition_opt2_stage1.log").write_text("", encoding="utf-8")
                Path("logs/sync_partition_opt2_stage2.log").write_text("", encoding="utf-8")
                Path("logs/sync_partition_opt2_stage3.log").write_text("", encoding="utf-8")
                Path("logs/sync_partition_opt2_kernel_list.log").write_text("", encoding="utf-8")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition] Failed to clear opt2 logs for opt3: {exc}")
            # Build an opt2-style base assignment first (chain-aware).
            from passes.rebalance_opt2 import rebalance_opt2
            base_assign_opt2 = rebalance_opt2(
                lp_assign=lp_assign,
                instr_list=instr_list,
                succs=succs,
                edge_weights=edge_weights,
                chain_infos=chain_infos,
                logger=self.logger,
                stage1_log=Path("logs/sync_partition_opt2_stage1.log"),
                stage2_log=Path("logs/sync_partition_opt2_stage2.log"),
                stage3_log=Path("logs/sync_partition_opt2_stage3.log"),
            )
            # Log opt2-style kernel list built inside opt3 (pre-opt3 adjustment).
            try:
                source_list = instr_source if "instr_source" in locals() and instr_source else instr_list
                idx_to_ins = {
                    getattr(ins, "idx", None): ins for ins in source_list if getattr(ins, "idx", None) is not None
                }
                kernels: Dict[int, List[object]] = defaultdict(list)
                for idx, gid in base_assign_opt2.items():
                    ins = idx_to_ins.get(idx)
                    if ins is not None:
                        kernels[gid].append(ins)
                opt2_kernel_list = [
                    sorted(kernels[k], key=lambda ins: getattr(ins, "idx", 0))
                    for k in sorted(kernels.keys())
                ]
                # Mirror opt2 branch ordering: keep chain insts contiguous (skip kernel0).
                chain_info = context.get("interleaved_chain_info") or context.get("interleaved_chain_stats")
                chain_targets = []
                if isinstance(chain_info, list):
                    for info in chain_info:
                        target = info.get("target") if isinstance(info, dict) else None
                        if target:
                            chain_targets.append(target)
                if chain_targets:
                    chain_targets_set = set(chain_targets)

                    def _is_chain_inst(ins: object) -> bool:
                        lhs = getattr(ins, "lhs", "") or ""
                        for target in chain_targets_set:
                            if lhs == target or lhs.startswith(f"{target}_"):
                                return True
                        return False

                    reordered: List[List[object]] = []
                    for gid, kern in zip(sorted(kernels.keys()), opt2_kernel_list):
                        if gid == 0:
                            reordered.append(kern)
                            continue
                        chain_part = [ins for ins in kern if _is_chain_inst(ins)]
                        non_chain_part = [ins for ins in kern if not _is_chain_inst(ins)]
                        reordered.append(chain_part + non_chain_part)
                    opt2_kernel_list = reordered
                opt2_kernel_log_path = Path("logs/sync_partition_opt2_kernel_list.log")
                with opt2_kernel_log_path.open("w", encoding="utf-8") as handle:
                    handle.write("[SyncPartition][opt2][Reordered] kernel list after chain/non-chain ordering\n")
                    for gid, kern in enumerate(opt2_kernel_list):
                        handle.write(
                            f"[SyncPartition][opt2][Reordered] -- Kernel #{gid} -- ({len(kern)} instructions)\n"
                        )
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(
                                f"[SyncPartition][opt2][Reordered]   [{idx_str}] {lhs} = {rhs}\n"
                            )
                    if isinstance(context, dict):
                        opt3_lines = context.get("_opt2_opt3model_lines")
                        if opt3_lines:
                            handle.write("\n" + "\n".join(opt3_lines) + "\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][opt3] Failed to write opt2 base kernel list: {exc}")
            # Mirror opt2 branch logging for the opt2 base assignment inside opt3.
            self._log_assignment(
                base_assign_opt2,
                instr_list,
                prefix="[SyncPartition][Rebalance][opt2]",
                log_path=rebalance_log,
                append=True,
            )
            # Build chain targets in opt2 kernel list order, and compute lengths by lhs prefix.
            target_set = []
            for info in chain_infos:
                if isinstance(info, dict):
                    target = info.get("target")
                    if target:
                        target_set.append(target)
            target_set = sorted(set(target_set))

            target_order: List[str] = []
            seen_targets: Set[str] = set()
            idx_to_ins = {
                entry.get("idx"): entry
                for entry in instr_list
                if entry.get("idx") is not None
            }
            kernels: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for idx, gid in base_assign_opt2.items():
                ins = idx_to_ins.get(idx)
                if ins is not None:
                    kernels[gid].append(ins)
            for gid in sorted(kernels.keys()):
                kern = sorted(kernels[gid], key=lambda ins: ins.get("idx", 0))
                for ins in kern:
                    lhs = ins.get("lhs") or ""
                    for target in target_set:
                        if target in seen_targets:
                            continue
                        if lhs == target or lhs.startswith(f"{target}_"):
                            seen_targets.add(target)
                            target_order.append(target)
                            break
            for target in target_set:
                if target not in seen_targets:
                    target_order.append(target)

            length_map: Dict[str, int] = {}
            for target in target_order:
                length = 0
                for ins in instr_list:
                    lhs = ins.get("lhs") or ""
                    if lhs == target or lhs.startswith(f"{target}_"):
                        length += 1
                length_map[target] = length

            chain_lengths = [length_map[t] for t in target_order]
            max_chain_len = max(chain_lengths) if chain_lengths else 1
            avg_chain_len = int(sum(chain_lengths) / max(1, len(chain_lengths))) if chain_lengths else 1

            # Log chain targets and lengths (number of insts in chain).
            try:
                chain_log_lines = ["[SyncPartition][opt3] chain targets and lengths:"]
                for target in target_order:
                    chain_log_lines.append(
                        f"[SyncPartition][opt3]   target={target} length={length_map.get(target, 0)}"
                    )
                with opt3_log.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(chain_log_lines) + "\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][opt3] chain log failed: {exc}")
            # opt3 threshold: allow override via context, otherwise use L1 stream threshold model.
            max_globals_ctx = context.get("max_global_vars_per_kernel") if isinstance(context, dict) else None
            peak_before, counts_before, _globals_before = self._peak_kernel_globals_rhs_count(
                base_assign_opt2, instr_list, skip_kernel0=True
            )
            avg_globals = 0
            if counts_before:
                avg_globals = int(sum(counts_before.values()) / max(1, len(counts_before)))
            # L1 stream threshold model (docs/gpu_l1_stream_threshold_model_zh.txt):
            # U_threshold = floor((eta * C_L1) / (A * L))
            l1_cache_bytes = 131072  # 128 KB
            l1_line_bytes = 128
            active_warps = 35
            eta = 2.0
            if isinstance(context, dict):
                l1_cache_bytes = int(context.get("l1_cache_bytes", l1_cache_bytes))
                l1_line_bytes = int(context.get("l1_line_bytes", l1_line_bytes))
                active_warps = int(context.get("active_warps", active_warps))
                eta = float(context.get("l1_eta", eta))
            model_threshold = int(
                max(1, (eta * l1_cache_bytes) // max(1, (active_warps * l1_line_bytes)))
            )
            disable_opt3_after_opt2 = False
            if max_globals_ctx is None:
                # Use average chain length * eta as threshold (user-tunable).
                app_name = None
                pablo_path = None
                if isinstance(context, dict):
                    app_name = (
                        context.get("app_name")
                        or context.get("current_app_name")
                        or context.get("target_app")
                    )
                    pablo_path = (
                        context.get("pablo_path")
                        or context.get("pablo_file")
                        or context.get("sample_path")
                        or context.get("regex_path")
                    )
                chain_eta = resolve_opt3_chain_eta(
                    app_name=app_name,
                    pablo_path=pablo_path,
                    default=OPT3_CHAIN_ETA_DEFAULT,
                )
                pct_dbg = None
                if pablo_path:
                    m_pct = re.search(r"(\d+)\s*pct", str(pablo_path), flags=re.IGNORECASE)
                    if m_pct:
                        try:
                            pct_dbg = int(m_pct.group(1))
                        except Exception:
                            pct_dbg = None
                if isinstance(context, dict) and ("opt3_chain_eta" in context):
                    raw_eta = context.get("opt3_chain_eta", chain_eta)
                    if isinstance(raw_eta, str) and raw_eta.strip().upper() in {"N/A", "NA", "NONE", "NULL"}:
                        chain_eta = 0.0
                    else:
                        try:
                            chain_eta = float(raw_eta)
                        except Exception:
                            chain_eta = 0.0
                if chain_eta <= 0:
                    disable_opt3_after_opt2 = True
                self.logger.info(
                    f"[SyncPartition][opt3] eta_resolved app={app_name} pablo={pablo_path} "
                    f"pct={pct_dbg} eta={chain_eta}"
                )
                max_globals_ctx = max(1, int(avg_chain_len * chain_eta))
            self.logger.info(
                f"[SyncPartition][opt3] max_chain_len={max_chain_len} chain_count={len(chain_infos)} "
                f"avg_globals={avg_globals} threshold={max_globals_ctx} "
                f"(model: C_L1={l1_cache_bytes} L={l1_line_bytes} A={active_warps} eta={eta} "
                f"U_th={model_threshold})"
            )
            try:
                with opt3_log.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"[SyncPartition][opt3] max_chain_len={max_chain_len} "
                        f"avg_chain_len={avg_chain_len} chain_count={len(chain_infos)} lengths={chain_lengths} "
                        f"avg_globals={avg_globals} threshold={max_globals_ctx} "
                        f"(model: C_L1={l1_cache_bytes} L={l1_line_bytes} A={active_warps} eta={eta} "
                        f"U_th={model_threshold})\n"
                    )
            except Exception:
                pass
            # Opt3 pre-eval: total global vars (inputs+outputs) after opt2 base assignment.
            try:
                _peak_base, _counts_base, globals_base = self._peak_kernel_globals_rhs_count(
                    base_assign_opt2, instr_list, skip_kernel0=True
                )
                pre_lines = ["[SyncPartition][opt3][Pre] per-kernel globals (rhs total count, skip k0):"]
                for gid in sorted(globals_base.keys()):
                    pre_lines.append(f"  k{gid}: rhs_global_count={globals_base.get(gid, 0)}")
                with opt3_log.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(pre_lines) + "\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][opt3] pre-eval globals log failed: {exc}")
            # Preserve all three versions for later fusion logic.
            context["sync_partition_dp_assign"] = dict(lp_assign)
            context["sync_partition_opt2_assign"] = dict(base_assign_opt2)

            if disable_opt3_after_opt2:
                rebalance_assign = dict(base_assign_opt2)
                if isinstance(context, dict):
                    context["opt3_eta_fallback_to_opt2"] = True
                self.logger.info(
                    "[SyncPartition][opt3] eta<=0 (or N/A): skip opt3 post-opt2 stages, use opt2 assignment directly."
                )
                try:
                    with opt3_log.open("a", encoding="utf-8") as handle:
                        handle.write(
                            "[SyncPartition][opt3] eta<=0 (or N/A): skip opt3 post-opt2 stages, fallback to opt2.\n"
                        )
                except Exception:
                    pass
            else:
                if isinstance(context, dict):
                    context["opt3_eta_fallback_to_opt2"] = False
                rebalance_assign = self._rebalance_kernel_partition_opt3(
                    base_assign=base_assign_opt2,
                    instr_list=instr_list,
                    topo_order=topo_order,
                    preds=preds,
                    succs=succs,
                    edge_weights=edge_weights,
                    max_globals_per_kernel=int(max_globals_ctx),
                    split_only=bool(context.get("opt3_split_only", False)) if isinstance(context, dict) else False,
                    log_path=opt3_log,
                    context=context,
                )
                self._log_rebalance_mapping(
                    base_assign=base_assign_opt2,
                    new_assign=rebalance_assign,
                    instr_list=instr_list,
                    log_path=opt3_log,
                )
            try:
                _peak, counts_after, globals_after = self._peak_kernel_globals_rhs_count(
                    rebalance_assign, instr_list, skip_kernel0=True
                )
                lines = ["[SyncPartition][opt3] per-kernel global vars (rhs total count, skip k0):"]
                for gid in sorted(globals_after.keys()):
                    lines.append(f"  k{gid}: rhs_global_count={globals_after.get(gid, 0)}")
                # Compare before/after.
                diff_lines = ["[SyncPartition][opt3] per-kernel globals diff (rhs count, skip k0):"]
                all_keys = sorted(set(globals_base.keys()) | set(globals_after.keys()))
                for gid in all_keys:
                    before = globals_base.get(gid, 0)
                    after = globals_after.get(gid, 0)
                    diff_lines.append(f"  k{gid}: {before} -> {after}")
                # Debug: dump k3 idx list and rhs count to reconcile with rebalance log.
                # TEMP: always dump k3 idxs and rhs-global counts during opt3 debug; remove after diagnosis.
                try:
                    idx_to_entry = {
                        e.get("idx"): e for e in instr_list if e.get("idx") is not None
                    }
                    idxs_k3 = [idx for idx in idx_to_entry.keys() if rebalance_assign.get(idx) == 3]
                    lines.append(f"[SyncPartition][opt3][debug] k3_idx_count={len(idxs_k3)}")
                    lines.append(f"[SyncPartition][opt3][debug] k3_idxs={sorted(idxs_k3)}")

                    def _rhs_global_count(idx: int, global_vars: set) -> int:
                        ins = idx_to_entry.get(idx)
                        if not ins:
                            return 0
                        rhs = ins.get("rhs") or ""
                        return sum(1 for v in self._extract_vars(rhs) if v in global_vars)

                    # Reconstruct global_vars using same logic as _peak_kernel_globals_rhs_count.
                    def_map = { (e.get("lhs") or ""): e.get("idx") for e in instr_list if e.get("lhs") }
                    uses_by_var = defaultdict(set)
                    for e in instr_list:
                        idx = e.get("idx")
                        if idx is None:
                            continue
                        for v in self._extract_vars(e.get("rhs") or ""):
                            uses_by_var[v].add(idx)
                    global_vars = set()
                    for var, uses in uses_by_var.items():
                        if isinstance(var, str) and var.startswith("CC__"):
                            global_vars.add(var)
                            continue
                        def_idx = def_map.get(var)
                        if def_idx is None or def_idx not in rebalance_assign:
                            continue
                        for use_idx in uses:
                            if use_idx not in rebalance_assign:
                                continue
                            if rebalance_assign.get(def_idx) != rebalance_assign.get(use_idx):
                                global_vars.add(var)
                                break

                    k3_counts = [(idx, _rhs_global_count(idx, global_vars)) for idx in sorted(idxs_k3)]
                    total_k3 = sum(c for _, c in k3_counts)
                    lines.append(f"[SyncPartition][opt3][debug] k3_rhs_global_total={total_k3}")
                    top = sorted(k3_counts, key=lambda x: x[1], reverse=True)[:10]
                    lines.append(f"[SyncPartition][opt3][debug] k3_top_rhs_counts={top}")
                except Exception as exc:
                    lines.append(f"[SyncPartition][opt3][debug] k3_debug_failed: {exc}")
                with opt3_log.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(lines) + "\n")
                    handle.write("\n".join(diff_lines) + "\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][opt3] failed to log globals: {exc}")
            context["sync_partition_rebalance"] = rebalance_assign
            context["sync_partition_opt3_assign"] = dict(rebalance_assign)
            # Custom ordered logging: keep base kernel order, append moved chains at the end.
            try:
                instr_list_order = [e.get("idx") for e in instr_list if e.get("idx") is not None]
                idx_to_entry = {
                    e.get("idx"): e for e in instr_list if e.get("idx") is not None
                }
                chain_targets_set = set()
                chain_info = context.get("interleaved_chain_info") or context.get("interleaved_chain_stats")
                if isinstance(chain_info, list):
                    for info in chain_info:
                        target = info.get("target") if isinstance(info, dict) else None
                        if target:
                            chain_targets_set.add(target)
                partial_targets_set = set(context.get("interleaved_partial_chain_targets") or [])
                chain_targets = sorted(chain_targets_set)
                target_order: List[str] = []
                seen_targets: Set[str] = set()
                kernels_by_base: Dict[int, List[int]] = defaultdict(list)
                for idx, gid in base_assign_opt2.items():
                    kernels_by_base[gid].append(idx)
                for gid in sorted(kernels_by_base.keys()):
                    for idx in sorted(kernels_by_base[gid]):
                        ins = idx_to_entry.get(idx, {})
                        lhs = ins.get("lhs") or ""
                        for target in chain_targets:
                            if target in seen_targets:
                                continue
                            if lhs == target or lhs.startswith(f"{target}_"):
                                seen_targets.add(target)
                                target_order.append(target)
                                break
                for target in chain_targets:
                    if target not in seen_targets:
                        target_order.append(target)
                target_to_idxs: Dict[str, List[int]] = {}
                for target in target_order:
                    idxs = [
                        idx for idx, ins in idx_to_entry.items()
                        if (ins.get("lhs") or "") == target or (ins.get("lhs") or "").startswith(f"{target}_")
                    ]
                    target_to_idxs[target] = [idx for idx in instr_list_order if idx in set(idxs)]
                partial_targets_set = set(context.get("interleaved_partial_chain_targets") or [])
                chain_idx_set: Set[int] = set()
                partial_idx_set: Set[int] = set()
                for idx, ins in idx_to_entry.items():
                    lhs = ins.get("lhs") or ""
                    for target in chain_targets:
                        if lhs == target or lhs.startswith(f"{target}_"):
                            chain_idx_set.add(idx)
                            break
                    for target in partial_targets_set:
                        if lhs == target or lhs.startswith(f"{target}_"):
                            partial_idx_set.add(idx)
                            break
                idx_pos = {idx: i for i, idx in enumerate(instr_list_order)}

                def _build_order_map(assign: Dict[int, int]) -> Dict[int, List[int]]:
                    order_map: Dict[int, List[int]] = defaultdict(list)
                    gids = sorted(set(assign.values()), key=lambda x: float(x))

                    def _rank(idx: int) -> int:
                        if idx in chain_idx_set:
                            return 0
                        if idx in partial_idx_set:
                            return 1
                        return 2

                    for gid in gids:
                        members = [idx for idx in instr_list_order if assign.get(idx) == gid]
                        if not members:
                            continue
                        member_set = set(members)
                        indeg: Dict[int, int] = {idx: 0 for idx in members}
                        local_succ: Dict[int, List[int]] = {idx: [] for idx in members}
                        for idx in members:
                            for p in preds.get(idx, []):
                                if p in member_set:
                                    indeg[idx] += 1
                                    local_succ[p].append(idx)
                        ready = [idx for idx in members if indeg[idx] == 0]
                        ready.sort(key=lambda i: (_rank(i), idx_pos.get(i, 10**9)))
                        ordered: List[int] = []
                        while ready:
                            cur = ready.pop(0)
                            ordered.append(cur)
                            for nxt in local_succ.get(cur, []):
                                indeg[nxt] -= 1
                                if indeg[nxt] == 0:
                                    ready.append(nxt)
                            ready.sort(key=lambda i: (_rank(i), idx_pos.get(i, 10**9)))
                        if len(ordered) != len(members):
                            # Fallback: keep deterministic grouped order if local DAG is incomplete.
                            ordered = sorted(members, key=lambda i: (_rank(i), idx_pos.get(i, 10**9)))
                        order_map[gid] = ordered
                    return order_map

                pre_split = None
                if isinstance(context, dict):
                    pre_split = context.get("opt3_pre_split_assign")
                pre_split_order_map = None
                if isinstance(context, dict):
                    pre_split_order_map = context.get("opt3_pre_split_order_map")
                post_split_order_map = None
                if isinstance(context, dict):
                    post_split_order_map = context.get("opt3_post_split_order_map")

                # Pre-split kernel list -> sync_partition_rebalance.log
                use_pre = pre_split if isinstance(pre_split, dict) else rebalance_assign
                if isinstance(pre_split_order_map, dict):
                    order_map_pre = pre_split_order_map
                else:
                    order_map_pre = _build_order_map(use_pre)
                self._log_assignment_with_order(
                    use_pre,
                    instr_list,
                    prefix="[SyncPartition][Rebalance][opt3]",
                    order_map=order_map_pre,
                    log_path=rebalance_log,
                    append=True,
                )

                # Post-split kernel list -> sync_partition_rebalance_split.log
                if isinstance(pre_split, dict):
                    if isinstance(post_split_order_map, dict):
                        order_map_post = post_split_order_map
                    else:
                        order_map_post = _build_order_map(rebalance_assign)
                    non_chain_idxs_post: Set[int] = set()
                    for e in instr_list:
                        idx = e.get("idx")
                        if idx is None:
                            continue
                        lhs = e.get("lhs") or ""
                        is_chain_or_partial = False
                        for t in chain_targets_set:
                            if lhs == t or lhs.startswith(f"{t}_"):
                                is_chain_or_partial = True
                                break
                        if not is_chain_or_partial:
                            for t in partial_targets_set:
                                if lhs == t or lhs.startswith(f"{t}_"):
                                    is_chain_or_partial = True
                                    break
                        if not is_chain_or_partial:
                            non_chain_idxs_post.add(idx)
                    self._log_assignment_with_order(
                        rebalance_assign,
                        instr_list,
                        prefix="[SyncPartition][Rebalance][opt3][split]",
                        order_map=order_map_post,
                        non_chain_idxs=non_chain_idxs_post,
                        log_path=rebalance_split_log,
                        append=True,
                    )
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][Rebalance][opt3] ordered log failed: {exc}")
        elif enable_rebalance and rebalance_strategy == "split_kernel1":
            try:
                Path("logs/sync_partition_split_kernel1_initial_kernel_list.log").write_text("", encoding="utf-8")
                Path("logs/sync_partition_split_kernel1_final_kernel_list.log").write_text("", encoding="utf-8")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition] Failed to clear split_kernel1 logs: {exc}")
        elif enable_rebalance:
            self.logger.info(
                f"[SyncPartition] rebalance skipped: rebalance_strategy={rebalance_strategy}"
            )

        final_assign = context.get("sync_partition_rebalance") or lp_assign

        
        instr_list = [
            {
                "idx": getattr(ins, "idx", None),
                "lhs": getattr(ins, "lhs", ""),
                "rhs": getattr(ins, "rhs", ""),
                "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
            }
            for ins in instr_source
            if getattr(ins, "idx", None) is not None
        ]
        if enable_rebalance and rebalance_strategy == "opt1":
            # Rebuild sync-aware PDG after partial-and to include new instructions.
            builder_s4 = SyncEdgePDGBuilder(logger=self.logger)
            succs_s4, _preds_s4, _def_map_s4, _uses_by_idx_s4, _uses_by_var_s4, topo_order_s4, _csr_s4 = builder_s4.build(
                instr_source
            )
            edge_weights_s4 = getattr(builder_s4, "edge_weights", {})
            self._log_assignment(
                final_assign,
                instr_list,
                prefix="[SyncPartition][PreStage4]",
                log_path=pre_stage4_log,
                append=True,
            )
            final_assign = self._stage4_fix_edges(
                dict(final_assign),
                succs=succs_s4,
                edge_weights=edge_weights_s4,
                instr_list=instr_list,
                topo_order=topo_order_s4,
                log_path=str(post_stage4_log) if post_stage4_log else None,
            )
            if enable_partial_and:
                self._log_assignment(
                    final_assign,
                    instr_list,
                    prefix="[SyncPartition][PartialAnd][PostStage4]",
                    log_path=post_stage4_log,
                    append=True,
                )

        # Rebuild PDG for block reorder using final instructions.
        builder_block = SyncEdgePDGBuilder(logger=self.logger)
        _succs_block, _preds_block, _dmap_block, _u_idx_block, _u_var_block, _topo_block, _csr_block = (
            builder_block.build(instr_source)
        )
        context["sync_partition_pdg"] = (
            _succs_block,
            _preds_block,
            _dmap_block,
            _u_idx_block,
            _u_var_block,
            _topo_block,
            _csr_block,
        )
        context["sync_partition_pdg_instrs"] = instr_source
        context["sync_partition_final_pdg"] = context["sync_partition_pdg"]
        context["sync_partition_final_pdg_instrs"] = instr_source

        kernel_ids = None
        use_rewrite = (
            (context and "used_interleaved_rewrite_pass" in context and bool(context["used_interleaved_rewrite_pass"]))
            or (context and "use_interleaved_rewrite_pass" in context and bool(context["use_interleaved_rewrite_pass"]))
            or (context and "interleaved_chain_info" in context and bool(context["interleaved_chain_info"]))
        )
        enable_sparsity = (
            context and "use_cc_sparsity_reorder" in context and bool(context["use_cc_sparsity_reorder"])
        )
        enable_block_reorder = (
            context and "use_sync_partition_block_reorder" in context and bool(context["use_sync_partition_block_reorder"])
        )
        # print out all keys in context for debugging
        # self.logger.info(f"[SyncPartition] Context keys: {list(context.keys()) if context else 'No context'}")
        self.logger.info(f"[SyncPartition] {use_rewrite=}, {enable_sparsity=}, {enable_block_reorder=}")
        sparsity_map: Dict[str, float] = {}
        if use_rewrite and enable_sparsity:
            sparsity_path = context.get("cc_sparsity_path")
            if sparsity_path:
                sparsity_path = Path(sparsity_path)
            else:
                sparsity_path = Path("build/cc_buffers_sparsity.csv")
                if not sparsity_path.exists():
                    alt_path = Path("build/cc_buffers.sparsity.csv")
                    if alt_path.exists():
                        sparsity_path = alt_path
            sparsity_map = self._load_cc_sparsity(sparsity_path)

        block_map = None
        if enable_block_reorder:
            block_map = self._reorder_kernel_blocks(
                final_assign,
                instr_list,
                _preds_block,
                _succs_block,
                kernel_ids=kernel_ids,
                sparsity_map=sparsity_map if use_rewrite else None,
            )
        context["sync_partition_reordered_blocks"] = block_map
        if block_map:
            self._log_assignment(
                final_assign,
                instr_list,
                prefix="[SyncPartition][BlockReorder]",
                block_map=block_map,
                log_path=block_reorder_log,
                append=True,
            )

        # Build kernel list from assignment for downstream and metrics.
        idx_to_ins = {
            getattr(ins, "idx", None): ins for ins in instr_source if getattr(ins, "idx", None) is not None
        }
        kernels: Dict[int, List[object]] = defaultdict(list)
        for idx, gid in final_assign.items():
            ins = idx_to_ins.get(idx)
            if ins is not None:
                kernels[gid].append(ins)
        kernel_gid_order = sorted(kernels.keys(), key=float)
        if block_map:
            self.logger.info("[SyncPartition] Building kernels from reordered blocks.")
            for gid, blocks in block_map.items():
                ordered_idxs: List[int] = []
                for block in blocks:
                    ordered_idxs.extend(block)
                ordered_instrs = [idx_to_ins[i] for i in ordered_idxs if i in idx_to_ins]
                if ordered_instrs:
                    kernels[gid] = ordered_instrs
            kernel_gid_order = sorted(kernels.keys(), key=float)
        kernel_list = [sorted(kernels[k], key=lambda ins: getattr(ins, "idx", 0)) for k in kernel_gid_order]
        if block_map:
            kernel_list = [kernels[k] for k in kernel_gid_order]
        
        
        # Opt3: keep kernel count consistent with DP/opt2 baseline (allow empty kernels).
        # if enable_rebalance and rebalance_strategy == "opt3":
        #     dp_assign = context.get("sync_partition_dp_assign") if isinstance(context, dict) else None
        #     opt2_assign = context.get("sync_partition_opt2_assign") if isinstance(context, dict) else None
        #     max_expected = 0
        #     for assign in (dp_assign, opt2_assign, final_assign):
        #         if isinstance(assign, dict) and assign:
        #             max_expected = max(max_expected, max(assign.values()))
        #     # rebuild kernel_list to include empty kernels up to max_expected
        #     kernel_id_set = set(kernels.keys())
        #     has_float = any(isinstance(k, float) for k in kernel_id_set)
        #     if max_expected > 0 and not has_float:
        #         if block_map:
        #             kernel_list = [kernels.get(k, []) for k in range(0, int(max_expected) + 1)]
        #         else:
        #             kernel_list = [
        #                 sorted(kernels.get(k, []), key=lambda ins: getattr(ins, "idx", 0))
        #                 for k in range(0, int(max_expected) + 1)
        #             ]
        
        def _group_kernel_list_by_family(
            kernel_list_in: List[List[object]],
            kernel_gid_order_in: List[float],
        ) -> List[List[object]]:
            family_re = re.compile(r"^(m\d+|at\d+inarow)(?:_|$)")
            chain_targets_ctx = set(context.get("interleaved_chain_targets") or [])
            partial_targets_ctx = set(context.get("interleaved_partial_chain_targets") or [])
            partial_lhs_ctx = set(context.get("interleaved_partial_chain_lhs") or [])

            def _has_flag(ins: object, names: List[str]) -> bool:
                for n in names:
                    v = getattr(ins, n, None)
                    if isinstance(v, bool) and v:
                        return True
                    if isinstance(v, str) and v.lower() in {"1", "true", "yes", "chain", "partial"}:
                        return True
                return False

            def _is_chain_like_inst(ins: object) -> bool:
                lhs = getattr(ins, "lhs", "") or ""
                rhs = getattr(ins, "rhs", "") or ""
                if lhs in chain_targets_ctx:
                    return True
                if _has_flag(ins, ["is_chain_inst", "chain_inst", "in_chain", "is_chain"]):
                    return True
                return bool(re.match(r"^(m\d+|at\d+inarow)$", lhs)) and ("_adv_" in rhs)

            def _is_partial_like_inst(ins: object) -> bool:
                lhs = getattr(ins, "lhs", "") or ""
                rhs = getattr(ins, "rhs", "") or ""
                if lhs in partial_lhs_ctx:
                    return True
                base = lhs.split("_", 1)[0]
                if base in partial_targets_ctx:
                    return True
                if _has_flag(ins, ["is_partial_chain_inst", "partial_chain_inst", "is_partial_chain"]):
                    return True
                if "_adv_" in lhs or "_tail_and" in lhs:
                    return True
                if "pablo.Advance(" in rhs:
                    return True
                return False

            def _family(ins: object) -> str:
                lhs = getattr(ins, "lhs", "") or ""
                m = family_re.match(lhs)
                return m.group(1) if m else ""

            reordered: List[List[object]] = []
            for gid, kern in zip(kernel_gid_order_in, kernel_list_in):
                if gid == 0:
                    reordered.append(kern)
                    continue
                fam_order: List[str] = []
                fam_to_instrs: Dict[str, List[object]] = defaultdict(list)
                others: List[object] = []
                for ins in kern:
                    fam = _family(ins)
                    if fam and (_is_chain_like_inst(ins) or _is_partial_like_inst(ins)):
                        if fam not in fam_to_instrs:
                            fam_order.append(fam)
                        fam_to_instrs[fam].append(ins)
                    else:
                        others.append(ins)
                grouped: List[object] = []
                for fam in fam_order:
                    grouped.extend(fam_to_instrs[fam])
                reordered.append(grouped + others)
            return reordered

        def _split_kernel1_after_grouping(
            kernel_list_in: List[List[object]],
            kernel_gid_order_in: List[float],
        ) -> List[List[object]]:
            chain_targets_order: List[str] = []
            chain_info_ctx = context.get("interleaved_chain_info") or []
            chain_stats_ctx = context.get("interleaved_chain_stats") or []
            for seq in (chain_info_ctx, chain_stats_ctx):
                if not isinstance(seq, list):
                    continue
                for info in seq:
                    if not isinstance(info, dict):
                        continue
                    target = info.get("target")
                    if target and target not in chain_targets_order:
                        chain_targets_order.append(target)
            if not chain_targets_order:
                for target in (context.get("interleaved_chain_targets") or []):
                    if target and target not in chain_targets_order:
                        chain_targets_order.append(target)
            chain_targets_ctx = set(chain_targets_order)
            partial_targets_ctx = set(context.get("interleaved_partial_chain_targets") or [])
            partial_lhs_ctx = set(context.get("interleaved_partial_chain_lhs") or [])

            def _has_flag(ins: object, names: List[str]) -> bool:
                for n in names:
                    v = getattr(ins, n, None)
                    if isinstance(v, bool) and v:
                        return True
                    if isinstance(v, str) and v.lower() in {"1", "true", "yes", "chain", "partial"}:
                        return True
                return False

            def _is_chain_or_partial(ins: object) -> bool:
                lhs = getattr(ins, "lhs", "") or ""
                rhs = getattr(ins, "rhs", "") or ""
                if lhs in chain_targets_ctx or lhs in partial_lhs_ctx:
                    return True
                base = lhs.split("_", 1)[0]
                if base in partial_targets_ctx:
                    return True
                if _has_flag(ins, ["is_chain_inst", "chain_inst", "in_chain", "is_chain"]):
                    return True
                if _has_flag(ins, ["is_partial_chain_inst", "partial_chain_inst", "is_partial_chain"]):
                    return True
                if "_adv_" in lhs or "_tail_and" in lhs:
                    return True
                if "pablo.Advance(" in rhs:
                    return True
                return bool(re.match(r"^(m\d+|at\d+inarow)$", lhs)) and ("_adv_" in rhs)

            def _owner_target(ins: object) -> str:
                lhs = getattr(ins, "lhs", "") or ""
                if lhs in chain_targets_ctx:
                    return lhs
                base = lhs.split("_", 1)[0]
                if base in chain_targets_ctx or base in partial_targets_ctx:
                    return base
                if lhs in partial_lhs_ctx:
                    return base
                if ("_adv_" in lhs or "_tail_and" in lhs) and re.match(r"^[A-Za-z][A-Za-z0-9]*\d+$", base):
                    return base
                if re.match(r"^[A-Za-z][A-Za-z0-9]*\d+$", lhs):
                    return lhs
                return ""

            def _belongs_to_target(ins: object, target: str) -> bool:
                owner = _owner_target(ins)
                return bool(owner) and owner == target

            if 1 not in kernel_gid_order_in:
                return kernel_list_in
            k1_pos = kernel_gid_order_in.index(1)
            k1 = kernel_list_in[k1_pos]
            present_targets_order: List[str] = []
            seen_targets: Set[str] = set()
            for ins in k1:
                if not _is_chain_or_partial(ins):
                    continue
                owner = _owner_target(ins)
                if owner and owner not in seen_targets:
                    seen_targets.add(owner)
                    present_targets_order.append(owner)
            if not present_targets_order:
                return kernel_list_in
            split_parts: List[List[object]] = []
            assigned_ids: Set[int] = set()
            for target in present_targets_order:
                part: List[object] = []
                for ins in k1:
                    idx = getattr(ins, "idx", None)
                    if idx in assigned_ids:
                        continue
                    if _belongs_to_target(ins, target):
                        part.append(ins)
                        if idx is not None:
                            assigned_ids.add(idx)
                if part:
                    split_parts.append(part)
            if not split_parts:
                return kernel_list_in
            others: List[object] = []
            for ins in k1:
                idx = getattr(ins, "idx", None)
                if idx is not None and idx in assigned_ids:
                    continue
                if not _is_chain_or_partial(ins):
                    others.append(ins)
                else:
                    others.append(ins)
            split_parts[-1].extend(others)
            if isinstance(context, dict):
                context["split_kernel1_subkernels"] = len(split_parts)
            start_gid = 1.0 + 1.0 / (len(split_parts) + 1.0)
            end_gid = 1.0 + len(split_parts) / (len(split_parts) + 1.0)
            self.logger.info(
                f"[SyncPartition][split_kernel1] k1 split to {len(split_parts)} kernels "
                f"(k{start_gid:.6f} ~ k{end_gid:.6f})"
            )
            try:
                app_name = ""
                if isinstance(context, dict):
                    app_name = (
                        context.get("app_name")
                        or context.get("current_app_name")
                        or context.get("target_app")
                        or ""
                    )
                csv_path = Path("results/motivation/split_kernel1_counts.csv")
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                write_header = not csv_path.exists()
                with csv_path.open("a", encoding="utf-8", newline="") as f:
                    import csv as _csv
                    w = _csv.writer(f)
                    if write_header:
                        w.writerow(["app", "splitnumber"])
                    w.writerow([app_name, len(split_parts)])
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][split_kernel1] failed to write split count csv: {exc}")
            try:
                split_log = log_dir / "sync_partition_split_kernel1_initial_kernel_list.log"
                with split_log.open("a", encoding="utf-8") as handle:
                    handle.write(
                        "[SyncPartition][split_kernel1][Mid] split kernel #1 into subkernels before renumbering\n"
                    )
                    for sub_idx, kern in enumerate(split_parts, start=1):
                        # Keep debug-only float ids strictly within (1, 2) so they
                        # never overlap with the original kernel #2 meaning.
                        gid = 1.0 + sub_idx / (len(split_parts) + 1.0)
                        handle.write(
                            f"[SyncPartition][split_kernel1][Mid] -- Kernel #{gid:.6f} -- ({len(kern)} instructions)\n"
                        )
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(
                                f"[SyncPartition][split_kernel1][Mid]   [{idx_str}] {lhs} = {rhs}\n"
                            )
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][split_kernel1] mid split log failed: {exc}")
            return kernel_list_in[:k1_pos] + split_parts + kernel_list_in[k1_pos + 1 :]

        # Post-build ordering/logging hooks (independent of max_expected branch).
        # No-rebalance mode: keep rewrite-related insts grouped
        # (chain-like / partial-like / others) without changing assignment.
        if no_input_context or (not enable_rebalance):
            kernel_list = _group_kernel_list_by_family(kernel_list, kernel_gid_order)

            try:
                # tagged_log_path = log_dir / "sync_partition_no_rebalance_kernel_list.log"
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write("[SyncPartition][NoRebalance][Reordered] kernel list after grouping\n")
                    for gid, kern in enumerate(kernel_list):
                        handle.write(
                            f"[SyncPartition][NoRebalance][Reordered] -- Kernel #{gid} -- ({len(kern)} instructions)\n"
                        )
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(
                                f"[SyncPartition][NoRebalance][Reordered]   [{idx_str}] {lhs} = {rhs}\n"
                            )
                chain_infos = context.get("interleaved_chain_info") or []
                chain_targets = [info.get("target") for info in chain_infos if info.get("target")]
                partial_targets = {
                    info.get("target")
                    for info in chain_infos
                    if info.get("target") and info.get("is_partial")
                }
                partial_generated_lhs = set()
                for info in chain_infos:
                    if not info.get("is_partial"):
                        continue
                    for entry in info.get("generated_instrs") or []:
                        lhs = entry.get("lhs") if isinstance(entry, dict) else None
                        if lhs:
                            partial_generated_lhs.add(lhs)
                with tagged_log_path.open("w", encoding="utf-8") as handle:
                    handle.write("[SyncPartition][NoRebalance][Tagged] kernel list after grouping\n")
                    for gid, kern in enumerate(kernel_list):
                        handle.write(
                            f"[SyncPartition][NoRebalance][Tagged] -- Kernel #{gid} -- ({len(kern)} instructions)\n"
                        )
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            if idx is None or not lhs:
                                tag = "non-chain"
                            else:
                                tag = "non-chain"
                                partial_lhs_hit = False
                                if lhs in partial_generated_lhs:
                                    partial_lhs_hit = True
                                if not partial_lhs_hit:
                                    for t in partial_targets:
                                        if lhs == t or lhs.startswith(f"{t}_"):
                                            partial_lhs_hit = True
                                            break
                                partial_hit = False
                                for target in chain_targets:
                                    if lhs == target or lhs.startswith(f"{target}_"):
                                        tag = "chain"
                                        partial_hit = (
                                            target in partial_targets or lhs in partial_generated_lhs
                                        )
                                        break
                                if tag == "chain" and partial_hit:
                                    tag = "chain (partial)"
                            handle.write(
                                f"[SyncPartition][NoRebalance][Tagged]   [{idx_str}] {lhs} = {rhs} -> {tag}\n"
                            )
            except Exception:
                pass

        if enable_rebalance and rebalance_strategy == "split_kernel1":
            # split_kernel1 is a localized chain-isolation experiment on top of the
            # rewrite/no-rebalance kernel list: we first reuse the same family-grouped
            # layout as rewrite-only, then split only the original kernel #1 into
            # one subkernel per full chain. This is intentionally different from opt2,
            # which globally repartitions all chains and non-chain instructions.
            kernel_list = _group_kernel_list_by_family(kernel_list, kernel_gid_order)
            try:
                log_path = log_dir / "sync_partition_split_kernel1_initial_kernel_list.log"
                with log_path.open("w", encoding="utf-8") as handle:
                    handle.write("[SyncPartition][split_kernel1][Initial] kernel list before split_kernel1\n")
                    for gid, kern in enumerate(kernel_list):
                        handle.write(f"[SyncPartition][split_kernel1][Initial] -- Kernel #{gid} -- ({len(kern)} instructions)\n")
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(f"[SyncPartition][split_kernel1][Initial]   [{idx_str}] {lhs} = {rhs}\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][split_kernel1] initial kernel-list log failed: {exc}")

            kernel_list = _split_kernel1_after_grouping(kernel_list, kernel_gid_order)
            kernel_gid_order = [float(i) for i in range(len(kernel_list))]
            final_assign = {}
            for gid, kern in enumerate(kernel_list):
                for ins in kern:
                    idx = getattr(ins, "idx", None)
                    if idx is not None:
                        final_assign[idx] = gid
            context["sync_partition_rebalance"] = dict(final_assign)

        # For opt2 (and opt3 eta-fallback-to-opt2): keep chain blocks contiguous
        # by pushing non-chain to the end (skip kernel0).
        if (
            enable_rebalance
            and (
                rebalance_strategy == "opt2"
                or (
                    rebalance_strategy == "opt3"
                    and isinstance(context, dict)
                    and bool(context.get("opt3_eta_fallback_to_opt2"))
                )
            )
        ):
            chain_info = context.get("interleaved_chain_info") or context.get("interleaved_chain_stats")
            chain_targets = []
            chain_targets_set = set()

            def _is_chain_inst(ins: object) -> bool:
                lhs = getattr(ins, "lhs", "") or ""
                for target in chain_targets_set:
                    if lhs == target or lhs.startswith(f"{target}_"):
                        return True
                return False

            if isinstance(chain_info, list):
                for info in chain_info:
                    target = info.get("target") if isinstance(info, dict) else None
                    if target:
                        chain_targets.append(target)
            if chain_targets:
                chain_targets_set = set(chain_targets)

                reordered: List[List[object]] = []
                for gid, kern in zip(kernel_gid_order, kernel_list):
                    if gid == 0:
                        reordered.append(kern)
                        continue
                    chain_part = [ins for ins in kern if _is_chain_inst(ins)]
                    non_chain_part = [ins for ins in kern if not _is_chain_inst(ins)]
                    reordered.append(chain_part + non_chain_part)
                kernel_list = reordered
            # Mark chain insts for downstream codegen.
            for kern in kernel_list:
                for ins in kern:
                    try:
                        ins.is_chain_inst = _is_chain_inst(ins)
                    except Exception:
                        pass
            # Log reordered kernel list for opt2-style chain/non-chain ordering.
            try:
                if rebalance_strategy == "opt2":
                    self.logger.info("[SyncPartition][opt2][Reordered] Logging kernel list after chain/non-chain ordering.")
                    log_path = log_dir / "sync_partition_opt2_kernel_list.log"
                    header = "[SyncPartition][opt2][Reordered] kernel list after chain/non-chain ordering\n"
                    prefix = "[SyncPartition][opt2][Reordered]"
                else:
                    self.logger.info(
                        "[SyncPartition][opt3][FallbackFinal][Reordered] "
                        "Logging kernel list after opt2-style chain/non-chain ordering."
                    )
                    log_path = log_dir / "sync_partition_opt3_fallback_final_kernel_list.log"
                    header = (
                        "[SyncPartition][opt3][FallbackFinal][Reordered] "
                        "kernel list after opt2-style chain/non-chain ordering\n"
                    )
                    prefix = "[SyncPartition][opt3][FallbackFinal]"
                with log_path.open("w", encoding="utf-8") as handle:
                    handle.write(header)
                    for gid, kern in enumerate(kernel_list):
                        handle.write(f"{prefix} -- Kernel #{gid} -- ({len(kern)} instructions)\n")
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(f"{prefix}   [{idx_str}] {lhs} = {rhs}\n")
                    if isinstance(context, dict) and rebalance_strategy == "opt2":
                        opt3_lines = context.get("_opt2_opt3model_lines")
                        if opt3_lines:
                            handle.write("\n" + "\n".join(opt3_lines) + "\n")
            except Exception:
                pass
        elif enable_rebalance and rebalance_strategy == "split_kernel1":
            try:
                self.logger.info(
                    "[SyncPartition][split_kernel1][Final] Logging final kernel list after split_kernel1."
                )
                log_path = log_dir / "sync_partition_split_kernel1_final_kernel_list.log"
                header = "[SyncPartition][split_kernel1][Final] kernel list after final build\n"
                prefix = "[SyncPartition][split_kernel1][Final]"
                with log_path.open("w", encoding="utf-8") as handle:
                    handle.write(header)
                    for gid, kern in enumerate(kernel_list):
                        handle.write(f"{prefix} -- Kernel #{gid} -- ({len(kern)} instructions)\n")
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(f"{prefix}   [{idx_str}] {lhs} = {rhs}\n")
            except Exception:
                pass
        elif enable_rebalance and rebalance_strategy == "opt3":
            try:
                self.logger.info(
                    "[SyncPartition][opt3][Final] Logging final kernel list with compact integer kernel ids."
                )
                log_path = log_dir / "sync_partition_opt3_final_kernel_list.log"
                header = "[SyncPartition][opt3][Final] kernel list after final build\n"
                prefix = "[SyncPartition][opt3][Final]"
                with log_path.open("w", encoding="utf-8") as handle:
                    handle.write(header)
                    for gid, kern in enumerate(kernel_list):
                        handle.write(f"{prefix} -- Kernel #{gid} -- ({len(kern)} instructions)\n")
                        for ins in kern:
                            idx = getattr(ins, "idx", None)
                            lhs = getattr(ins, "lhs", "")
                            rhs = getattr(ins, "rhs", "")
                            idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                            handle.write(f"{prefix}   [{idx_str}] {lhs} = {rhs}\n")
            except Exception:
                pass
            
        metrics_def_map, metrics_uses_by_idx, metrics_uses_by_var = self._build_def_use_from_rhs(
            list(instr_source)
        )
        for ins in instr_source:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            if idx in metrics_uses_by_idx:
                try:
                    ins.uses = list(metrics_uses_by_idx[idx])
                except Exception:
                    pass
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
        # Disabled advance958_debug.log logging.
        # try:
        #     log_path = Path("logs/advance958_debug.log")
        #     log_path.parent.mkdir(parents=True, exist_ok=True)
        #     for ins in instr_source:
        #         lhs = getattr(ins, "lhs", "") or ""
        #         rhs_raw = getattr(ins, "rhs", "") or ""
        #         if lhs == "advance958" or "pablo.Advance(1, 1)" in rhs_raw or "pablo.Advance(1,1)" in rhs_raw:
        #             idx = getattr(ins, "idx", None)
        #             lines = [
        #                 "[sync_partition_pass][before_metrics_collect]",
        #                 f"idx={idx}",
        #                 f"lhs={lhs}",
        #                 f"rhs={rhs_raw}",
        #                 f"uses_attr={list(getattr(ins, 'uses', []) or [])}",
        #                 f"metrics_uses_by_idx={list(metrics_uses_by_idx.get(idx, []))}",
        #                 "",
        #             ]
        #             with log_path.open("a", encoding="utf-8") as handle:
        #                 handle.write("\n".join(lines) + "\n")
        # except Exception:
        #     pass
        try:
            self.metrics_reporter.collect(
                kernels=kernel_list,
                instrs=list(instr_source),
                pdg_data=metrics_pdg_data,
                liveness_ctx=liveness_ctx,
                strategy="sync_partition",
            )
        except Exception as exc:
            self.logger.warn(f"SyncPartitionPass: metrics collection failed: {exc}")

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
            log_lines = ["[SyncPartition] kernel_io globals (from metrics_reporter):"]
            for gid in sorted(kernel_io_globals.keys()):
                unique = sorted(set(kernel_io_globals[gid]))
                log_lines.append(
                    f"[SyncPartition] kernel {gid} kernel_io globals ({len(unique)}): {', '.join(unique)}"
                )
            log_lines.append("[SyncPartition] kernel_io inputs (from metrics_reporter):")
            for gid in sorted(kernel_io_inputs.keys()):
                unique = sorted(set(kernel_io_inputs[gid]))
                log_lines.append(
                    f"[SyncPartition] kernel {gid} kernel_io inputs ({len(unique)}): {', '.join(unique)}"
                )
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(log_lines) + "\n")
        except Exception as exc:
            self.logger.warn(f"[SyncPartition] Failed to write kernel_io globals: {exc}")

        try:
            final_instr_list = [
                {
                    "idx": getattr(ins, "idx", None),
                    "lhs": getattr(ins, "lhs", ""),
                    "rhs": getattr(ins, "rhs", ""),
                    "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
                }
                for ins in instr_source
                if getattr(ins, "idx", None) is not None
            ]
            _peak, _counts, kernel_globals = self._peak_kernel_globals(
                final_assign, final_instr_list, skip_kernel0=False
            )
            log_lines = ["[SyncPartition] final kernel globals:"]
            all_globals: Set[str] = set()
            max_kernel = None
            max_count = -1
            for k in sorted(kernel_globals.keys()):
                all_globals.update(kernel_globals[k])
                if len(kernel_globals[k]) > max_count:
                    max_count = len(kernel_globals[k])
                    max_kernel = k
                line = (
                    f"[SyncPartition] kernel {k} globals ({len(kernel_globals[k])}): "
                    f"{self._format_globals(kernel_globals[k])}"
                )
                log_lines.append(line)
            log_lines.append(
                f"[SyncPartition] total globals: {len(all_globals)}"
            )
            self.logger.info(f"[SyncPartition] total globals: {len(all_globals)}")
            if max_kernel is not None:
                log_lines.append(
                    f"[SyncPartition] max kernel globals: {max_count} (kernel {max_kernel})"
                )
                self.logger.info(
                    f"[SyncPartition] max kernel globals: {max_count} (kernel {max_kernel})"
                )
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(log_lines) + "\n")
            except Exception as exc:
                self.logger.warn(f"[SyncPartition] Failed to write final globals to log: {exc}")
        except Exception as exc:
            self.logger.warn(f"[SyncPartition] Failed to log final kernel globals: {exc}")

        context["sync_partition_kernel_list"] = kernel_list
        context["sync_partition_instrs"] = list(instr_source)
        context["sync_partition_pdg"] = metrics_pdg_data
        return context

    # ------------------------------------------------------------------ #
    # A) Minimum layering via longest-path DP
    # ------------------------------------------------------------------ #
    def _longest_path_layering(
        self,
        topo_order: List[int],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
        edge_weights: Dict[Tuple[int, int], int],
    ) -> Dict[int, int]:
        g: Dict[int, int] = {}
        for v in topo_order:
            best = 0
            for u in preds.get(v, []):
                if u < 0:
                    continue
                w = edge_weights.get((u, v), 1)
                best = max(best, g.get(u, 0) + w)
            g[v] = best
        return g

    # ------------------------------------------------------------------ #
    # C) Min-kernel then minimize spill (heuristic, no ILP)
    # ------------------------------------------------------------------ #
    def _min_spill_with_fixed_layers(
        self,
        instr_list: List[Dict[str, Any]],
        topo_order: List[int],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
        edge_weights: Dict[Tuple[int, int], int],
        base_assign: Dict[int, int],
    ) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int]]:
        """
        Priority-lexicographic objective:
          1) kernel_count minimized (fixed by longest-path DP -> K_min)
          2) spill edges minimized under layer bounds.

        We compute earliest/lastest feasible layers under the fixed K_min,
        then greedily pick a layer for each node to reduce cross-layer def-use edges.
        """
        if not base_assign:
            return {}, {}, {}

        # K_min = 1 + max layer from DP assignment
        max_layer = max(base_assign.values())
        k_min = max_layer + 1

        # earliest layer = DP longest-path (already minimal)
        earliest = dict(base_assign)

        # latest layer (reverse DP): sinks can be as late as k_min - 1
        latest: Dict[int, int] = {v: k_min - 1 for v in earliest.keys()}
        for v in reversed(topo_order):
            if v not in earliest:
                continue
            for s in succs.get(v, []):
                if s in latest:
                    w = edge_weights.get((v, s), 1)
                    latest[v] = min(latest[v], latest[s] - w)
            latest[v] = max(latest[v], earliest[v])

        # def-use edges for spill estimation
        def_map: Dict[str, int] = {}
        for ins in instr_list:
            lhs = ins.get("lhs") or ""
            if lhs:
                def_map[lhs] = ins.get("idx")

        use_edges: Dict[int, Set[int]] = defaultdict(set)
        for ins in instr_list:
            idx = ins.get("idx")
            rhs = ins.get("rhs") or ""
            if idx is None or not rhs:
                continue
            for var in self._extract_vars(rhs):
                src = def_map.get(var)
                if src is not None and src != idx:
                    use_edges[src].add(idx)

        assign: Dict[int, int] = {}
        # greedy assignment in topo order within [earliest, latest]
        for v in topo_order:
            if v not in earliest:
                continue
            lo = earliest[v]
            hi = latest[v]
            best_k = lo
            best_cost = None
            for k in range(lo, hi + 1):
                cost = 0
                # spill is boolean per variable: if any cross-layer def/use exists, count once
                for u in use_edges.get(v, set()):
                    if u in assign and assign[u] != k:
                        cost = 1
                        break
                if cost == 0:
                    for u, uses in use_edges.items():
                        if v in uses and u in assign and assign[u] != k:
                            cost = 1
                            break
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    best_k = k
            assign[v] = best_k

        return assign, earliest, latest

    def _rebalance_kernel_partition(
        self,
        base_assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        instrs_obj: List[object],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        edge_weights: Dict[Tuple[int, int], int],
        max_per_kernel: int,
        topo_order: List[int] | None = None,
        enable_partial_and: bool = False,
    ) -> Dict[int, int]:
        """
        Rebalance instruction counts while preserving the minimum kernel count.

        Strategy (greedy):
          - Do not move from kernel 0.
          - For each kernel k >= 1 with count > max_per_kernel, move a suffix of
            shift-heavy instructions to kernel k+1.
          - When moving a node, also move all of its successors that are still
            in kernel k to preserve dependency order.
        """
        assign = dict(base_assign)
        if not assign or max_per_kernel <= 0:
            return assign

        idx_to_meta = {entry["idx"]: entry for entry in instr_list if entry.get("idx") is not None}
        lhs_to_idx: Dict[str, int] = {}
        for idx, meta in idx_to_meta.items():
            lhs = meta.get("lhs") or ""
            if lhs and lhs not in lhs_to_idx:
                lhs_to_idx[lhs] = idx
        kernel_ids = sorted(set(assign.values()))
        if len(kernel_ids) <= 1:
            return assign

        def _is_shift_like(entry: Dict[str, Any]) -> bool:
            lhs = entry.get("lhs") or ""
            rhs = entry.get("rhs") or ""
            if lhs.endswith("_tail_and"):
                return True
            if "_adv_" in lhs:
                return True
            return "pablo.Advance" in rhs

        def _kernel_sizes(cur_assign: Dict[int, int]) -> Dict[int, int]:
            sizes: Dict[int, int] = defaultdict(int)
            for _, gid in cur_assign.items():
                sizes[gid] += 1
            return sizes

        def _chain_prefix(lhs: str) -> str | None:
            if "_adv_" in lhs:
                return lhs.split("_adv_", 1)[0]
            return None

        preds_local: Dict[int, List[int]] = defaultdict(list)
        for u, vs in succs.items():
            for v in vs:
                preds_local[v].append(u)

        def_use_by_var: Dict[str, Set[int]] = defaultdict(set)
        for meta in instr_list:
            idx = meta.get("idx")
            if idx is None:
                continue
            rhs = meta.get("rhs") or ""
            for var in self._extract_vars(rhs):
                def_use_by_var[var].add(idx)

        def _violates_sync(cur_assign: Dict[int, int], moved: Set[int]) -> bool:
            for u in moved:
                gu = cur_assign.get(u)
                if gu is None:
                    continue
                for v in succs.get(u, []):
                    if edge_weights.get((u, v), 0) != 1:
                        continue
                    gv = cur_assign.get(v)
                    if gv is None:
                        continue
                    if gv < gu + 1:
                        return True
                for p in preds_local.get(u, []):
                    if edge_weights.get((p, u), 0) != 1:
                        continue
                    gp = cur_assign.get(p)
                    if gp is None:
                        continue
                    if gu < gp + 1:
                        return True
            return False

        def _push_sync_forward(assign_map: Dict[int, int], seeds: Set[int]) -> Tuple[bool, Set[int]]:
            max_gid = max(kernel_ids) if kernel_ids else 0
            queue = list(seeds)
            in_queue = set(queue)
            moved: Set[int] = set()
            while queue:
                node = queue.pop()
                in_queue.discard(node)
                g_node = assign_map.get(node)
                if g_node is None:
                    continue
                for p in preds_local.get(node, []):
                    if edge_weights.get((p, node), 0) != 1:
                        continue
                    g_pred = assign_map.get(p)
                    if g_pred is None:
                        continue
                    if g_node <= g_pred:
                        new_gid = g_pred + 1
                        if new_gid > max_gid:
                            return False, moved
                        assign_map[node] = new_gid
                        g_node = new_gid
                        moved.add(node)
                for s in succs.get(node, []):
                    if edge_weights.get((node, s), 0) != 1:
                        continue
                    g_succ = assign_map.get(s)
                    if g_succ is None:
                        continue
                    if g_succ <= g_node:
                        new_gid = g_node + 1
                        if new_gid > max_gid:
                            return False, moved
                        assign_map[s] = new_gid
                        moved.add(s)
                        if s not in in_queue:
                            queue.append(s)
                            in_queue.add(s)
            return True, moved

        def _pull_data_succs(assign_map: Dict[int, int], seeds: Set[int]) -> Set[int]:
            queue = list(seeds)
            seen = set(queue)
            moved: Set[int] = set()
            while queue:
                u = queue.pop()
                gu = assign_map.get(u)
                if gu is None:
                    continue
                for v in succs.get(u, []):
                    if edge_weights.get((u, v), 0) != 0:
                        continue
                    gv = assign_map.get(v)
                    if gv is None:
                        continue
                    if gv < gu:
                        assign_map[v] = gu
                        moved.add(v)
                        if v not in seen:
                            queue.append(v)
                            seen.add(v)
            return moved

        def _pull_def_use(assign_map: Dict[int, int], seeds: Set[int]) -> Set[int]:
            queue = list(seeds)
            seen = set(queue)
            moved: Set[int] = set()
            while queue:
                def_idx = queue.pop()
                g_def = assign_map.get(def_idx)
                if g_def is None:
                    continue
                meta = idx_to_meta.get(def_idx, {})
                lhs = meta.get("lhs") or ""
                if not lhs:
                    continue
                for use_idx in def_use_by_var.get(lhs, set()):
                    g_use = assign_map.get(use_idx)
                    if g_use is None:
                        continue
                    if g_use < g_def:
                        assign_map[use_idx] = g_def
                        moved.add(use_idx)
                        if use_idx not in seen:
                            queue.append(use_idx)
                            seen.add(use_idx)
            return moved

        def _fix_sync_all(assign_map: Dict[int, int]) -> bool:
            max_gid = max(kernel_ids) if kernel_ids else 0
            queue = deque(assign_map.keys())
            in_queue = set(queue)
            while queue:
                u = queue.popleft()
                in_queue.discard(u)
                gu = assign_map.get(u)
                if gu is None:
                    continue
                for v in succs.get(u, []):
                    if edge_weights.get((u, v), 0) != 1:
                        continue
                    gv = assign_map.get(v)
                    if gv is None:
                        continue
                    if gv < gu + 1:
                        new_gid = gu + 1
                        if new_gid > max_gid:
                            return False
                        assign_map[v] = new_gid
                        if v not in in_queue:
                            queue.append(v)
                            in_queue.add(v)
            return True


        def _attempt_move(
            k: int,
            cur_assign: Dict[int, int],
            phase: str,
        ) -> Tuple[Dict[int, int], bool, int]:
            if k == 0 or k + 1 not in kernel_ids:
                return cur_assign, False, 0
            members = [idx for idx, gid in cur_assign.items() if gid == k]
            members_sorted = sorted(members)
            move_set: Set[int] = set()
            swap_back: Set[int] = set()

            def _add_with_succs(start_idx: int) -> None:
                stack = [start_idx]
                while stack:
                    cur = stack.pop()
                    if cur in move_set:
                        continue
                    if cur_assign.get(cur) == k:
                        move_set.add(cur)
                    for s in succs.get(cur, []):
                        if s not in move_set:
                            stack.append(s)

            if phase == "chain":
                # Prefer completing chains in k+1 (move advs whose base AND is in k+1).
                chain_candidates: List[int] = []
                for idx in members_sorted:
                    meta = idx_to_meta.get(idx, {})
                    lhs = meta.get("lhs") or ""
                    prefix = _chain_prefix(lhs)
                    if not prefix:
                        continue
                    base_idx = lhs_to_idx.get(prefix)
                    if base_idx is not None and cur_assign.get(base_idx) == k + 1:
                        chain_candidates.append(idx)
                for idx in chain_candidates:
                    _add_with_succs(idx)
                    # If we already relieved pressure, stop.
                    if len(members) - len(move_set) <= max_per_kernel:
                        break

                # If chain moves push k+1 over the limit, swap back some shift-like nodes.
                def _can_move_back(idx: int) -> bool:
                    for p in preds_local.get(idx, []):
                        if cur_assign.get(p, k) > k:
                            return False
                    return True

                if move_set:
                    moved_out = len(move_set)
                    k1_members = [idx for idx, gid in cur_assign.items() if gid == k + 1]
                    excess = max(0, (len(k1_members) + moved_out) - max_per_kernel)
                    if excess > 0:
                        for idx in reversed(sorted(k1_members)):
                            meta = idx_to_meta.get(idx, {})
                            if not _is_shift_like(meta):
                                continue
                            if not _can_move_back(idx):
                                continue
                            swap_back.add(idx)
                            if len(swap_back) >= excess:
                                break
                        if swap_back:
                            moved_out -= len(swap_back)

            if len(members) <= max_per_kernel and not move_set:
                return cur_assign, False, 0

            # Move shift-like instructions from the end until under threshold.
            for idx in reversed(members_sorted):
                if len(members) - len(move_set) <= max_per_kernel:
                    break
                meta = idx_to_meta.get(idx, {})
                if not _is_shift_like(meta):
                    continue
                _add_with_succs(idx)

            if not move_set:
                return cur_assign, False, 0

            new_assign = dict(cur_assign)
            for idx in move_set:
                new_assign[idx] = k + 1
            if phase == "chain" and move_set:
                for idx in swap_back:
                    new_assign[idx] = k
            ok, _moved_sync = _push_sync_forward(new_assign, move_set | swap_back)
            if not ok:
                # self.logger.info(
                #     f"[SyncPartition][Rebalance] phase={phase} k{k}->k{k+1} violates sync edges"
                # )
                return cur_assign, False, 0
            return new_assign, True, len(move_set)

        def _eval_peak(assign_map: Dict[int, int]) -> Tuple[int, Dict[int, int], Dict[int, Set[str]]]:
            if not enable_partial_and:
                return self._peak_kernel_globals(assign_map, instr_list, skip_kernel0=True)
            try:
                tmp_assign, tmp_instrs, _ = self._partial_and_reduce(
                    list(instrs_obj),
                    assign_map,
                    non_mutating=True,
                    log_path=None,
                    log_prefix=None,
                )
                tmp_list = [
                    {
                        "idx": getattr(ins, "idx", None),
                        "lhs": getattr(ins, "lhs", ""),
                        "rhs": getattr(ins, "rhs", ""),
                        "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
                    }
                    for ins in tmp_instrs
                    if getattr(ins, "idx", None) is not None
                ]
                return self._peak_kernel_globals(tmp_assign, tmp_list, skip_kernel0=True)
            except Exception as exc:
                self.logger.warn(f"[SyncPartition][Rebalance] partial-and eval failed: {exc}")
                return self._peak_kernel_globals(assign_map, instr_list, skip_kernel0=True)

        changed = True
        iterations = 0
        phase = "balance"
        while changed and iterations < 32:
            iterations += 1
            changed = False
            sizes = _kernel_sizes(assign)
            prev_assign = dict(assign)
            peak_before = counts_before = globals_before = None
            if phase == "peak":
                peak_before, counts_before, globals_before = _eval_peak(assign)
            for k in kernel_ids:
                new_assign, did_move, moved = _attempt_move(k, assign, phase)
                if not did_move:
                    continue
                new_sizes = _kernel_sizes(new_assign)
                accept = False
                if phase == "balance":
                    # Primary: enforce size threshold regardless of peak.
                    if sizes.get(k, 0) > max_per_kernel and new_sizes.get(k, 0) <= max_per_kernel:
                        accept = True
                    elif sizes.get(k, 0) > max_per_kernel:
                        accept = True
                elif phase == "chain":
                    # Chain refinement: keep within size threshold.
                    if new_sizes.get(k, 0) <= max_per_kernel:
                        accept = True
                else:
                    # Peak phase: defer evaluation until after full sweep.
                    accept = True
                if accept:
                    # self.logger.info(
                    #     f"[SyncPartition][Rebalance] phase={phase} iter={iterations} move from k{k} "
                    #     f"moved={moved} sizes={new_sizes}"
                    # )
                    assign = new_assign
                    changed = True

            if not _fix_sync_all(assign):
                # self.logger.info(
                #     f"[SyncPartition][Rebalance] phase={phase} iter={iterations} "
                #     "sync fix failed; reverting changes"
                # )
                assign = prev_assign
                break

            if phase == "peak":
                peak_after, counts_after, globals_after = _eval_peak(assign)
                peak_kernels = [k for k, v in counts_after.items() if v == peak_after]
                # self.logger.info(
                #     f"[SyncPartition][Rebalance] phase={phase} iter={iterations} sizes={sizes} "
                #     f"peak={peak_after} peak_kernels={peak_kernels}"
                # )
                for k in peak_kernels:
                    # self.logger.info(
                    #     f"[SyncPartition][Rebalance] phase={phase} iter={iterations} peak kernel {k} globals: "
                    #     f"{self._format_globals(globals_after.get(k, set()))}"
                    # )
                    pass
                if peak_before is not None and peak_after > peak_before:
                    # self.logger.info(
                    #     f"[SyncPartition][Rebalance] phase={phase} iter={iterations} peak worsened "
                    #     f"{peak_before}->{peak_after}, reverting moves"
                    # )
                    assign = prev_assign
                    break
            if phase == "balance":
                # Stop balance phase once all kernels satisfy the size threshold.
                sizes = _kernel_sizes(assign)
                if all(sz <= max_per_kernel for k, sz in sizes.items() if k != 0):
                    # self.logger.info("[SyncPartition][Rebalance] switching phase balance -> chain")
                    phase = "chain"
            elif phase == "chain":
                # Once chain refinement stabilizes, switch to peak optimization.
                if not changed:
                    # self.logger.info("[SyncPartition][Rebalance] switching phase chain -> peak")
                    phase = "peak"

        return assign

    def _stage4_fix_edges(
        self,
        assign_map: Dict[int, int],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        edge_weights: Dict[Tuple[int, int], int],
        instr_list: List[Dict[str, Any]] | None = None,
        topo_order: List[int] | None = None,
        log_path: str | None = None,
    ) -> Dict[int, int]:
        """Final micro-fix: clamp g(v) into feasible [earliest, latest] ranges."""
        if not assign_map:
            return assign_map
        max_gid = max(assign_map.values())
        if topo_order:
            order = [n for n in topo_order if n in assign_map]
            missing = sorted(set(assign_map.keys()) - set(order))
            order.extend(missing)
        else:
            order = sorted(assign_map.keys())
        succs_all: Dict[int, Set[int]] = defaultdict(set)
        for u, vs in succs.items():
            succs_all[u].update(vs)
        log_file = Path(log_path) if log_path else None
        preds_all: Dict[int, Set[int]] = defaultdict(set)
        for u, vs in succs_all.items():
            for v in vs:
                preds_all[v].add(u)

        # Earliest feasible layers (longest path DP).
        earliest: Dict[int, int] = {}
        for v in order:
            best = 0
            for p in preds_all.get(v, set()):
                w = edge_weights.get((p, v), 0)
                best = max(best, earliest.get(p, 0) + w)
            earliest[v] = best

        # Latest feasible layers given max_gid (reverse DP).
        latest: Dict[int, int] = {v: max_gid for v in assign_map.keys()}
        for v in reversed(order):
            cur = latest.get(v, max_gid)
            for s in succs_all.get(v, set()):
                w = edge_weights.get((v, s), 0)
                cur = min(cur, latest.get(s, max_gid) - w)
            latest[v] = max(cur, earliest.get(v, 0))

        infeasible = [v for v in latest if earliest.get(v, 0) > latest[v]]
        if infeasible:
            msg = f"[SyncPartition][Stage4] infeasible nodes: {infeasible[:10]}"
            # self.logger.warn(msg)
            if log_file:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")

        moved_any = False
        for v, g in list(assign_map.items()):
            lo = earliest.get(v, 0)
            hi = latest.get(v, max_gid)
            new_g = min(max(g, lo), hi)
            if new_g != g:
                msg = f"[SyncPartition][Stage4] clamp idx={v} {g}->{new_g} (lo={lo}, hi={hi})"
                # self.logger.info(msg)
                if log_file:
                    log_file.parent.mkdir(parents=True, exist_ok=True)
                    with log_file.open("a", encoding="utf-8") as fh:
                        fh.write(msg + "\n")
                assign_map[v] = new_g
                moved_any = True
        if not moved_any:
            msg = "[SyncPartition][Stage4] no moves needed"
            # self.logger.info(msg)
            if log_file:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                with log_file.open("a", encoding="utf-8") as fh:
                    fh.write(msg + "\n")
        return assign_map

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _topo_sort(
        self,
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
    ) -> List[int]:
        nodes = set(succs.keys()) | set(preds.keys())
        indeg = {n: len(preds.get(n, [])) for n in nodes}
        q = deque([n for n, d in indeg.items() if d == 0])
        order = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in succs.get(u, []):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        return order

    def _collect_non_cc_globals(
        self,
        instr_list: List[Dict[str, Any]],
        assign: Dict[int, int],
    ) -> Dict[str, Any]:
        if not assign:
            return {"kernel_globals": {}, "all_globals": []}

        idx_to_ins = {ins["idx"]: ins for ins in instr_list if ins.get("idx") is not None}

        def_map: Dict[str, int] = {}
        uses_by_var: Dict[str, Set[int]] = defaultdict(set)
        for ins in instr_list:
            idx = ins.get("idx")
            lhs = ins.get("lhs") or ""
            rhs = ins.get("rhs") or ""
            if idx is None:
                continue
            if lhs:
                def_map[lhs] = idx
            if rhs:
                for var in self._extract_vars(rhs):
                    uses_by_var[var].add(idx)

        global_vars: Set[str] = set()
        for var, def_idx in def_map.items():
            if var.startswith("CC__"):
                continue
            if def_idx not in assign:
                continue
            for use_idx in uses_by_var.get(var, set()):
                if use_idx not in assign:
                    continue
                if assign.get(use_idx) != assign.get(def_idx):
                    global_vars.add(var)
                    break

        kernel_to_instrs: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in assign.items():
            kernel_to_instrs[gid].append(idx)
        for gid in kernel_to_instrs:
            kernel_to_instrs[gid].sort()

        kernel_globals: Dict[int, List[str]] = {}
        all_globals: List[str] = []
        seen_global: Set[str] = set()
        for gid in sorted(kernel_to_instrs.keys()):
            ordered: List[str] = []
            seen_local: Set[str] = set()
            for idx in kernel_to_instrs[gid]:
                ins = idx_to_ins.get(idx)
                if not ins:
                    continue
                for name in (ins.get("lhs") or "",):
                    if name and name in global_vars and name not in seen_local:
                        ordered.append(name)
                        seen_local.add(name)
                rhs = ins.get("rhs") or ""
                for var in self._extract_vars(rhs):
                    if var in global_vars and var not in seen_local:
                        ordered.append(var)
                        seen_local.add(var)
            kernel_globals[gid] = ordered
            for name in ordered:
                if name not in seen_global:
                    seen_global.add(name)
                    all_globals.append(name)

        return {"kernel_globals": kernel_globals, "all_globals": all_globals}

    def _peak_kernel_globals(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        skip_kernel0: bool = True,
    ) -> Tuple[int, Dict[int, int], Dict[int, Set[str]]]:
        # First decide which vars are truly global: def/use crosses kernels.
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
        # Treat CC__ vars as global inputs. Others require cross-kernel def/use.
        for var, uses in uses_by_var.items():
            if isinstance(var, str) and var.startswith("CC__"):
                global_vars.add(var)
                continue
            def_idx = def_map.get(var)
            if def_idx is None or def_idx not in assign:
                continue
            for use_idx in uses:
                if use_idx not in assign:
                    continue
                if assign.get(def_idx) != assign.get(use_idx):
                    global_vars.add(var)
                    break
        # Ensure final kernel's last instruction output is treated as global.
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

        # Count per-kernel presence of global vars.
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

    def _peak_kernel_globals_rhs_count(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        skip_kernel0: bool = True,
    ) -> Tuple[int, Dict[int, int], Dict[int, int]]:
        # First decide which vars are truly global: def/use crosses kernels.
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
        # Ensure final kernel's last instruction output is treated as global.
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

        # Count total occurrences of global vars in RHS per kernel (no de-dup).
        kernel_counts: Dict[int, int] = defaultdict(int)
        per_kernel_total: Dict[int, int] = defaultdict(int)
        for ins in instr_list:
            idx = ins.get("idx")
            if idx is None or idx not in assign:
                continue
            gid = assign[idx]
            if skip_kernel0 and gid == 0:
                continue
            rhs = ins.get("rhs") or ""
            count = 0
            for var in self._extract_vars(rhs):
                if var in global_vars:
                    count += 1
            per_kernel_total[gid] += count
        peak = max(per_kernel_total.values()) if per_kernel_total else 0
        return peak, dict(per_kernel_total), dict(per_kernel_total)

    def _format_globals(self, globals_set: Set[str]) -> str:
        def _key(name: str) -> tuple:
            return (0, name) if name.startswith("CC__") else (1, name)
        return ", ".join(sorted(globals_set, key=_key))

    def _partial_and_reduce(
        self,
        instrs: List[object],
        assign: Dict[int, int],
        non_mutating: bool,
        log_path: Path | None = None,
        log_prefix: str | None = None,
    ) -> Tuple[Dict[int, int], List[object], Dict[str, object]]:
        from utils.ir_types import IRInstruction

        def_map: Dict[str, int] = {}
        for ins in instrs:
            lhs = getattr(ins, "lhs", "")
            if lhs:
                def_map[lhs] = getattr(ins, "idx", None)

        new_instrs: List[object] = []
        new_assign = dict(assign)
        next_new_idx = -1
        log_lines: List[str] = []
        pending_inserts: Dict[int, List[object]] = defaultdict(list)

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
            if ins_kernel == 0:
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
                if k == 0 or k == ins_kernel or len(vars_in_k) < 2:
                    continue
                dep_indices = [
                    def_map.get(v)
                    for v in vars_in_k
                    if def_map.get(v) is not None and assign.get(def_map.get(v)) == k
                ]
                # If we cannot locate any deps in this kernel, skip creating a temp.
                if not dep_indices:
                    continue
                tmp_name = f"{lhs}_partial_k{k}"
                tmp_rhs = "(" + " & ".join(vars_in_k) + ")"
                tmp_ins = IRInstruction(tmp_name, tmp_rhs, next_new_idx)
                tmp_ins.kernel_group = k
                new_assign[next_new_idx] = k
                next_new_idx -= 1
                # Insert after the latest dependency in kernel k.
                last_dep_idx = max(dep_indices)
                pending_inserts[last_dep_idx].append(tmp_ins)
                replacements[k] = tmp_name
                prefix = log_prefix or "[PartialAndReduction]"
                log_lines.append(f"{prefix} {tmp_name} = {tmp_rhs} (kernel {k})")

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
                prefix = log_prefix or "[PartialAndReduction]"
                log_lines.append(f"{prefix} {lhs} rewritten to {new_rhs} (kernel {ins_kernel})")
            else:
                new_instrs.append(ins)

            if idx in pending_inserts:
                new_instrs.extend(pending_inserts.pop(idx))

        if pending_inserts:
            for insert_idx in sorted(pending_inserts.keys()):
                new_instrs.extend(pending_inserts[insert_idx])
            pending_inserts.clear()

        # Renumber to preserve dependency order and avoid negative IDs.
        idx_remap: Dict[int, int] = {}
        next_idx = 0
        for ins in new_instrs:
            old_idx = getattr(ins, "idx", None)
            if old_idx is None:
                continue
            idx_remap[old_idx] = next_idx
            if getattr(ins, "original_idx", None) is None:
                setattr(ins, "original_idx", old_idx)
            setattr(ins, "idx", next_idx)
            next_idx += 1

        if idx_remap:
            new_assign = {idx_remap.get(k, k): v for k, v in new_assign.items() if k in idx_remap}

        par_ctx: Dict[str, object] = {
            "partial_and_reduction_assign": new_assign,
            "partial_and_reduction_instrs": new_instrs,
        }
        if log_lines and not non_mutating and log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write("\n".join(log_lines) + "\n")
            except Exception as exc:
                self.logger.warn(f"[PartialAndReduction] Failed to write log: {exc}")

        return new_assign, new_instrs, par_ctx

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

    def _log_assignment(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        prefix: str,
        block_map: Dict[int, List[List[int]]] | None = None,
        log_path: Path | None = None,
        append: bool = True,
    ) -> None:
        self.logger.info(f"{prefix} Logging kernel assignment:")
        if not assign:
            return
        grouped: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in assign.items():
            grouped[gid].append(idx)
        idx_to_ins = {ins.get("idx"): ins for ins in instr_list}
        lines: List[str] = []
        kernel_count = len(grouped)
        global_vars = self._global_vars_for_assignment(assign, instr_list)
        lines.append(f"{prefix} ================================================")
        lines.append(f"{prefix} kernel_count={kernel_count}")
        lines.append(f"{prefix} global_vars_count={len(global_vars)}")
        if global_vars:
            lines.append(f"{prefix} global_vars={global_vars}")
        for gid in sorted(grouped.keys()):
            ids = sorted(grouped[gid])
            header = f"{prefix} -- Kernel #{gid} -- ({len(ids)} instructions)"
            # self.logger.info(header)
            lines.append(header)
            blocks = block_map.get(gid) if block_map else None
            # self.logger.info(f"{prefix}    assigned blocks: {len(blocks) if blocks else 'N/A'}")
            if blocks:
                for b_idx, block in enumerate(blocks, start=1):
                    block_header = f"{prefix}   -- Block {b_idx} -- ({len(block)} instructions)"
                    lines.append(block_header)
                    for idx in block:
                        ins = idx_to_ins.get(idx, {})
                        line = f"{prefix}   [{idx:04d}] {ins.get('lhs','')} = {ins.get('rhs','')}"
                        lines.append(line)
            else:
                for idx in ids:
                    ins = idx_to_ins.get(idx, {})
                    line = f"{prefix}   [{idx:04d}] {ins.get('lhs','')} = {ins.get('rhs','')}"
                    # self.logger.info(line)
                    lines.append(line)
        lines.append(f"{prefix} ================================================")
        if log_path is None:
            log_path = Path(__file__).resolve().parents[1] / "logs" / "sync_partition_assignments.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            content = "\n".join(lines) + "\n"
            if append and log_path.exists():
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(content)
            else:
                log_path.write_text(content, encoding="utf-8")
        except Exception as exc:
            self.logger.warn(f"{prefix} Failed to write log to {log_path}: {exc}")

    def _log_assignment_with_order(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        prefix: str,
        order_map: Dict[int, List[int]],
        non_chain_idxs: Set[int] | None = None,
        log_path: Path | None = None,
        append: bool = True,
    ) -> None:
        self.logger.info(f"{prefix} Logging kernel assignment (custom order):")
        if not assign:
            return
        idx_to_ins = {ins.get("idx"): ins for ins in instr_list}
        lines: List[str] = []
        kernel_count = len({gid for gid in assign.values()})
        global_vars = self._global_vars_for_assignment(assign, instr_list)
        lines.append(f"{prefix} ================================================")
        lines.append(f"{prefix} kernel_count={kernel_count}")
        lines.append(f"{prefix} global_vars_count={len(global_vars)}")
        if global_vars:
            lines.append(f"{prefix} global_vars={global_vars}")
        for gid in sorted(order_map.keys()):
            ids = order_map.get(gid, [])
            header = f"{prefix} -- Kernel #{gid} -- ({len(ids)} instructions)"
            lines.append(header)
            for idx in ids:
                ins = idx_to_ins.get(idx, {})
                tag = " [non-chain]" if (non_chain_idxs is not None and idx in non_chain_idxs) else ""
                line = f"{prefix}   [{idx:04d}] {ins.get('lhs','')} = {ins.get('rhs','')}{tag}"
                lines.append(line)
        lines.append(f"{prefix} ================================================")
        if log_path is None:
            log_path = Path(__file__).resolve().parents[1] / "logs" / "sync_partition_assignments.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            content = "\n".join(lines) + "\n"
            if append and log_path.exists():
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(content)
            else:
                log_path.write_text(content, encoding="utf-8")
        except Exception as exc:
            self.logger.warn(f"{prefix} Failed to write log to {log_path}: {exc}")

    def _reorder_kernel_blocks(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        kernel_ids: Optional[List[int]] = None,
        sparsity_map: Dict[str, float] | None = None,
    ) -> Dict[int, List[List[int]]]:
        self.logger.info("[SyncPartition] Reordering instructions within kernels into blocks.")
        if not assign:
            return {}
        grouped: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in assign.items():
            grouped[gid].append(idx)
        if kernel_ids is None:
            kernel_id_set = set(grouped.keys())
        else:
            kernel_id_set = set(kernel_ids)

        block_map: Dict[int, List[List[int]]] = {}
        idx_to_ins = {ins.get("idx"): ins for ins in instr_list}
        for gid, ids in grouped.items():
            if gid not in kernel_id_set:
                continue
            node_set = set(ids)
            succ_in_kernel = {i: [s for s in succs.get(i, []) if s in node_set] for i in node_set}
            pred_in_kernel = {i: [p for p in preds.get(i, []) if p in node_set and p >= 0] for i in node_set}
            sinks = [i for i in node_set if not succ_in_kernel.get(i)]
            sinks.sort()

            visited: Set[int] = set()
            blocks: List[List[int]] = []

            def dfs(node: int, order: List[int]) -> None:
                for p in sorted(pred_in_kernel.get(node, [])):
                    if p not in visited:
                        visited.add(p)
                        dfs(p, order)
                order.append(node)

            for sink in sinks:
                if sink in visited:
                    continue
                visited.add(sink)
                order: List[int] = []
                dfs(sink, order)
                if order:
                    blocks.append(order)

            remaining = sorted(node_set - set(sum(blocks, [])))
            if remaining:
                blocks.append(remaining)

            if sparsity_map:
                blocks = [
                    self._reorder_block_by_cc_sparsity(block, idx_to_ins, sparsity_map)
                    for block in blocks
                ]

            block_map[gid] = blocks
        return block_map

    def _reorder_block_by_cc_sparsity(
        self,
        block: List[int],
        idx_to_ins: Dict[int, Dict[str, Any]],
        sparsity_map: Dict[str, float],
    ) -> List[int]:
        adv_re = re.compile(r"pablo\.Advance\(\s*(CC__[^,\s\)]+)\s*,")

        def sort_key(idx: int) -> tuple:
            ins = idx_to_ins.get(idx, {})
            rhs = ins.get("rhs", "")
            m = adv_re.search(rhs or "")
            if m:
                cc = m.group(1)
                sparsity = sparsity_map.get(cc, float("inf"))
                return (0, sparsity, idx)
            return (1, float("inf"), idx)

        return sorted(block, key=sort_key)

    def _load_cc_sparsity(self, path: Path | None) -> Dict[str, float]:
        if not path or not path.exists():
            return {}
        data: Dict[str, float] = {}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            name, val = parts[0], parts[1]
            if name.endswith("_buf"):
                name = name[: -len("_buf")]
            try:
                data[name] = float(val)
            except ValueError:
                continue
        return data
        # persist to file for offline inspection
        try:
            log_path = Path("logs/sync_partition_assignments.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass

    def _log_solution_space(
        self,
        earliest: Dict[int, int],
        latest: Dict[int, int],
        instr_list: List[Dict[str, Any]],
    ) -> None:
        if not earliest or not latest:
            return
        # Count slack and provide an upper bound on the number of optimal solutions.
        slack_nodes = []
        choices = []
        for idx, e in earliest.items():
            l = latest.get(idx, e)
            if l > e:
                slack_nodes.append(idx)
                choices.append(l - e + 1)
        # Upper bound = product of choices; report log10 to avoid huge numbers.
        import math

        log10_upper = 0.0
        for c in choices:
            log10_upper += math.log10(c)

        lines: List[str] = []
        lines.append("[SyncPartition][OptSpace] Fixed minimum kernel count (K_min) achieved.")
        lines.append(
            f"[SyncPartition][OptSpace] Slack nodes: {len(slack_nodes)} / {len(earliest)} "
            f"(nodes with earliest < latest)."
        )
        if choices:
            lines.append(
                f"[SyncPartition][OptSpace] Upper bound on #optimal layerings: ~10^{log10_upper:.2f}"
            )
        else:
            lines.append("[SyncPartition][OptSpace] Unique layering (no slack).")

        # Dump a compact per-node range for debugging.
        idx_to_ins = {ins.get("idx"): ins for ins in instr_list}
        for idx in sorted(earliest.keys()):
            ins = idx_to_ins.get(idx, {})
            lhs = ins.get("lhs", "")
            rhs = ins.get("rhs", "")
            lines.append(
                f"[SyncPartition][OptSpace] [{idx:04d}] {lhs} = {rhs} "
                f"range=[{earliest[idx]},{latest.get(idx, earliest[idx])}]"
            )

        try:
            log_path = Path("logs/sync_partition_assignments.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    def _extract_vars(self, rhs: str) -> Set[str]:
        import re

        # simple tokenization: keep identifiers, filter out numbers and keywords
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rhs)
        skip = {"pablo", "Advance", "MatchStar", "True", "False"}
        return {t for t in tokens if t not in skip}

    def _log_rebalance_mapping(
        self,
        base_assign: Dict[int, int],
        new_assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        log_path: Optional[Path] = None,
    ) -> None:
        if not log_path:
            return
        # Ensure new kernel ids are compacted for logging clarity.
        remap: Dict[int, int] = {0: 0}
        next_id = 1
        for k in sorted(set(new_assign.values())):
            if k == 0:
                continue
            remap[k] = next_id
            next_id += 1
        # lines = ["[SyncPartition][opt3] kernel id remap (skip k0):"]
        for ins in instr_list:
            idx = ins.get("idx")
            if idx is None:
                continue
            old_k = base_assign.get(idx)
            new_k = new_assign.get(idx)
            if old_k is None or new_k is None:
                continue
            if old_k == 0:
                continue
            new_k = remap.get(new_k, new_k)
            lhs = ins.get("lhs", "")
            rhs = ins.get("rhs", "")
            # lines.append(f"  [{idx:04d}] {lhs} = {rhs} | {old_k} -> {new_k}")
        # Summarize kernel-level mapping by exact instruction sets.
        old_to_new: Dict[int, Set[int]] = defaultdict(set)
        old_kernels: Dict[int, Set[int]] = defaultdict(set)
        new_kernels: Dict[int, Set[int]] = defaultdict(set)
        for idx, old_k in base_assign.items():
            if old_k == 0:
                continue
            old_kernels[old_k].add(idx)
            new_k = new_assign.get(idx)
            if new_k is None:
                continue
            new_k = remap.get(new_k, new_k)
            new_kernels[new_k].add(idx)
            old_to_new[old_k].add(new_k)
        unchanged: Dict[int, int] = {}
        changed: Dict[int, Set[int]] = {}
        for old_k, new_set in old_to_new.items():
            if len(new_set) == 1:
                new_k = next(iter(new_set))
                if old_kernels.get(old_k) == new_kernels.get(new_k):
                    unchanged[old_k] = new_k
                else:
                    changed[old_k] = new_set
            else:
                changed[old_k] = new_set
        # lines.append("[SyncPartition][opt3] kernel map (old -> new):")
        # for old_k in sorted(unchanged.keys()):
        #     lines.append(f"  k{old_k} -> k{unchanged[old_k]} (unchanged)")
        # for old_k in sorted(changed.keys()):
        #     lines.append(f"  k{old_k} -> {sorted(changed[old_k])} (split/changed)")
        # try:
        #     with log_path.open("a", encoding="utf-8") as handle:
        #         handle.write("\n".join(lines) + "\n")
        # except Exception as exc:
        #     self.logger.warn(f"[SyncPartition][opt3] failed to write remap: {exc}")

    def _rebalance_kernel_partition_opt3(
        self,
        base_assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        topo_order: List[int],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        edge_weights: Dict[Tuple[int, int], int],
        max_globals_per_kernel: int,
        split_only: bool = False,
        log_path: Optional[Path] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[int, int]:
        from .rebalance_opt3 import rebalance_opt3

        return rebalance_opt3(
            base_assign=base_assign,
            instr_list=instr_list,
            topo_order=topo_order,
            preds=preds,
            succs=succs,
            edge_weights=edge_weights,
            max_globals_per_kernel=max_globals_per_kernel,
            split_only=split_only,
            log_path=log_path,
            context=context,
            extract_vars=self._extract_vars,
            peak_kernel_globals_rhs_count=self._peak_kernel_globals_rhs_count,
            peak_kernel_globals=self._peak_kernel_globals,
            logger=self.logger,
        )

    def _build_def_use_from_rhs(
        self, instrs: List[object]
    ) -> Tuple[Dict[str, int], Dict[int, List[str]], Dict[str, List[int]]]:
        def_map: Dict[str, int] = {}
        uses_by_idx: Dict[int, List[str]] = {}
        uses_by_var: Dict[str, List[int]] = {}
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            lhs = getattr(ins, "lhs", None)
            if lhs:
                def_map[lhs] = idx
            rhs = getattr(ins, "rhs", "") or ""
            uses = sorted(self._extract_vars(rhs))
            uses_by_idx[idx] = uses
            for var in uses:
                uses_by_var.setdefault(var, []).append(idx)
        return def_map, uses_by_idx, uses_by_var

    def _verify_external_assignment(
        self,
        csv_path: Path,
        edge_weights: Dict[Tuple[int, int], int],
    ) -> None:
        if not csv_path.exists():
            return
        assignment = self._parse_kernel_assignment(csv_path)
        if not assignment:
            self.logger.warn(f"[SyncPartition][Verify] empty assignment from {csv_path}")
            return
        issues = []
        for (u, v), w in edge_weights.items():
            if u in assignment and v in assignment:
                if assignment[v] < assignment[u] + w:
                    issues.append((u, v, w, assignment[u], assignment[v]))
                    if len(issues) >= 20:
                        break
        if issues:
            self.logger.warn(
                f"[SyncPartition][Verify] assignment violates {len(issues)} edges (showing up to 20)"
            )
            for u, v, w, gu, gv in issues:
                self.logger.warn(
                    f"[SyncPartition][Verify] edge {u}->{v} (w={w}) violates g[v]={gv} < g[u]+w={gu+w}"
                )
        else:
            self.logger.info(
                f"[SyncPartition][Verify] assignment from {csv_path} satisfies all edge constraints"
            )
        kernel_count = len(set(assignment.values()))
        # add coloring info to log
        self.logger.info(
            f"[SyncPartition][Verify] assignment kernel_count={kernel_count}"
        )

    def _parse_kernel_assignment(self, csv_path: Path) -> Dict[int, int]:
        assignment: Dict[int, int] = {}
        current_gid: Optional[int] = None
        try:
            for line in csv_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("-- Kernel #"):
                    try:
                        part = line.split("#", 1)[1]
                        gid_str = part.split("--", 1)[0].strip()
                        current_gid = int(gid_str)
                    except Exception:
                        current_gid = None
                    continue
                if current_gid is None or not line.startswith("["):
                    continue
                try:
                    idx_str = line.split("]", 1)[0].lstrip("[")
                    idx = int(idx_str)
                    assignment[idx] = current_gid
                except Exception:
                    continue
        except Exception:
            return {}
        return assignment

    def _dump_pdg_topo(
        self,
        topo_order: List[int],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        instr_list: List[Dict[str, Any]],
    ) -> None:
        idx_to_ins = {ins.get("idx"): ins for ins in instr_list}
        lines: List[str] = []
        lines.append(f"[SyncPartition][PDG] total nodes={len(topo_order)} (topo order)")
        for idx in topo_order:
            ins = idx_to_ins.get(idx, {})
            lhs = ins.get("lhs", "")
            rhs = ins.get("rhs", "")
            op = ins.get("op", "")
            if rhs:
                lines.append(f"{idx}({lhs},{op}) = {rhs}")
            else:
                lines.append(f"{idx}({lhs},{op})")
            pred_items = []
            for p in sorted(preds.get(idx, [])):
                pin = idx_to_ins.get(p, {})
                plhs = pin.get("lhs", "")
                pop = pin.get("op", "")
                prhs = pin.get("rhs", "")
                if prhs:
                    pred_items.append(f"{p}({plhs},{pop}) = {prhs}")
                else:
                    pred_items.append(f"{p}({plhs},{pop})")
            succ_items = []
            for s in sorted(succs.get(idx, [])):
                sin = idx_to_ins.get(s, {})
                slhs = sin.get("lhs", "")
                sop = sin.get("op", "")
                srhs = sin.get("rhs", "")
                if srhs:
                    succ_items.append(f"{s}({slhs},{sop}) = {srhs}")
                else:
                    succ_items.append(f"{s}({slhs},{sop})")
            lines.append("  preds : " + ", ".join(pred_items))
            lines.append("  succs : " + ", ".join(succ_items))

        try:
            log_path = Path("logs/sync_partition_assignments.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass

    def _global_vars_for_assignment(
        self, assign: Dict[int, int], instr_list: List[Dict[str, Any]]
    ) -> List[str]:
        def_map: Dict[str, int] = {}
        order: List[str] = []
        seen: Set[str] = set()
        for ins in instr_list:
            lhs = ins.get("lhs") or ""
            if lhs:
                def_map[lhs] = ins.get("idx")
                if lhs not in seen:
                    seen.add(lhs)
                    order.append(lhs)

        global_vars: Set[str] = set()
        for ins in instr_list:
            idx = ins.get("idx")
            rhs = ins.get("rhs") or ""
            if idx is None or not rhs:
                continue
            for var in self._extract_vars(rhs):
                src = def_map.get(var)
                if src is None:
                    continue
                if src in assign and idx in assign and assign[src] != assign[idx]:
                    global_vars.add(var)

        return [v for v in order if v in global_vars]


class SyncMinSpillPass(SyncPartitionPass):
    """
    Minimize spill/global variables under weighted sync-edge constraints.

    This pass builds a sync-edge PDG and chooses a kernel assignment that
    minimizes cross-kernel def-use crossings, subject to the weighted
    precedence constraints g(v) >= g(u) + w(u,v). We keep the kernel count
    fixed to the minimum feasible layers K_min implied by the weighted DP,
    then greedily pick layers within [earliest, latest] to reduce spill.
    """

    def __init__(self, logger=None) -> None:
        super().__init__(logger=logger)
        self.name = "sync-min-spill"

    def apply(self, instrs: List[object], context: Dict) -> Dict:
        from analysis.program_dependent_graph_with_sync import SyncEdgePDGBuilder

        builder = SyncEdgePDGBuilder(logger=self.logger)
        succs, preds, _def_map, _uses_by_idx, _uses_by_var, topo_order, _csr = builder.build(
            instrs
        )
        edge_weights = getattr(builder, "edge_weights", {})
        instr_source = getattr(builder, "last_instrs", instrs)

        instr_list = [
            {
                "idx": getattr(ins, "idx", None),
                "lhs": getattr(ins, "lhs", ""),
                "rhs": getattr(ins, "rhs", ""),
                "op": getattr(ins, "op_detail", "") or str(getattr(ins, "op_type", "")),
            }
            for ins in instr_source
            if getattr(ins, "idx", None) is not None
        ]
        valid_nodes = {entry["idx"] for entry in instr_list if entry.get("idx") is not None}
        topo_order = [v for v in topo_order if v in valid_nodes]
        if not topo_order:
            topo_order = self._topo_sort(succs, preds)

        # Compute minimum feasible layers (weighted longest-path DP).
        lp_assign = self._longest_path_layering(topo_order, preds, edge_weights)

        try:
            minspill_assign, earliest, latest = self._min_spill_with_fixed_layers(
                instr_list=instr_list,
                topo_order=topo_order,
                succs=succs,
                preds=preds,
                edge_weights=edge_weights,
                base_assign=lp_assign,
            )
        except Exception as exc:
            self.logger.warn(f"SyncMinSpillPass: min-spill failed: {exc}")
            minspill_assign = {}
            earliest = {}
            latest = {}

        context = context or {}
        context["sync_min_spill_assignment"] = minspill_assign
        context["sync_min_spill_earliest"] = earliest
        context["sync_min_spill_latest"] = latest

        # Log to a dedicated file to avoid clobbering SyncPartitionPass output.
        self._log_assignment_to(
            minspill_assign,
            instr_list,
            prefix="[SyncMinSpill]",
            log_path=Path("logs/sync_min_spill_assignments.log"),
        )
        return context

    def _log_assignment_to(
        self,
        assign: Dict[int, int],
        instr_list: List[Dict[str, Any]],
        prefix: str,
        log_path: Path,
    ) -> None:
        if not assign:
            return
        grouped: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in assign.items():
            grouped[gid].append(idx)
        idx_to_ins = {ins.get("idx"): ins for ins in instr_list}
        lines: List[str] = []
        kernel_count = len(grouped)
        global_vars = self._global_vars_for_assignment(assign, instr_list)
        lines.append(f"{prefix} kernel_count={kernel_count}")
        lines.append(f"{prefix} global_vars_count={len(global_vars)}")
        if global_vars:
            lines.append(f"{prefix} global_vars={global_vars}")
        for gid in sorted(grouped.keys()):
            ids = sorted(grouped[gid])
            lines.append(f"{prefix} -- Kernel #{gid} -- ({len(ids)} instructions)")
            for idx in ids:
                ins = idx_to_ins.get(idx, {})
                lines.append(
                    f"{prefix}   [{idx:04d}] {ins.get('lhs','')} = {ins.get('rhs','')}"
                )
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception:
            pass
