# passes/fusion_pass.py
import re
from pathlib import Path
from typing import List, Dict, Set, Tuple, Optional
from .base_pass import PassBase
from utils.logger import default_logger


MAX_EST_REGS_PER_THREAD = 64      # 保守估计寄存器预算（每线程）
EST_REG_PER_TEMP = 1              # 每个 live temporary 估算占 1 register（非常保守）
EST_REG_PER_INST = 0              # 除 temporaries 外，每条指令的固定额外寄存器（可保持 0 或小量）


class FusionPass(PassBase):
    """
    Conservative fusion pass:
      - Treat 'pablo.Advance' as a barrier: cannot fuse across advance.
      - Fuse contiguous instructions into a single group (kernel) as long as no Advance
        occurs inside the fused group.
      - uses PDG (succs/preds) and Liveness (live_in/live_out)
      - only fuses when provably safe (no cross-kernel RAW, no anti-dependence/WAW,
        no barrier ops like Advance/MatchStar, and not extending live ranges).
        
    Compatibility:
      - provide apply(instrs, context) for older callers
      - provide run(instrs, context) for PassManager (calls apply)
    This is intentionally conservative and safe: it preserves original data dependencies
    (we only group consecutive instructions while keeping order).
    The output is a list of IRInstructions unchanged (we don't merge node objects here),
    but we attach a 'kernel_group' attribute to each instruction indicating group id.
    Later schedulers can use this to create kernels.
    """
    def __init__(self, logger=None, strategy: str = "base"):
        super().__init__("FusionPass", logger=logger)
        self.logger = logger or default_logger
        self.strategy = strategy

    @staticmethod
    def _is_advance(ins) -> bool:
        return isinstance(ins.rhs, str) and ins.rhs.strip().startswith("pablo.Advance")
    
    @staticmethod
    def _is_advance_or_match(ins) -> bool:
        rhs = getattr(ins, 'rhs', '')
        return isinstance(rhs, str) and (rhs.strip().startswith("pablo.Advance") or rhs.strip().startswith("pablo.MatchStar"))

    # newly added, for opt2
    @staticmethod
    def _is_matchstar(ins) -> bool:
        rhs = getattr(ins, 'rhs', '')
        return isinstance(rhs, str) and rhs.strip().startswith("pablo.MatchStar")

    # compatibility: some callers expect apply()
    def apply(self, instrs: List[object], context: Dict) -> List[object]:
        instrs, context = self.run(instrs, context)
        return instrs

    def run(self, instrs: List[object], context: Dict):
        """
        context expected keys (if available):
          - 'pdg' = (succs, preds, def_map, uses_by_idx, uses_by_var)
          - 'liveness' = dict with 'live_in', 'live_out', 'def_set', 'use_set', 'live_ranges', ...
          - 'fusion_strategy' selects which fusion policy is executed
        """

        pdg = context.get('pdg', None)
        liveness = context.get('liveness', {}) or {}
        strategy = context.get('fusion_strategy', self.strategy)
        ignore_reg_pressure = context.get("ignore_reg_pressure", False)

        for ins in instrs:
            if hasattr(ins, 'kernel_group'):
                try:
                    delattr(ins, 'kernel_group')
                except Exception:
                    pass

        if strategy == "opt1":
            # baseline 切分作为 opt1 的起点，这样结果与旧版保持一致
            self._apply_strategy_base(instrs, pdg, liveness, log_decisions=False,
                                      ignore_reg_pressure=ignore_reg_pressure)
            instrs = self._apply_strategy_opt1(instrs, pdg, ignore_reg_pressure=ignore_reg_pressure)
        elif strategy == "opt2":
            # opt2: opt1 + (Advance, MatchStar) adjacency keep-together rule
            self._apply_strategy_base(instrs, pdg, liveness, log_decisions=False,
                                      ignore_reg_pressure=ignore_reg_pressure)
            print(f"finished base fusion for opt2, now applying opt2...")
            instrs = self._apply_strategy_opt2(instrs, pdg, ignore_reg_pressure=ignore_reg_pressure)
        elif strategy == "fuse_all":
            # NEW: naive fuse everything into one kernel + optional intra-kernel reschedule
            # do_resched = context.get("fuse_all_reschedule", True)
            do_resched = context.get("reschedule", False)
            max_units_per_kernel = context.get("fuse_all_max_units", None)  # None/0/<=0 => unlimited
            self.logger.info(f"FusionPass applying 'fuse_all' strategy with reschedule={do_resched}")
            instrs = self._apply_strategy_fuse_all(instrs, pdg, do_resched, max_units_per_kernel)
        else:
            instrs = self._apply_strategy_base(instrs, pdg, liveness, log_decisions=True,
                                               ignore_reg_pressure=ignore_reg_pressure)

        self._compress_groups(instrs)
        self.logger.info(f"FusionPass finished compressing groups (strategy={strategy})")
        if context.get("reschedule", False):
            res = self.apply_reschedule(instrs, context)
            if isinstance(res, tuple) and len(res) == 3:
                instrs, context, _ = res
            else:
                instrs, context = res

        # self._annotate_kernel_io(instrs, pdg)
        # instrs = self._reorder_by_kernel_group(instrs)
        self.logger.info(f"FusionPass assigned final groups (strategy={strategy})")
        return instrs, context

    # -------------------------------------------------------------
    # Fusion strategies
    # -------------------------------------------------------------
    def _apply_strategy_base(
        self,
        instrs: List[object],
        pdg,
        liveness: Dict,
        log_decisions: bool = True,
        ignore_reg_pressure: bool = False,
    ) -> List[object]:
        """
        baseline 版本：沿用旧代码的 RAW/anti-dep/WAW/寄存器检查逻辑。
        """
        # ------------------------------------------------------------------
        # Simplified base fusion policy (requested):
        #   - fuse by IR order
        #   - split only at Advance / MatchStar barriers
        #   - no RAW/anti-dep/WAW/reg-pressure checks in base mode
        # ------------------------------------------------------------------
        current_group = 0
        for ins in instrs:
            if FusionPass._is_advance_or_match(ins):
                # Barrier forms its own kernel, and we cut before/after it.
                current_group += 1
                ins.kernel_group = current_group
                current_group += 1
                continue
            ins.kernel_group = current_group
        return instrs

        # ------------------------------------------------------------------
        # Legacy conservative implementation (kept for reference, disabled)
        # ------------------------------------------------------------------
        # if isinstance(pdg, tuple) and len(pdg) >= 4:
        #     succs, preds, def_map, uses_by_idx = pdg[0], pdg[1], pdg[2], pdg[3]
        # else:
        #     succs = preds = {}
        #     def_map = {}
        #     uses_by_idx = {}
        #
        # live_in = liveness.get('live_in', {})
        # live_out = liveness.get('live_out', {})
        #
        # idx_to_instr = {getattr(ins, 'idx', i): ins for i, ins in enumerate(instrs)}
        #
        # current_group = 0
        # current_kernel_indices: Set[int] = set()
        #
        # for ins in instrs:
        #     idx = getattr(ins, 'idx', None)
        #     if idx is None:
        #         if log_decisions:
        #             pass
        #         ins.kernel_group = current_group
        #         current_group += 1
        #         current_kernel_indices = set()
        #         continue
        #
        #     can_fuse = True
        #     reason = None
        #
        #     if FusionPass._is_advance_or_match(ins):
        #         can_fuse = False
        #         reason = "barrier-op"
        #         if log_decisions:
        #             pass
        #
        #     if can_fuse:
        #         for u in getattr(ins, 'uses', []) or uses_by_idx.get(idx, []):
        #             if u in def_map:
        #                 d_idx = def_map[u]
        #                 if d_idx is not None and d_idx not in current_kernel_indices:
        #                     can_fuse = False
        #                     reason = f"RAW on {u} (def at {d_idx})"
        #                     break
        #
        #     if can_fuse:
        #         lhs = getattr(ins, 'lhs', None)
        #         if lhs:
        #             for kidx in list(current_kernel_indices):
        #                 uses_k = uses_by_idx.get(kidx, set())
        #                 if lhs in uses_k:
        #                     can_fuse = False
        #                     reason = f"anti-dep: lhs {lhs} used in idx {kidx}"
        #                     break
        #                 inst_k = idx_to_instr.get(kidx)
        #                 if inst_k is not None and getattr(inst_k, 'lhs', None) == lhs:
        #                     can_fuse = False
        #                     reason = f"WAW on {lhs} with idx {kidx}"
        #                     break
        #
        #     if can_fuse and live_out and not ignore_reg_pressure:
        #         est_live_set = set()
        #         for kidx in current_kernel_indices:
        #             est_live_set |= set(live_out.get(kidx, set()))
        #         est_live_set |= set(live_out.get(idx, set()))
        #         est_live_set |= set(live_in.get(idx, set()))
        #         est_regs = len(est_live_set) * EST_REG_PER_TEMP + (len(current_kernel_indices) + 1) * EST_REG_PER_INST
        #         if est_regs > MAX_EST_REGS_PER_THREAD:
        #             can_fuse = False
        #             reason = f"reg-pressure est_regs={est_regs} > {MAX_EST_REGS_PER_THREAD}"
        #
        #     if can_fuse:
        #         ins.kernel_group = current_group
        #         current_kernel_indices.add(idx)
        #     else:
        #         current_group += 1
        #         if log_decisions:
        #             pass
        #         ins.kernel_group = current_group
        #         current_kernel_indices = {idx}
        #
        # if log_decisions:
        #     total_groups = len({getattr(ins, 'kernel_group', -1) for ins in instrs})
        # return instrs


    def _apply_strategy_opt1(
            self, 
            instrs: List[object], 
            pdg,
            ignore_reg_pressure: bool = False,
        ) -> List[object]:
        """
        Naive opt1 (barrier-aware):
          - For each instruction, compute desired_gid = max(kernel_group of producer defs)
          - If desired_gid < current_gid => move instruction into desired_gid
          - Iterate until no changes (fixed point)

        Barrier-aware additions:
          (1) Advance/MatchStar cannot be merged into producer group
              => desired_gid >= max_prod_gid + 1
          (2) For barrier instr, try to merge into nearest earlier barrier
              that it does NOT depend on (scan forward by idx).
        """
        if not (isinstance(pdg, tuple) and len(pdg) >= 3):
            self.logger.debug("[opt1] no PDG available, skip opt1")
            return instrs

        succs, preds, def_map = pdg[0], pdg[1], pdg[2]
        uses_by_idx = pdg[3] if len(pdg) > 3 else {}

        # build index maps
        idx_to_instr = {
            getattr(ins, 'idx', i): ins
            for i, ins in enumerate(instrs)
            if getattr(ins, 'idx', None) is not None
        }

        # ensure every instr has kernel_group (baseline already did, but be safe)
        idx_to_kernel: Dict[int, int] = {}
        for idx, ins in idx_to_instr.items():
            idx_to_kernel[idx] = getattr(ins, 'kernel_group', 0)

        changed = True
        it = 0
        while changed:
            it += 1
            changed = False

            # iterate instrs in original program order (increasing idx)
            for ins in sorted(idx_to_instr.values(), key=lambda x: getattr(x, 'idx')):
                idx = getattr(ins, 'idx')
                cur_gid = idx_to_kernel.get(idx, getattr(ins, 'kernel_group', 0))

                # collect producers' current groups
                uses = getattr(ins, 'uses', None) or uses_by_idx.get(idx, [])
                if not uses:
                    continue

                producer_gids = []
                producer_idxs = []
                for var in uses:
                    d_idx = def_map.get(var)
                    if d_idx is None:
                        continue
                    # if producer not in idx_to_kernel (external or missing), treat as group 0
                    pg = idx_to_kernel.get(d_idx, getattr(idx_to_instr.get(d_idx, None), 'kernel_group', 0))
                    producer_gids.append(pg)
                    producer_idxs.append(d_idx)

                if not producer_gids:
                    continue

                desired_gid = max(producer_gids)

                # ---------------------------------------------------------
                # Barrier-aware adjustment (Advance / MatchStar)
                # ---------------------------------------------------------
                if FusionPass._is_advance_or_match(ins):
                    # (1) never move barrier into producer group
                    desired_gid = desired_gid + 1

                    # (2) nearest non-dependent barrier merge point
                    latest_prod_idx = max(producer_idxs) if producer_idxs else None
                    prod_gid = max(producer_gids) if producer_gids else None
                    if latest_prod_idx is not None:
                        merge_gid = self._nearest_barrier_merge_gid(
                            start_idx=latest_prod_idx,
                            target_idx=idx,
                            preds=preds,
                            idx_to_instr=idx_to_instr,
                            idx_to_kernel=idx_to_kernel,
                            min_gid=pre_gid,
                            producer_gid=prod_gid,
                        )
                        if merge_gid is not None:
                            desired_gid = merge_gid

                # if desired is earlier (smaller) than current, we try to move ins earlier
                if desired_gid < cur_gid:
                    # simple safety checks (minimal):
                    #  - do not create WAW inside desired group: ensure no existing member of desired group defines same lhs
                    lhs = getattr(ins, 'lhs', None)
                    conflict = False
                    if lhs is not None:
                        for other_idx, other_ins in idx_to_instr.items():
                            if idx_to_kernel.get(other_idx, 0) == desired_gid:
                                if getattr(other_ins, 'lhs', None) == lhs:
                                    conflict = True
                                    break
                    if conflict:
                        self.logger.debug(
                            f"[opt1] skip move idx={idx} -> group {desired_gid} due WAW conflict on {lhs}"
                        )
                        continue

                    # apply move
                    old_gid = idx_to_kernel.get(idx, cur_gid)
                    idx_to_kernel[idx] = desired_gid
                    ins.kernel_group = desired_gid
                    changed = True
                    # self.logger.debug(
                    #     f"[opt1] moved idx={idx} from group {old_gid} -> {desired_gid} (iter={it})"
                    # )

            # after full pass, propagate kernel ids to any instruction objects
            for idx, gid in idx_to_kernel.items():
                ins = idx_to_instr.get(idx)
                if ins is not None:
                    ins.kernel_group = gid

        self.logger.debug("[opt1] completed iterations")
        return instrs


    def _apply_strategy_opt2(
        self,
        instrs: List[object],
        pdg,
        ignore_reg_pressure: bool = False,
    ) -> List[object]:
        """
        opt2:
          - Advance 是 pre-barrier：Advance 必须在 producer_gid + 1
          - MatchStar 不是 pre-barrier：可与最新 producer 同组
          - MatchStar 是 post-barrier：
              任何“直接依赖 MatchStar 的指令”必须在 MatchStar_gid + 1
        """
        # debug_opt2 = context.get("debug_opt2", False)

        if not (isinstance(pdg, tuple) and len(pdg) >= 3):
            self.logger.debug("[opt2] no PDG available, skip opt2")
            return instrs

        succs, preds, def_map = pdg[0], pdg[1], pdg[2]
        uses_by_idx = pdg[3] if len(pdg) > 3 else {}

        idx_to_instr = {
            getattr(ins, 'idx', i): ins
            for i, ins in enumerate(instrs)
            if getattr(ins, 'idx', None) is not None
        }
        idx_to_kernel: Dict[int, int] = {
            idx: getattr(ins, 'kernel_group', 0) for idx, ins in idx_to_instr.items()
        }

        changed = True
        it = 0
        print("starting opt2 while loop...")
        while changed:
            it += 1
            changed = False

            for ins in sorted(idx_to_instr.values(), key=lambda x: getattr(x, 'idx')):
                idx = getattr(ins, 'idx')
                cur_gid = idx_to_kernel.get(idx, getattr(ins, 'kernel_group', 0))

                uses = getattr(ins, 'uses', None) or uses_by_idx.get(idx, [])
                producer_gids = []
                producer_idxs = []

                if uses:
                    for var in uses:
                        d_idx = def_map.get(var)
                        if d_idx is None:
                            continue
                        pg = idx_to_kernel.get(d_idx, getattr(idx_to_instr.get(d_idx, None), 'kernel_group', 0))
                        producer_gids.append(pg)
                        producer_idxs.append(d_idx)

                if producer_gids:
                    desired_gid = max(producer_gids)
                else:
                    desired_gid = cur_gid
                    # self.logger.debug(f"[opt2][it={it}] idx={idx:04d} uses empty -> base desired_gid=cur_gid={cur_gid}")

                bumped_by_ms = False
                for p in preds.get(idx, set()):
                    if p == -1:
                        continue
                    p_ins = idx_to_instr.get(p)
                    if p_ins is not None and FusionPass._is_matchstar(p_ins):
                        p_gid = idx_to_kernel.get(p, getattr(p_ins, "kernel_group", 0))
                        new_gid = p_gid + 1
                        if new_gid > desired_gid:
                            desired_gid = new_gid
                            bumped_by_ms = True
                        # self.logger.debug(
                        #     f"[opt2][it={it}] idx={idx:04d} depends on MatchStar pred={p} (gid={p_gid}) "
                        #     f"=> desired_gid>= {p_gid+1}"
                        # )

                if FusionPass._is_advance(ins) and producer_gids:
                    pre_gid = max(producer_gids) + 1
                    if pre_gid > desired_gid:
                        desired_gid = pre_gid
                    # self.logger.debug(
                    #     f"[opt2][it={it}] idx={idx:04d} is Advance => pre-barrier desired_gid>= {pre_gid}"
                    # )

                    latest_prod_idx = max(producer_idxs) if producer_idxs else None
                    if latest_prod_idx is not None:
                        merge_gid = self._nearest_barrier_merge_gid(
                            start_idx=latest_prod_idx,
                            target_idx=idx,
                            preds=preds,
                            idx_to_instr=idx_to_instr,
                            idx_to_kernel=idx_to_kernel,
                        )
                        # if idx == 1517:
                        #     self.logger.info(
                        #         "[opt2][debug] idx=%s lhs=%s uses=%s prod_idxs=%s prod_gids=%s pre_gid=%s merge_gid=%s cur_gid=%s desired_gid=%s"
                        #         % (
                        #             idx,
                        #             getattr(ins, "lhs", None),
                        #             uses,
                        #             producer_idxs,
                        #             producer_gids,
                        #             pre_gid,
                        #             merge_gid,
                        #             cur_gid,
                        #             desired_gid,
                        #         )
                        #     )
                        if merge_gid is not None:# and merge_gid >= pre_gid:
                            desired_gid = merge_gid
                            # self.logger.debug(
                            #     f"[opt2][it={it}] idx={idx:04d} Advance merged to nearest barrier gid={merge_gid}"
                            # )

                if desired_gid < cur_gid:
                    lhs = getattr(ins, 'lhs', None)
                    conflict = False
                    if lhs is not None:
                        for other_idx, other_ins in idx_to_instr.items():
                            if idx_to_kernel.get(other_idx, 0) == desired_gid:
                                if getattr(other_ins, 'lhs', None) == lhs:
                                    conflict = True
                                    break
                    if conflict:
                        continue

                    # self.logger.debug(f"[opt2][it={it}] idx={idx:04d} move earlier {cur_gid}->{desired_gid}")

                    idx_to_kernel[idx] = desired_gid
                    ins.kernel_group = desired_gid
                    changed = True

                elif desired_gid > cur_gid:
                    # self.logger.debug(
                    #     f"[opt2][it={it}] idx={idx:04d} move later {cur_gid}->{desired_gid} "
                    #     f"{'(post-barrier)' if bumped_by_ms else ''}"
                    # )
                    idx_to_kernel[idx] = desired_gid
                    ins.kernel_group = desired_gid
                    changed = True
                    
                # self.logger.debug(f"[opt2][it={it}] idx={idx:04d} final gid={idx_to_kernel[idx]}")

            for idx2, gid2 in idx_to_kernel.items():
                ins2 = idx_to_instr.get(idx2)
                if ins2 is not None:
                    ins2.kernel_group = gid2

        self.logger.debug("[opt2] completed iterations")
        return instrs
    
    
    def _apply_strategy_fuse_all(
        self,
        instrs: List[object],
        pdg,
        do_reschedule: bool = True,
        max_units_per_kernel: Optional[int] = None,
    ) -> List[object]:
        """
        fuse_all (budgeted):
        - ignore Advance/MatchStar barrier correctness
        - compute a global topo order by PDG deps (if do_reschedule)
        - pack instructions into kernels by unit budget:
                cost(MatchStar)=4, cost(other)=1
            when budget exceeded, start a new kernel.
        """

        # -------------------------
        # helpers
        # -------------------------
        def unit_cost(ins) -> int:
            rhs = getattr(ins, "rhs", "")
            if isinstance(rhs, str) and rhs.strip().startswith("pablo.MatchStar"):
                return 4
            return 1

        # treat None/<=0 as unlimited
        if max_units_per_kernel is None or max_units_per_kernel <= 0:
            max_units_per_kernel = 10**18  # effectively infinite

        # -------------------------
        # Step 1: decide execution order
        # -------------------------
        ordered_instrs = instrs

        if do_reschedule and isinstance(pdg, tuple) and len(pdg) >= 2:
            succs, preds = pdg[0], pdg[1]

            # build idx -> ins map and preserve original idx list
            idx_to_ins: Dict[int, object] = {}
            order_idxs: List[int] = []
            for i, ins in enumerate(instrs):
                idx = getattr(ins, "idx", i)
                idx_to_ins[idx] = ins
                order_idxs.append(idx)

            idx_set = set(order_idxs)

            from collections import defaultdict
            indeg: Dict[int, int] = {idx: 0 for idx in order_idxs}
            local_succs: Dict[int, Set[int]] = defaultdict(set)

            # use preds to build edges (ignore -1)
            for v in order_idxs:
                for p in preds.get(v, set()):
                    if p == -1:
                        continue
                    if p not in idx_set:
                        continue
                    local_succs[p].add(v)
                    indeg[v] += 1

            # Kahn topo with deterministic tie-breaker (smallest idx first)
            import heapq
            heap = [idx for idx in order_idxs if indeg[idx] == 0]
            heapq.heapify(heap)

            topo_order: List[int] = []
            while heap:
                u = heapq.heappop(heap)
                topo_order.append(u)
                for w in local_succs.get(u, set()):
                    indeg[w] -= 1
                    if indeg[w] == 0:
                        heapq.heappush(heap, w)

            if len(topo_order) == len(order_idxs):
                ordered_instrs = [idx_to_ins[idx] for idx in topo_order]
            else:
                self.logger.debug("[fuse_all] topo sort incomplete (cycle?), fallback to IR order")
                ordered_instrs = instrs

        # -------------------------
        # Step 2: pack into kernels by unit budget
        # -------------------------
        cur_gid = 0
        cur_units = 0
        for ins in ordered_instrs:
            cost = unit_cost(ins)
            # if single ins itself > budget, still force new kernel for it
            if cur_units > 0 and (cur_units + cost) > max_units_per_kernel:
                cur_gid += 1
                cur_units = 0

            ins.kernel_group = cur_gid
            cur_units += cost

        return ordered_instrs
    

    def _compress_groups(self, instrs: List[object]) -> Dict[int, int]:
        """Compress group ids to contiguous 0..N-1 and write back to instrs."""
        mapping: Dict[int, int] = {}
        next_id = 0
        for ins in instrs:
            gid = getattr(ins, 'kernel_group', None)
            # print(f"{ins}: gid={gid}")
            if gid is None:
                gid = next_id
            if gid not in mapping:
                mapping[gid] = next_id
                next_id += 1
            ins.kernel_group = mapping[gid]
        return mapping

    # -------------------------
    # New: try to reschedule (move earlier) a single instruction idx -> target_group
    # -------------------------
    def _can_move_to_group(
        self,
        ins,
        tgt_gid: int,
        group_to_indices: Dict[int, List[int]],
        idx_to_instr: Dict[int, object],
        succs: Dict[int, Set[int]],
        preds: Dict[int, Set[int]],
        def_map: Dict[str, int],
        uses_by_idx: Dict[int, List[str]],
        uses_by_var: Dict[str, List[int]],
        live_in: Dict[int, Set[str]],
        live_out: Dict[int, Set[str]],
        allow_cross_barrier: bool = False
    ) -> Tuple[bool, str]:
        idx = getattr(ins, 'idx', None)
        if idx is None:
            return False, "no-idx"

        # 1) uses must be defined in groups <= tgt_gid
        for var in getattr(ins, 'uses', []) or uses_by_idx.get(idx, []):
            if var in def_map:
                def_idx = def_map[var]
                def_group = None
                for g, lst in group_to_indices.items():
                    if def_idx in lst:
                        def_group = g
                        break
                if def_group is None:
                    continue
                if def_group > tgt_gid:
                    return False, f"use-{var}-defined-in-group-{def_group}->tgt-{tgt_gid}"

        # 2) consumers must not be earlier than tgt_gid
        for succ in succs.get(idx, set()):
            if succ == -1:
                continue
            succ_group = None
            for g, lst in group_to_indices.items():
                if succ in lst:
                    succ_group = g
                    break
            if succ_group is None:
                continue
            if succ_group < tgt_gid:
                return False, f"consumer-{succ}-in-earlier-group-{succ_group}"

        # 3) barrier crossing (Advance pre-barrier / MatchStar post-barrier)
        stack = [idx]
        visited = set()
        dependent_barriers = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            cur_instr = idx_to_instr.get(cur)
            if cur_instr is not None and self._is_advance_or_match(cur_instr):
                dependent_barriers.add(cur)
            for p in preds.get(cur, set()):
                if p == -1:
                    continue
                if p not in visited:
                    stack.append(p)
                    
                    
        for b_idx in dependent_barriers:
            b_group = None
            for g, lst in group_to_indices.items():
                if b_idx in lst:
                    b_group = g
                    break
            if b_group is None:
                continue

            b_ins = idx_to_instr.get(b_idx)
            if b_ins is not None and FusionPass._is_matchstar(b_ins):
                # post-barrier: consumer 不能回到 MatchStar 同组或更早组
                if b_group >= tgt_gid and not allow_cross_barrier:
                    return False, f"depends-on-matchstar-{b_idx}-in-group-{b_group}"
            else:
                # pre-barrier (Advance): consumer 不能跨过 Advance 到更早组
                if b_group > tgt_gid and not allow_cross_barrier:
                    return False, f"depends-on-advance-{b_idx}-in-group-{b_group}"

        # 4) WAW / anti-dep with existing members of tgt_gid
        lhs = getattr(ins, 'lhs', None)
        if lhs:
            for existing_idx in group_to_indices.get(tgt_gid, []):
                existing_ins = idx_to_instr.get(existing_idx)
                if existing_ins is not None and getattr(existing_ins, 'lhs', None) == lhs:
                    return False, f"WAW-with-{existing_idx}"
            for existing_idx in group_to_indices.get(tgt_gid, []):
                uses_ex = uses_by_idx.get(existing_idx, set())
                if lhs in uses_ex:
                    return False, f"anti-dep-with-{existing_idx}"

        # 5) reg-pressure check (如果 ignore_reg_pressure=true 可在外层关掉)
        try:
            est_live_set = set()
            for existing_idx in group_to_indices.get(tgt_gid, []):
                est_live_set |= set(live_out.get(existing_idx, set()))
            est_live_set |= set(live_out.get(idx, set()))
            est_live_set |= set(live_in.get(idx, set()))
            est_regs = len(est_live_set) * EST_REG_PER_TEMP + (len(group_to_indices.get(tgt_gid, [])) + 1) * EST_REG_PER_INST
            if est_regs > MAX_EST_REGS_PER_THREAD:
                return False, f"reg-pressure({est_regs})"
        except Exception:
            pass

        return True, "ok"

    # -------------------------------------------------------
    # apply_reschedule: try to move instructions earlier into existing groups
    # returns (instrs, context, moved_flag)
    # -------------------------------------------------------
    def apply_reschedule(self, instrs: List[object], context: Dict) -> Tuple[List[object], Dict, bool]:
        pdg = context.get("pdg", None)
        if not (isinstance(pdg, tuple) and len(pdg) >= 3):
            if isinstance(pdg, tuple) and len(pdg) >= 3:
                succs, preds, def_map = pdg[0], pdg[1], pdg[2]
                uses_by_idx = pdg[3] if len(pdg) > 3 else {}
                uses_by_var = pdg[4] if len(pdg) > 4 else {}
            else:
                succs = preds = {}
                def_map = {}
                uses_by_idx = {}
                uses_by_var = {}
        else:
            succs, preds, def_map, uses_by_idx, uses_by_var = pdg[0], pdg[1], pdg[2], pdg[3] if len(pdg) > 3 else {}, pdg[4] if len(pdg) > 4 else {}

        liveness = context.get("liveness", {}) or {}
        live_in = liveness.get("live_in", {})
        live_out = liveness.get("live_out", {})

        idx_to_instr = {getattr(ins, "idx", i): ins for i, ins in enumerate(instrs)}
        for i, ins in enumerate(instrs):
            if not hasattr(ins, "kernel_group") or getattr(ins, "kernel_group") is None:
                ins.kernel_group = i

        group_to_indices: Dict[int, List[int]] = {}
        for ins in instrs:
            gid = getattr(ins, "kernel_group", 0)
            group_to_indices.setdefault(gid, []).append(getattr(ins, "idx"))
        for gid in list(group_to_indices.keys()):
            group_to_indices[gid] = sorted(group_to_indices[gid])

        allow_cross_barrier = context.get("allow_cross_barrier", False)

        moved_any = False

        # process instructions left-to-right (you can change to right-to-left if desired)
        for ins in sorted(instrs, key=lambda x: getattr(x, "idx")):
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue

            cur_gid = getattr(ins, "kernel_group", None)
            if cur_gid is None:
                continue

            ordered_gids = sorted(group_to_indices.keys())
            candidate_gids = [g for g in ordered_gids if g < cur_gid]
            # try moving into the latest earlier group first
            for tgt_gid in reversed(candidate_gids):
                ok, reason = self._can_move_to_group(
                    ins,
                    tgt_gid,
                    group_to_indices,
                    idx_to_instr,
                    succs, preds, def_map, uses_by_idx, uses_by_var,
                    live_in, live_out,
                    allow_cross_barrier=allow_cross_barrier
                )
                if ok:
                    # do move
                    if cur_gid in group_to_indices and idx in group_to_indices[cur_gid]:
                        group_to_indices[cur_gid].remove(idx)
                    group_to_indices.setdefault(tgt_gid, []).append(idx)
                    group_to_indices[tgt_gid] = sorted(group_to_indices[tgt_gid])
                    ins.kernel_group = tgt_gid
                    moved_any = True
                    # self.logger.debug(f"FusionPass.reschedule: moved idx={idx} from group {cur_gid} -> {tgt_gid} reason={reason}")
                    break
                else:
                    # debug: attempted but rejected
                    # self.logger.debug(f"FusionPass.reschedule: cannot move idx={idx} -> group {tgt_gid}: {reason}")
                    pass

        # compress and return moved flag
        self._compress_groups(instrs)
        return instrs, context, moved_any


    def _depends_on(self, u: int, v: int, preds: Dict[int, Set[int]]) -> bool:
        """
        Return True if instruction u depends on v (i.e., v is reachable when
        traversing preds backward from u).

        Small BFS over preds generated by PDGBuilder.
        """
        from collections import deque
        q = deque([u])
        visited = {u}
        while q:
            x = q.popleft()
            for p in preds.get(x, []):
                if p == -1:
                    continue
                if p == v:
                    return True
                if p not in visited:
                    visited.add(p)
                    q.append(p)
        return False

    def _nearest_barrier_merge_gid(
        self,
        start_idx: int,
        target_idx: int,
        preds: Dict[int, Set[int]],
        idx_to_instr: Dict[int, object],
        idx_to_kernel: Dict[int, int],
    ) -> Optional[int]:
        """
        Scan forward in idx order from start_idx to target_idx.
        Find nearest Advance/MatchStar instruction A such that:
          - A is a barrier, and
          - target_idx does NOT depend on A.
        Return A's gid if found, else None.
        """
        all_idxs = sorted(idx_to_instr.keys())
        for cand in all_idxs:
            if cand <= start_idx:
                continue
            if cand >= target_idx:
                break
            ins_c = idx_to_instr.get(cand)
            if ins_c is None:
                continue
            if FusionPass._is_advance_or_match(ins_c):
                if not self._depends_on(target_idx, cand, preds):
                    return idx_to_kernel.get(cand, getattr(ins_c, "kernel_group", 0))
        return None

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


    def _annotate_kernel_io(self, instrs: List[object], pdg) -> None:
        """
        Attach per-instruction kernel IO metadata indicating whether each input/output
        value stays in registers (same kernel) or must spill to global memory.
        """
        if not (isinstance(pdg, tuple) and len(pdg) >= 3):
            return

        def_map = pdg[2]
        uses_by_idx = pdg[3] if len(pdg) > 3 else {}
        uses_by_var = dict(pdg[4]) if len(pdg) > 4 and pdg[4] else {}
        if not uses_by_var:
            # derive fallback map
            for idx, vars_used in uses_by_idx.items():
                for var in vars_used:
                    uses_by_var.setdefault(var, []).append(idx)

        idx_to_instr = {getattr(ins, "idx", i): ins for i, ins in enumerate(instrs)}
        idx_to_kernel = {
            getattr(ins, "idx", i): getattr(ins, "kernel_group", None)
            for i, ins in enumerate(instrs)
            if getattr(ins, "idx", None) is not None
        }
        dep_memo: Dict[int, List[Dict[str, object]]] = {}
        cc_dependents_by_idx: Dict[int, Set[str]] = {}

        matchstar_meta: Dict[int, Dict[str, object]] = {}
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            if self._is_matchstar(ins):
                args = self._extract_matchstar_operands(getattr(ins, "rhs", ""))
                match_inputs = list(
                    getattr(ins, "uses", None) or uses_by_idx.get(idx, [])
                )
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

        for ins in instrs:
            idx = getattr(ins, "idx", None)
            gid = getattr(ins, "kernel_group", None)
            if idx is None:
                continue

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
            #             "[fusion_pass._annotate_kernel_io][before]",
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
            for var in uses:
                def_idx = def_map.get(var)
                if def_idx is None:
                    input_map[var] = "global"
                    continue
                prod_group = idx_to_kernel.get(def_idx)
                if prod_group is None or gid is None:
                    storage = "global"
                elif prod_group == gid:
                    storage = "register"
                else:
                    storage = "global"
                input_map[var] = storage

                prod_ins = idx_to_instr.get(def_idx)
                if (
                    storage == "global"
                    and prod_ins is not None
                    and self._is_matchstar(prod_ins)
                    and prod_group is not None
                    and gid is not None
                    and prod_group != gid
                ):
                    meta = matchstar_meta.get(def_idx, {}).copy()
                    if meta:
                        dep_entry = {
                            "var": var,
                            "producer_idx": def_idx,
                            "producer_kernel": prod_group,
                            "output": meta.get("output"),
                            "args": list(meta.get("args", [])),
                            "inputs": list(meta.get("inputs", [])),
                        }
                        matchstar_deps.append(dep_entry)
            io_info["inputs"] = input_map
            if matchstar_deps:
                io_info["matchstar_deps"] = matchstar_deps

            lhs = getattr(ins, "lhs", None)
            output_storage = "register"
            if lhs:
                consumers = uses_by_var.get(lhs, [])
                need_global = False
                for u_idx in consumers:
                    if u_idx == -1:
                        need_global = True
                        break
                    consumer_group = idx_to_kernel.get(u_idx)
                    if consumer_group is None:
                        need_global = True
                        break
                    if consumer_group != gid:
                        need_global = True
                        break
                if need_global:
                    output_storage = "global"
            io_info["output"] = output_storage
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
            #             "[fusion_pass._annotate_kernel_io][after]",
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
                if lhs and isinstance(lhs, str) and lhs.startswith("CC__"):
                    for node in dep_chain:
                        dep_idx = node.get("idx")
                        if dep_idx is None:
                            continue
                        cc_dependents_by_idx.setdefault(dep_idx, set()).add(lhs)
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
    
    def _build_dependency_map(
        self,
        idx_to_instr: Dict[int, object],
        def_map: Dict[str, int],
        uses_by_idx: Dict[int, List[str]],
    ) -> Dict[int, List[int]]:
        deps_by_idx: Dict[int, List[int]] = {}
        for idx, ins in idx_to_instr.items():
            uses = getattr(ins, 'uses', None)
            if uses is None or len(uses) == 0:
                uses = uses_by_idx.get(idx, [])
            dep_list: List[int] = []
            for var in uses or []:
                d_idx = def_map.get(var)
                if d_idx is not None:
                    dep_list.append(d_idx)
            deps_by_idx[idx] = dep_list
        return deps_by_idx

    def _propagate_to_latest_producer(
        self,
        instrs: List[object],
        idx_to_kernel: Dict[int, int],
        deps_by_idx: Dict[int, List[int]],
    ) -> None:
        changed = True
        while changed:
            changed = False
            for ins in instrs:
                idx = getattr(ins, 'idx', None)
                if idx is None:
                    continue
                deps = deps_by_idx.get(idx)
                if not deps:
                    continue
                ready_gid = max(idx_to_kernel.get(dep, 0) for dep in deps)
                cur_gid = getattr(ins, 'kernel_group', 0)
                if ready_gid < cur_gid:
                    ins.kernel_group = ready_gid
                    idx_to_kernel[idx] = ready_gid
                    changed = True

    def _earliest_ready_group(
        self,
        idx: int,
        idx_to_kernel: Dict[int, int],
        deps_by_idx: Dict[int, List[int]],
    ) -> int:
        deps = deps_by_idx.get(idx, [])
        if not deps:
            return idx_to_kernel.get(idx, 0)
        return max(idx_to_kernel.get(dep, 0) for dep in deps)

    def _has_dependency_between(
        self,
        start_idx: int,
        target_idx: int,
        succs: Dict[int, Set[int]],
        cache: Dict[Tuple[int, int], bool],
    ) -> bool:
        if start_idx is None or target_idx is None:
            return False
        key = (start_idx, target_idx)
        if key in cache:
            return cache[key]
        reachable = self._reachable(start_idx, target_idx, succs)
        cache[key] = reachable
        return reachable

    def _reachable(self, start_idx: int, target_idx: int, succs: Dict[int, Set[int]]) -> bool:
        if start_idx == target_idx or start_idx is None or target_idx is None:
            return False
        stack = [start_idx]
        visited: Set[int] = set()
        while stack:
            cur = stack.pop()
            for nxt in succs.get(cur, set()):
                if nxt == -1 or nxt in visited:
                    continue
                if nxt == target_idx:
                    return True
                visited.add(nxt)
                stack.append(nxt)
        return False
