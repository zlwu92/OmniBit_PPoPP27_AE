from __future__ import annotations

from collections import defaultdict
import heapq
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from common.opt3_params import (
    OPT3_CHAIN_ETA_DEFAULT,
    OPT3_ENABLE_STAGE2_DEFAULT,
    OPT3_NON_CHAIN_MULTI_SPLIT_DEFAULT,
    resolve_opt3_chain_eta,
)


def rebalance_opt3(
    *,
    base_assign: Dict[int, int],
    instr_list: List[Dict[str, Any]],
    topo_order: List[int],
    preds: Dict[int, List[int]] | Dict[int, Set[int]],
    succs: Dict[int, List[int]] | Dict[int, Set[int]],
    edge_weights: Dict[Tuple[int, int], int],
    max_globals_per_kernel: int,
    split_only: bool,
    log_path: Optional[Path],
    context: Optional[Dict[str, Any]],
    extract_vars: Callable[[str], List[str]],
    peak_kernel_globals_rhs_count: Callable[[Dict[int, int], List[Dict[str, Any]], bool], Tuple[int, Dict[int, int], Dict[int, List[str]]]],
    peak_kernel_globals: Callable[[Dict[int, int], List[Dict[str, Any]], bool], Tuple[int, Dict[int, int], Dict[int, List[str]]]],
    logger: Any,
) -> Dict[int, int]:
    """
    Opt3 adjustment (DP-based chain completion):
      - Start from DP assignment.
      - Scan kernels from back to front (exclude kernel0).
      - If a kernel contains any inst from a chain target, pull the rest of that chain
        from earlier kernels into this kernel (delay chain) when legal.

    Previous Scheme B (order grouping) is kept below but commented out.
    """
    t_total_start = perf_counter()
    t_phase1_start = perf_counter()
    # keep signature-compatible inputs, even if unused in this strategy
    idx_to_ins = {ins.get("idx"): ins for ins in instr_list if ins.get("idx") is not None}
    base_idx_set: Set[int] = set(base_assign.keys())

    # def/use maps for strict legality checks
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
        for var in extract_vars(rhs):
            uses_by_var[var].add(idx)

    chain_targets_set: Set[str] = set()
    if isinstance(context, dict):
        chain_info = context.get("interleaved_chain_info") or context.get("interleaved_chain_stats")
        if isinstance(chain_info, list):
            for info in chain_info:
                target = info.get("target") if isinstance(info, dict) else None
                if target:
                    chain_targets_set.add(target)
    length_map: Dict[str, int] = {}
    if chain_targets_set:
        for target in sorted(chain_targets_set):
            length = 0
            for ins in instr_list:
                lhs = ins.get("lhs") or ""
                if lhs == target or lhs.startswith(f"{target}_"):
                    length += 1
            length_map[target] = length

    def _can_move(idx: int, target_k: int, assign: Dict[int, int]) -> bool:
        req = 0
        for p in preds.get(idx, []):
            if p not in assign:
                continue
            w = edge_weights.get((p, idx), 0)
            req = max(req, assign[p] + w)
        if req > target_k:
            return False
        for s in succs.get(idx, []):
            if s not in assign:
                continue
            w = edge_weights.get((idx, s), 0)
            if w > 0:
                if assign[s] <= target_k:
                    return False
            elif assign[s] < target_k + w:
                return False
        ins = idx_to_ins.get(idx, {})
        rhs = ins.get("rhs") or ""
        for var in extract_vars(rhs):
            def_idx = def_map.get(var)
            if def_idx is None or def_idx not in assign:
                continue
            if assign[def_idx] > target_k:
                return False
        lhs = ins.get("lhs") or ""
        if lhs:
            for use_idx in uses_by_var.get(lhs, set()):
                if use_idx not in assign:
                    continue
                w = edge_weights.get((idx, use_idx), 0)
                if w > 0:
                    if assign[use_idx] <= target_k:
                        return False
                elif assign[use_idx] < target_k + w:
                    return False
        return True

    def _first_illegal_reason(idx: int, target_k: int, assign: Dict[int, int]) -> Tuple[Optional[str], Optional[int]]:
        req = 0
        worst_p: Optional[int] = None
        worst_w = 0
        for p in preds.get(idx, []):
            if p not in assign:
                continue
            w = edge_weights.get((p, idx), 0)
            if assign[p] + w >= req:
                req = assign[p] + w
                worst_p = p
                worst_w = w
        if req > target_k:
            gp = assign.get(worst_p, None)
            return f"pred_violation p={worst_p} g[p]={gp} w={worst_w} req={req} target={target_k}", worst_p
        for s in succs.get(idx, []):
            if s not in assign:
                continue
            w = edge_weights.get((idx, s), 0)
            if w > 0:
                if assign[s] <= target_k:
                    return f"succ_violation s={s} g[s]={assign[s]} target={target_k}", s
            elif assign[s] < target_k + w:
                return f"succ_violation s={s} g[s]={assign[s]} target+w={target_k + w}", s
        ins = idx_to_ins.get(idx, {})
        rhs = ins.get("rhs") or ""
        for var in extract_vars(rhs):
            def_idx = def_map.get(var)
            if def_idx is None or def_idx not in assign:
                continue
            if assign[def_idx] > target_k:
                return f"def_after_target var={var} def_idx={def_idx} g[def]={assign[def_idx]} target={target_k}", def_idx
        lhs = ins.get("lhs") or ""
        if lhs:
            for use_idx in uses_by_var.get(lhs, set()):
                if use_idx not in assign:
                    continue
                w = edge_weights.get((idx, use_idx), 0)
                if w > 0:
                    if assign[use_idx] <= target_k:
                        return f"use_before_target use_idx={use_idx} g[use]={assign[use_idx]} target={target_k}", use_idx
                elif assign[use_idx] < target_k + w:
                    return f"use_before_target use_idx={use_idx} g[use]={assign[use_idx]} target+w={target_k + w}", use_idx
        return None, None

    def _fmt_inst(idx: Optional[int]) -> str:
        if idx is None:
            return "None"
        ins = idx_to_ins.get(idx, {})
        lhs = ins.get("lhs") or ""
        rhs = ins.get("rhs") or ""
        return f"[{idx:04d}] {lhs} = {rhs}"

    def _can_move_relaxed(
        idx: int,
        target_k: float,
        assign: Dict[int, int],
        source_gid: float,
        relaxed_non_chain_set: Set[int],
    ) -> bool:
        # Same as _can_move but ignore succ/use violations if successor/user is
        # non-chain and still belongs to the original source kernel.
        for p in preds.get(idx, []):
            if p not in assign:
                continue
            w = edge_weights.get((p, idx), 0)
            gp = assign[p]
            if isinstance(target_k, float) and (target_k != float(int(target_k))) and w > 0:
                if gp >= target_k:
                    return False
            else:
                if gp + w > target_k:
                    return False
        for s in succs.get(idx, []):
            if s not in assign:
                continue
            w = edge_weights.get((idx, s), 0)
            if w > 0:
                if assign[s] <= target_k:
                    if s in relaxed_non_chain_set and assign.get(s) == source_gid:
                        continue
                    return False
            elif assign[s] < target_k + w:
                if s in relaxed_non_chain_set and assign.get(s) == source_gid:
                    continue
                return False
        ins = idx_to_ins.get(idx, {})
        rhs = ins.get("rhs") or ""
        for var in extract_vars(rhs):
            def_idx = def_map.get(var)
            if def_idx is None or def_idx not in assign:
                continue
            if assign[def_idx] > target_k:
                return False
        lhs = ins.get("lhs") or ""
        if lhs:
            for use_idx in uses_by_var.get(lhs, set()):
                if use_idx not in assign:
                    continue
                w = edge_weights.get((idx, use_idx), 0)
                if w > 0:
                    if assign[use_idx] <= target_k:
                        if use_idx in relaxed_non_chain_set and assign.get(use_idx) == source_gid:
                            continue
                        return False
                elif assign[use_idx] < target_k + w:
                    if use_idx in relaxed_non_chain_set and assign.get(use_idx) == source_gid:
                        continue
                    return False
        return True

    dp_assign = None
    if isinstance(context, dict):
        dp_assign = context.get("sync_partition_dp_assign")
    new_assign: Dict[int, int] = dict(dp_assign) if isinstance(dp_assign, dict) and dp_assign else dict(base_assign)

    # Build chain list and order by topo/instr_list order.
    chain_targets = sorted(chain_targets_set)
    order_index = {idx: pos for pos, idx in enumerate(topo_order)}
    target_to_idxs: Dict[str, List[int]] = {}
    for target in chain_targets:
        idxs = [
            idx for idx, ins in idx_to_ins.items()
            if (ins.get("lhs") or "") == target or (ins.get("lhs") or "").startswith(f"{target}_")
        ]
        idxs.sort(key=lambda x: order_index.get(x, x))
        target_to_idxs[target] = idxs

    partial_targets: List[str] = []
    if isinstance(context, dict):
        partial_targets = list(context.get("interleaved_partial_chain_targets") or [])
    partial_targets = [t for t in partial_targets if t not in chain_targets]
    partial_target_to_idxs: Dict[str, List[int]] = {}
    for target in partial_targets:
        idxs = [
            idx for idx, ins in idx_to_ins.items()
            if (ins.get("lhs") or "") == target or (ins.get("lhs") or "").startswith(f"{target}_")
        ]
        idxs.sort(key=lambda x: order_index.get(x, x))
        partial_target_to_idxs[target] = idxs
    partial_length_map: Dict[str, int] = {}
    for target in partial_targets:
        partial_length_map[target] = len(partial_target_to_idxs.get(target, []))
    if log_path:
        try:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"[SyncPartition][opt3] partial_chain_targets={partial_targets}\n"
                )
                if partial_targets:
                    for target in partial_targets:
                        handle.write(
                            f"[SyncPartition][opt3]   partial={target} "
                            f"len={partial_length_map.get(target, 0)} "
                            f"idxs={partial_target_to_idxs.get(target, [])[:10]}\n"
                        )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Scheme B (order grouping) - commented out per request
    # ------------------------------------------------------------------
    # # Build chain order (opt2 kernel list appearance) and chain lengths by lhs prefix.
    # chain_targets = sorted(chain_targets_set)
    # target_order: List[str] = []
    # seen_targets: Set[str] = set()
    # kernels_by_base: Dict[int, List[int]] = defaultdict(list)
    # for idx, gid in base_assign.items():
    #     kernels_by_base[gid].append(idx)
    # for gid in sorted(kernels_by_base.keys()):
    #     for idx in sorted(kernels_by_base[gid]):
    #         ins = idx_to_ins.get(idx, {})
    #         lhs = ins.get("lhs") or ""
    #         for target in chain_targets:
    #             if target in seen_targets:
    #                 continue
    #             if lhs == target or lhs.startswith(f"{target}_"):
    #                 seen_targets.add(target)
    #                 target_order.append(target)
    #                 break
    # for target in chain_targets:
    #     if target not in seen_targets:
    #         target_order.append(target)
    #
    # target_to_idxs: Dict[str, List[int]] = {}
    # length_map: Dict[str, int] = {}
    # for target in target_order:
    #     idxs = [
    #         idx for idx, ins in idx_to_ins.items()
    #         if (ins.get("lhs") or "") == target or (ins.get("lhs") or "").startswith(f"{target}_")
    #     ]
    #     target_to_idxs[target] = sorted(idxs)
    #     length_map[target] = len(idxs)
    #
    # # Compute K_target to stay closer to K_dp than K_opt2.
    # k_opt2 = max(base_assign.values()) + 1 if base_assign else 1
    # k_dp_assign = None
    # if isinstance(context, dict):
    #     k_dp_assign = context.get("sync_partition_dp_assign")
    # k_dp = max(k_dp_assign.values()) + 1 if isinstance(k_dp_assign, dict) and k_dp_assign else k_opt2
    # alpha = None
    # if isinstance(context, dict):
    #     alpha = context.get("opt3_k_target_alpha")
    # if alpha is None:
    #     try:
    #         from common.opt3_params import OPT3_K_TARGET_ALPHA_DEFAULT
    #         alpha = OPT3_K_TARGET_ALPHA_DEFAULT
    #     except Exception:
    #         alpha = 0.2
    # try:
    #     alpha = float(alpha)
    # except Exception:
    #     alpha = 0.2
    # alpha = max(0.0, min(1.0, alpha))
    # k_target = max(1, int(math.ceil(k_dp + alpha * (k_opt2 - k_dp))))
    #
    # total_len = sum(length_map.get(t, 0) for t in target_order)
    # threshold = max(1, int(math.ceil(total_len / k_target))) if total_len else 1
    #
    # # Group chains by threshold.
    # groups: List[List[str]] = []
    # cur: List[str] = []
    # cur_len = 0
    # for target in target_order:
    #     length = length_map.get(target, 0)
    #     if cur and cur_len + length > threshold:
    #         groups.append(cur)
    #         cur = []
    #         cur_len = 0
    #     cur.append(target)
    #     cur_len += length
    # if cur:
    #     groups.append(cur)
    #
    # if log_path:
    #     try:
    #         with log_path.open("a", encoding="utf-8") as handle:
    #             handle.write(
    #                 f"[SyncPartition][opt3] chain_merge "
    #                 f"K_dp={k_dp} K_opt2={k_opt2} K_target={k_target} "
    #                 f"alpha={alpha} total_len={total_len} "
    #                 f"threshold={threshold} groups={len(groups)}\n"
    #             )
    #             for target in target_order:
    #                 handle.write(
    #                     f"[SyncPartition][opt3]   target={target} length={length_map.get(target, 0)}\n"
    #                 )
    #             for gi, grp in enumerate(groups):
    #                 total = sum(length_map.get(t, 0) for t in grp)
    #                 handle.write(
    #                     f"[SyncPartition][opt3]   group#{gi} targets={grp} total_len={total}\n"
    #                 )
    #     except Exception:
    #         pass
    #
    # # Move chains to earliest kernel in group.
    # for grp in groups:
    #     if not grp:
    #         continue
    #     anchor = grp[0]
    #     anchor_idxs = target_to_idxs.get(anchor, [])
    #     if not anchor_idxs:
    #         continue
    #     anchor_kernel = min(new_assign.get(idx, 0) for idx in anchor_idxs)
    #     for target in grp[1:]:
    #         idxs = target_to_idxs.get(target, [])
    #         if not idxs:
    #             continue
    #         # Sequential check: walk chain in order, simulate moving when allowed.
    #         temp_assign = dict(new_assign)
    #         chain_illegal: List[int] = []
    #         for idx in idxs:
    #             if not _can_move(idx, anchor_kernel, temp_assign):
    #                 chain_illegal.append(idx)
    #                 break
    #             temp_assign[idx] = anchor_kernel
    #
    #         if chain_illegal:
    #             if log_path:
    #                 try:
    #                     reason = _first_illegal_reason(chain_illegal[0], anchor_kernel, new_assign)
    #                     reason_txt = f" reason={reason}" if reason else ""
    #                     with log_path.open("a", encoding="utf-8") as handle:
    #                         handle.write(
    #                             f"[SyncPartition][opt3] chain_move_skip "
    #                             f"target={target} anchor_k={anchor_kernel} "
    #                             f"illegal_count={len(chain_illegal)} sample={chain_illegal[:5]}{reason_txt}\n"
    #                         )
    #                 except Exception:
    #                     pass
    #             continue
    #
    #         for idx in idxs:
    #             new_assign[idx] = anchor_kernel
    #         if log_path:
    #             try:
    #                 with log_path.open("a", encoding="utf-8") as handle:
    #                     handle.write(
    #                         f"[SyncPartition][opt3] chain_move "
    #                         f"target={target} -> k{anchor_kernel} "
    #                         f"moved_total={len(idxs)}\n"
    #                     )
    #             except Exception:
    #                 pass

    # DP-based chain completion: scan kernels from back to front (exclude k0).
    max_gid = max(new_assign.values()) if new_assign else 0
    if log_path:
        try:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"[SyncPartition][opt3] dp_chain_complete "
                    f"max_gid={max_gid} chains={len(chain_targets)}\n"
                )
        except Exception:
            pass

    for gid in range(max_gid, 0, -1):
        # chains present in this kernel
        present_targets = []
        for target in chain_targets:
            idxs = target_to_idxs.get(target, [])
            if any(new_assign.get(idx) == gid for idx in idxs):
                present_targets.append(target)
        for target in present_targets:
            idxs = target_to_idxs.get(target, [])
            if not idxs:
                continue
            # If any chain inst is in kernel0, do not move chain.
            if any(new_assign.get(idx) == 0 for idx in idxs):
                if log_path:
                    try:
                        with log_path.open("a", encoding="utf-8") as handle:
                            handle.write(
                                f"[SyncPartition][opt3] chain_move_skip "
                                f"target={target} anchor_k={gid} reason=kernel0_present\n"
                            )
                    except Exception:
                        pass
                continue

            # Move missing insts from earlier kernels into gid, scanning from back to front.
            missing = [
                idx for idx in idxs
                if new_assign.get(idx) != gid and new_assign.get(idx, gid) <= gid
            ]
            missing.sort(key=lambda x: order_index.get(x, x), reverse=True)
            moved: List[int] = []
            skipped: List[int] = []
            for idx in missing:
                if _can_move(idx, gid, new_assign):
                    new_assign[idx] = gid
                    moved.append(idx)
                else:
                    skipped.append(idx)
            if log_path:
                try:
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            f"[SyncPartition][opt3] chain_move "
                            f"target={target} -> k{gid} moved_total={len(moved)} "
                            f"skipped_total={len(skipped)}\n"
                        )
                        if skipped:
                            reason, offender = _first_illegal_reason(skipped[0], gid, new_assign)
                            reason_txt = f" reason={reason}" if reason else ""
                            handle.write(
                                f"[SyncPartition][opt3] chain_move_skip "
                                f"target={target} anchor_k={gid} "
                                f"illegal_count={len(skipped)} sample={skipped[:5]}{reason_txt}\n"
                            )
                            if reason:
                                handle.write(
                                    f"[SyncPartition][opt3] chain_move_skip_detail "
                                    f"cur={_fmt_inst(skipped[0])} offender={_fmt_inst(offender)}\n"
                                )
                except Exception:
                    pass
    t_phase1_end = perf_counter()
    try:
        logger.info(
            f"[SyncPartition][opt3][perf] phase1_chain_complete "
            f"elapsed={t_phase1_end - t_phase1_start:.4f}s"
        )
    except Exception:
        pass

    chain_idx_set: Set[int] = set()
    for t in chain_targets:
        chain_idx_set.update(target_to_idxs.get(t, []))
    partial_idx_set: Set[int] = set()
    for t in partial_targets:
        partial_idx_set.update(partial_target_to_idxs.get(t, []))
    topo_pos = {idx: pos for pos, idx in enumerate(topo_order)}
    # Family detection should not rely on literal naming conventions (e.g. mX/atXinarow).
    # Instead, derive family from known chain/partial targets in context.
    family_targets = sorted(set(chain_targets) | set(partial_targets), key=len, reverse=True)

    def _rank_idx(idx: int) -> int:
        if idx in chain_idx_set:
            return 0
        if idx in partial_idx_set:
            return 1
        return 2

    def _family_idx(idx: int) -> str:
        ins = idx_to_ins.get(idx, {})
        lhs = ins.get("lhs") or ""
        for t in family_targets:
            if lhs == t or lhs.startswith(f"{t}_"):
                return t
        return ""

    def _build_ordered_by_gid(assign: Dict[int, int], grouped: bool = False) -> Dict[int, List[int]]:
        ordered: Dict[int, List[int]] = defaultdict(list)
        if not grouped:
            for idx in topo_order:
                gid = assign.get(idx)
                if gid is None:
                    continue
                ordered[gid].append(idx)
            return ordered

        gids = sorted(set(assign.values()), key=lambda x: float(x))
        for gid in gids:
            members = [idx for idx in topo_order if assign.get(idx) == gid]
            if not members:
                continue
            mset = set(members)
            indeg: Dict[int, int] = {idx: 0 for idx in members}
            succ_local: Dict[int, List[int]] = {idx: [] for idx in members}
            for idx in members:
                for p in preds.get(idx, []):
                    if p in mset:
                        indeg[idx] += 1
                        succ_local[p].append(idx)
            # O((V+E)logV): dependency-safe ordering using priority heap.
            # Priority key: rank -> family first-appearance -> topo position.
            fam_first: Dict[Tuple[int, str], int] = {}
            for idx in members:
                r = _rank_idx(idx)
                f = _family_idx(idx)
                k = (r, f)
                if k not in fam_first:
                    fam_first[k] = topo_pos.get(idx, 10**9)

            def _prio(i: int) -> Tuple[int, int, int]:
                r = _rank_idx(i)
                f = _family_idx(i)
                return (r, fam_first.get((r, f), 10**9), topo_pos.get(i, 10**9))

            heap: List[Tuple[int, int, int, int]] = []
            for idx in members:
                if indeg[idx] == 0:
                    p0, p1, p2 = _prio(idx)
                    heapq.heappush(heap, (p0, p1, p2, idx))

            out: List[int] = []
            while heap:
                _, _, _, cur = heapq.heappop(heap)
                out.append(cur)
                for nxt in succ_local.get(cur, []):
                    indeg[nxt] -= 1
                    if indeg[nxt] == 0:
                        p0, p1, p2 = _prio(nxt)
                        heapq.heappush(heap, (p0, p1, p2, nxt))
            if len(out) != len(members):
                out = sorted(members, key=lambda i: (_rank_idx(i), topo_pos.get(i, 10**9)))
            ordered[gid] = out
        return ordered

    def _log_kernel_list(assign: Dict[int, int], tag: str) -> None:
        if not log_path:
            return
        try:
            ordered = _build_ordered_by_gid(assign)
            sorted_gids = sorted(ordered.keys())
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"[SyncPartition][opt3] kernel list {tag}:\n")
                # kernel_idx is the final dense index after sorted(gid),
                # which is what downstream kernel_list/codegen enumeration uses.
                for kernel_idx, gid in enumerate(sorted_gids):
                    ids = ordered.get(gid, [])
                    non_chain_cnt = sum(
                        1 for idx in ids if idx not in chain_idx_set and idx not in partial_idx_set
                    )
                    handle.write(
                        f"[SyncPartition][opt3]   k{gid} -> idx={kernel_idx} "
                        f"count={len(ids)} non_chain={non_chain_cnt}\n"
                    )
        except Exception:
            pass

    t_phase1_reorder_start = perf_counter()
    # Phase1 post-processing: reorder each kernel as chain -> partial -> non-chain
    # while preserving local dependency legality via topo-ready scheduling.
    ordered_by_gid: Dict[int, List[int]] = _build_ordered_by_gid(new_assign, grouped=True)
    if isinstance(context, dict):
        try:
            context["opt3_pre_split_order_map"] = {
                gid: list(idxs) for gid, idxs in ordered_by_gid.items()
            }
        except Exception:
            pass
    t_phase1_reorder_end = perf_counter()
    try:
        logger.info(
            f"[SyncPartition][opt3][perf] phase1_reorder "
            f"elapsed={t_phase1_reorder_end - t_phase1_reorder_start:.4f}s"
        )
    except Exception:
        pass

    # Log per-kernel chain targets in appearance order (after initial adjustment).
    if log_path:
        try:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("[SyncPartition][opt3] per-kernel chain targets (in-appearance order):\n")
                handle.write("[SyncPartition][opt3] legend: target:len = full-chain, target:len* = partial-chain\n")
                for gid in range(1, max_gid + 1):
                    idxs = ordered_by_gid.get(gid, [])
                    if not idxs:
                        continue
                    seen: Set[str] = set()
                    parts: List[str] = []
                    for idx in idxs:
                        ins = idx_to_ins.get(idx, {})
                        lhs = ins.get("lhs") or ""
                        for target in chain_targets:
                            if target in seen:
                                continue
                            if lhs == target or lhs.startswith(f"{target}_"):
                                seen.add(target)
                                parts.append(f"{target}:{length_map.get(target, 0)}")
                                break
                        for target in partial_targets:
                            if target in seen:
                                continue
                            if lhs == target or lhs.startswith(f"{target}_"):
                                seen.add(target)
                                parts.append(f"{target}:{partial_length_map.get(target, 0)}*")
                                break
                    if parts:
                        handle.write(f"[SyncPartition][opt3]   k{gid} targets={parts}\n")
                handle.write("[SyncPartition][opt3] per-kernel partial targets (in-appearance order):\n")
                for gid in range(1, max_gid + 1):
                    idxs = ordered_by_gid.get(gid, [])
                    if not idxs:
                        continue
                    seen_p: Set[str] = set()
                    parts_p: List[str] = []
                    for idx in idxs:
                        ins = idx_to_ins.get(idx, {})
                        lhs = ins.get("lhs") or ""
                        for target in partial_targets:
                            if target in seen_p:
                                continue
                            if lhs == target or lhs.startswith(f"{target}_"):
                                seen_p.add(target)
                                parts_p.append(f"{target}:{partial_length_map.get(target, 0)}")
                                break
                    if parts_p:
                        handle.write(f"[SyncPartition][opt3]   k{gid} partial={parts_p}\n")
        except Exception:
            pass

    _log_kernel_list(new_assign, "after_phase1_chain_complete")
    
    enable_stage2 = OPT3_ENABLE_STAGE2_DEFAULT
    if isinstance(context, dict) and "opt3_enable_stage2" in context:
        raw_stage2 = context.get("opt3_enable_stage2")
        if isinstance(raw_stage2, str):
            enable_stage2 = raw_stage2.strip().lower() in {"1", "true", "yes", "on"}
        else:
            enable_stage2 = bool(raw_stage2)

    if not enable_stage2:
        if isinstance(context, dict):
            try:
                context["opt3_pre_split_assign"] = dict(new_assign)
                context["opt3_post_split_order_map"] = {
                    gid: list(idxs) for gid, idxs in ordered_by_gid.items()
                }
            except Exception:
                pass
        if log_path:
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        "[SyncPartition][opt3] stage2/3 disabled: stop after phase1_chain_complete\n"
                    )
            except Exception:
                pass
        return new_assign

    t_merged_split_start = perf_counter()
    # Unified split stage (merge old phase2+phase3):
    # evaluate full+partial targets together in current kernel order.
    eta_split = OPT3_CHAIN_ETA_DEFAULT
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
        eta_split = resolve_opt3_chain_eta(
            app_name=app_name,
            pablo_path=pablo_path,
            default=OPT3_CHAIN_ETA_DEFAULT,
        )
        if "opt3_chain_eta" in context:
            raw_eta_split = context.get("opt3_chain_eta", eta_split)
            if isinstance(raw_eta_split, str) and raw_eta_split.strip().upper() in {"N/A", "NA", "NONE", "NULL"}:
                eta_split = 0.0
            else:
                try:
                    eta_split = float(raw_eta_split)
                except Exception:
                    eta_split = 0.0
    if eta_split <= 0:
        eta_split = OPT3_CHAIN_ETA_DEFAULT
    try:
        if logger is not None:
            logger.info(
                f"[Opt3] eta_split app={app_name} pablo={pablo_path} "
                f"context_override={context.get('opt3_chain_eta') if isinstance(context, dict) else None} "
                f"eta_split={eta_split}"
            )
    except Exception:
        pass
    threshold_cap = max(1, int(max_globals_per_kernel))
    if isinstance(context, dict):
        context["opt3_pre_split_assign"] = dict(new_assign)

    def _target_len(t: str) -> int:
        if t in length_map:
            return int(length_map.get(t, 0))
        return int(partial_length_map.get(t, 0))

    all_targets = sorted(set(chain_targets) | set(partial_targets), key=len, reverse=True)
    idx_to_target: Dict[int, str] = {}
    for idx, ins in idx_to_ins.items():
        lhs = ins.get("lhs") or ""
        for t in all_targets:
            if lhs == t or lhs.startswith(f"{t}_"):
                idx_to_target[idx] = t
                break
    # Maintain explicit per-kernel instruction order after phase1.
    order_map_live: Dict[float, List[int]] = {
        float(gid): list(idxs) for gid, idxs in ordered_by_gid.items()
    }

    for gid in range(max_gid, 0, -1):
        gid_f = float(gid)
        idxs_in_gid = order_map_live.get(gid_f, [])
        if not idxs_in_gid:
            continue

        # Build merged target list using phase1 kernel order (already grouped/continuous).
        ordered_targets: List[str] = []
        seen_t: Set[str] = set()
        for idx in idxs_in_gid:
            t = idx_to_target.get(idx)
            if not t or t in seen_t:
                continue
            seen_t.add(t)
            ordered_targets.append(t)
        if not ordered_targets:
            continue

        full_targets = [t for t in ordered_targets if t in chain_targets]
        partial_targets_k = [t for t in ordered_targets if t in partial_targets]
        total_full = sum(_target_len(t) for t in full_targets)
        total_partial = sum(_target_len(t) for t in partial_targets_k)
        total_len = total_full + total_partial
        n_targets = len(ordered_targets)
        avg_len = (float(total_len) / float(n_targets)) if n_targets else 0.0
        threshold = max(1, int(avg_len * eta_split))
        threshold = min(threshold, threshold_cap)

        if log_path:
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"[SyncPartition][opt3] merged_kernel "
                        f"k{gid} full_targets={full_targets} full_total_len={total_full} "
                        f"partial_targets={partial_targets_k} partial_total_len={total_partial} "
                        f"all_targets={ordered_targets} total_len={total_len} n={n_targets} "
                        f"avg={avg_len:.3f} eta={eta_split} threshold={threshold}\n"
                    )
            except Exception:
                pass

        if total_len <= threshold:
            continue

        groups: List[List[str]] = []
        cur: List[str] = []
        cur_len = 0
        for t in ordered_targets:
            l = _target_len(t)
            if cur and cur_len + l > threshold:
                groups.append(cur)
                cur = []
                cur_len = 0
            cur.append(t)
            cur_len += l
        if cur:
            groups.append(cur)

        if log_path:
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"[SyncPartition][opt3] merged_split "
                        f"k{gid} total_len={total_len} threshold={threshold} "
                        f"targets={ordered_targets} groups={len(groups)}\n"
                    )
            except Exception:
                pass

        # Move merged target groups into sub-kernels k{gid}.{sub}
        target_idx_set: Set[int] = {idx for idx in idxs_in_gid if idx_to_target.get(idx) in set(ordered_targets)}
        non_chain_set: Set[int] = {
            idx for idx in idxs_in_gid if idx not in target_idx_set
        }

        frac_denom = len(groups) + 1
        for sub_id, grp in enumerate(groups):
            new_k = gid + (sub_id + 1) / frac_denom
            new_kf = float(new_k)
            if new_kf not in order_map_live:
                order_map_live[new_kf] = []
            for t in grp:
                # Keep target block contiguous based on current kernel order.
                block = [idx for idx in idxs_in_gid if new_assign.get(idx) == gid_f and idx_to_target.get(idx) == t]
                if not block:
                    continue
                moved = len(block)
                skipped = 0
                total = len(block)
                # Per request: target blocks are moved directly after grouping;
                # legality checks are deferred to non-chain append stage.
                for idx in block:
                    new_assign[idx] = new_kf
                order_map_live[new_kf].extend(block)
                if log_path:
                    try:
                        with log_path.open("a", encoding="utf-8") as handle:
                            handle.write(
                                f"[SyncPartition][opt3] merged_split_move "
                                f"target={t} -> k{new_kf} total={total} moved={moved} skipped={skipped}\n"
                            )
                    except Exception:
                        pass

        target_to_kernel: Dict[str, float] = {}
        for t in ordered_targets:
            idxs = [idx for idx in idxs_in_gid if idx_to_target.get(idx) == t]
            if not idxs:
                continue
            anchor = None
            for i in idxs:
                if new_assign.get(i) is not None:
                    anchor = float(new_assign.get(i))
                    break
            if anchor is not None:
                target_to_kernel[t] = anchor

        # Non-chain: append to the tail of a legal split kernel, preserving source order.
        non_chain = [
            idx for idx in idxs_in_gid
            if new_assign.get(idx) == gid_f and idx_to_target.get(idx) is None
        ]
        candidates = [float(gid + (i + 1) / frac_denom) for i in range(len(groups))]
        for idx in non_chain:
            moved = False
            ins = idx_to_ins.get(idx, {})
            rhs = ins.get("rhs") or ""
            preferred = None
            for t in ordered_targets:
                if t in rhs and t in target_to_kernel:
                    preferred = float(target_to_kernel[t])
                    break
            try_list = [preferred] + candidates if preferred is not None else candidates
            for new_k in try_list:
                if new_k is None:
                    continue
                if _can_move_relaxed(idx, new_k, new_assign, gid_f, non_chain_set):
                    new_assign[idx] = new_k
                    order_map_live.setdefault(float(new_k), []).append(idx)
                    moved = True
                    break
            if not moved:
                new_assign[idx] = gid_f
        # Keep only remaining instructions in original kernel order.
        order_map_live[gid_f] = [idx for idx in idxs_in_gid if new_assign.get(idx) == gid_f]

    _log_kernel_list(new_assign, "after_phase2_phase3_merged_split_before_non_chain_adjust")

    # Final adjustment: if a kernel is still heavy and non-chain itself is heavy,
    # move non-chain into a new sub-kernel k{base}.x (without reusing existing ids).
    existing_ids: Set[float] = {float(v) for v in new_assign.values()}

    def _alloc_new_subkernel_id(base_key: float) -> float:
        base_int = int(base_key)
        # Use a fine denominator to avoid collisions with existing fractional ids.
        denom = 10000
        for i in range(1, denom):
            cand = base_int + (i / denom)
            if cand not in existing_ids:
                existing_ids.add(cand)
                return cand
        # Fallback: append a tiny epsilon sequence if the range is saturated.
        eps = 1e-6
        cand = base_int + 0.999
        while cand in existing_ids:
            cand += eps
        existing_ids.add(cand)
        return cand

    enable_non_chain_multi_split = OPT3_NON_CHAIN_MULTI_SPLIT_DEFAULT
    if app_name == "CAV":
        enable_non_chain_multi_split = False
    # if isinstance(context, dict):
    #     app_name_non_chain = (
    #         context.get("app_name")
    #         or context.get("current_app_name")
    #         or context.get("target_app")
    #         or ""
    #     )
    #     app_key = str(app_name_non_chain).strip().lower()
    #     # App-specific override: force multi-split on selected apps.
    #     if app_key in {"protomata", "pro"}:
    #         enable_non_chain_multi_split = True
    #         if log_path:
    #             try:
    #                 with log_path.open("a", encoding="utf-8") as handle:
    #                     handle.write(
    #                         f"[SyncPartition][opt3] app_override non_chain_multi_split=True app={app_name_non_chain}\n"
    #                     )
    #             except Exception:
    #                 pass
    gids_snapshot = sorted([k for k in order_map_live.keys() if k != 0.0], key=float)
    for gidf in gids_snapshot:
        ids = list(order_map_live.get(gidf, []))
        if not ids:
            continue
        non_chain_ids = [idx for idx in ids if idx not in chain_idx_set and idx not in partial_idx_set]
        if len(ids) <= threshold_cap or len(non_chain_ids) <= threshold_cap:
            continue
        
        
        if enable_non_chain_multi_split:
            # Multi split: m = ceil(non_chain / threshold_cap), then average by source order.
            n_non = len(non_chain_ids)
            m = max(1, (n_non + threshold_cap - 1) // threshold_cap)
            sub_kernels = [_alloc_new_subkernel_id(gidf) for _ in range(m)]
            target_k_by_idx: Dict[int, float] = {}
            for pos, idx in enumerate(non_chain_ids):
                bid = min(m - 1, (pos * m) // n_non)
                tk = sub_kernels[bid]
                target_k_by_idx[idx] = tk
                new_assign[idx] = tk
            pending: Set[int] = set(non_chain_ids)
            changed = True
            while changed and pending:
                changed = False
                for idx in list(pending):
                    tk = target_k_by_idx.get(idx, gidf)
                    if _can_move_relaxed(idx, tk, new_assign, gidf, set(non_chain_ids)):
                        pending.remove(idx)
                        continue
                    new_assign[idx] = gidf
                    pending.remove(idx)
                    changed = True
            remain_order = [idx for idx in ids if new_assign.get(idx) == gidf]
            order_map_live[gidf] = remain_order
            for sk in sub_kernels:
                moved_order = [idx for idx in ids if new_assign.get(idx) == sk]
                if moved_order:
                    order_map_live.setdefault(sk, []).extend(moved_order)
            if log_path:
                try:
                    moved = sum(1 for idx in non_chain_ids if new_assign.get(idx) != gidf)
                    skipped = len(non_chain_ids) - moved
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(
                            f"[SyncPartition][opt3] non_chain_split_multi "
                            f"k{gidf} -> subkernels={sub_kernels} m={m} "
                            f"total_non_chain={len(non_chain_ids)} moved={moved} "
                            f"skipped={skipped} threshold={threshold_cap}\n"
                        )
                except Exception:
                    pass
            continue
        
        
        
        new_k = _alloc_new_subkernel_id(gidf)
        # Two-step policy:
        # (1) move all non-chain as a whole block to preserve relative order.
        # (2) validate legality; rollback only illegal ones back to source kernel.
        for idx in non_chain_ids:
            new_assign[idx] = new_k

        pending: Set[int] = set(non_chain_ids)
        changed = True
        while changed and pending:
            changed = False
            for idx in list(pending):
                if _can_move_relaxed(idx, new_k, new_assign, gidf, set(non_chain_ids)):
                    pending.remove(idx)
                    continue
                # Illegal under current state: rollback this instruction to source kernel.
                new_assign[idx] = gidf
                pending.remove(idx)
                changed = True

        moved = sum(1 for idx in non_chain_ids if new_assign.get(idx) == new_k)
        skipped = len(non_chain_ids) - moved
        first_skip_idx = next((idx for idx in non_chain_ids if new_assign.get(idx) != new_k), None)
        first_skip_reason = None
        first_offender = None
        if first_skip_idx is not None:
            first_skip_reason, first_offender = _first_illegal_reason(first_skip_idx, new_k, new_assign)
        # Preserve source order: moved non-chain appended to new kernel tail.
        moved_order = [idx for idx in ids if new_assign.get(idx) == new_k]
        remain_order = [idx for idx in ids if new_assign.get(idx) == gidf]
        order_map_live[gidf] = remain_order
        if moved_order:
            order_map_live.setdefault(new_k, []).extend(moved_order)
        if log_path:
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"[SyncPartition][opt3] non_chain_split "
                        f"k{gidf} -> k{new_k} total_non_chain={len(non_chain_ids)} "
                        f"moved={moved} skipped={skipped} threshold={threshold_cap}\n"
                    )
                    if skipped and first_skip_reason:
                        handle.write(
                            f"[SyncPartition][opt3] non_chain_split_skip_detail "
                            f"reason={first_skip_reason} offender={_fmt_inst(first_offender)}\n"
                        )
            except Exception:
                pass

    _log_kernel_list(new_assign, "after_phase2_phase3_merged_split_after_non_chain_adjust")
    if isinstance(context, dict):
        try:
            context["opt3_post_split_order_map"] = {gid: list(idxs) for gid, idxs in order_map_live.items() if idxs}
        except Exception:
            pass
    t_merged_split_end = perf_counter()
    try:
        logger.info(
            f"[SyncPartition][opt3][perf] phase2_phase3_merged_split "
            f"elapsed={t_merged_split_end - t_merged_split_start:.4f}s"
        )
    except Exception:
        pass

    if log_path:
        try:
            missing = sorted(base_idx_set - set(new_assign.keys()))
            log_lines = [
                "[SyncPartition][opt3] rebalance end",
                f"[SyncPartition][opt3] max_globals_per_kernel={max_globals_per_kernel}",
            ]
            if missing:
                log_lines.append(f"[SyncPartition][opt3] missing idxs: {missing[:10]}")
                log_lines.append(f"[SyncPartition][opt3] missing idxs count={len(missing)}")
            peak, counts, _globals = peak_kernel_globals(new_assign, instr_list, True)
            log_lines.append(f"[SyncPartition][opt3] peak_globals={peak} counts={counts}")
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(log_lines) + "\n")
        except Exception as exc:
            logger.warn(f"[SyncPartition][opt3] log failed: {exc}")

    # Diagnostic minimal repair: enforce final def-use order without splitting
    # or rolling back kernels. Existing temporary float IDs are compared by
    # their final numeric order through dense ranks.
    try:
        ordered_gids = sorted({float(g) for g in new_assign.values()}, key=float)
        gid_rank = {g: i for i, g in enumerate(ordered_gids)}
        repair_moves = []
        max_repairs = max(1, len(new_assign) * 2)
        for _round in range(max_repairs):
            changed = False
            for producer in topo_order:
                if producer not in new_assign:
                    continue
                producer_rank = gid_rank.get(float(new_assign[producer]))
                if producer_rank is None:
                    continue
                for consumer in succs.get(producer, []):
                    if consumer not in new_assign:
                        continue
                    weight = int(edge_weights.get((producer, consumer), 0))
                    consumer_rank = gid_rank.get(float(new_assign[consumer]))
                    if consumer_rank is None:
                        continue
                    required_rank = producer_rank + weight
                    if consumer_rank >= required_rank:
                        continue
                    if required_rank >= len(ordered_gids):
                        if log_path:
                            with log_path.open("a", encoding="utf-8") as handle:
                                handle.write(
                                    f"[SyncPartition][opt3][final_defuse] unresolved "
                                    f"producer={producer} consumer={consumer} "
                                    f"producer_rank={producer_rank} weight={weight}\n"
                                )
                        continue
                    old_gid = new_assign[consumer]
                    new_gid = ordered_gids[required_rank]
                    if float(old_gid) == float(new_gid):
                        continue
                    new_assign[consumer] = new_gid
                    repair_moves.append((producer, consumer, old_gid, new_gid, weight))
                    changed = True
                    if log_path:
                        with log_path.open("a", encoding="utf-8") as handle:
                            handle.write(
                                f"[SyncPartition][opt3][final_defuse] move "
                                f"producer={producer} consumer={consumer} "
                                f"old_gid={old_gid} new_gid={new_gid} weight={weight}\n"
                            )
            if not changed:
                break
        remaining = []
        for producer in topo_order:
            if producer not in new_assign:
                continue
            producer_rank = gid_rank.get(float(new_assign[producer]))
            if producer_rank is None:
                continue
            for consumer in succs.get(producer, []):
                if consumer not in new_assign:
                    continue
                consumer_rank = gid_rank.get(float(new_assign[consumer]))
                weight = int(edge_weights.get((producer, consumer), 0))
                if consumer_rank is not None and consumer_rank < producer_rank + weight:
                    remaining.append((producer, consumer, producer_rank, consumer_rank, weight))
        if log_path:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"[SyncPartition][opt3][final_defuse] moves={len(repair_moves)} "
                    f"remaining={len(remaining)}\n"
                )
    except Exception as exc:
        # The project logger exposes ``warn`` (rather than ``warning``).
        # Keep the repair fallback non-fatal when diagnostic logging fails.
        logger.warn(f"[SyncPartition][opt3][final_defuse] repair failed: {exc}")

    try:
        logger.info(
            f"[SyncPartition][opt3][perf] total elapsed={perf_counter() - t_total_start:.4f}s"
        )
    except Exception:
        pass
    return new_assign
