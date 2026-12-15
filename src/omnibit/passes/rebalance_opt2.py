from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any, Optional


def rebalance_opt2(
    *,
    lp_assign: Dict[int, int],
    instr_list: List[Dict[str, Any]],
    succs: Dict[int, List[int]] | Dict[int, Set[int]],
    edge_weights: Dict[Tuple[int, int], int],
    chain_infos: List[Dict[str, Any]],
    logger,
    stage1_log: Optional[Path] = None,
    stage2_log: Optional[Path] = None,
    stage3_log: Optional[Path] = None,
) -> Dict[int, int]:
    """
    Rebalance opt2:
      - keep kernel0 as in lp_assign
      - place each chain (rewrite-produced) in its own kernel, ordered by chain start
      - assign remaining instructions in topo order to earliest feasible kernel
    """
    if not lp_assign:
        return {}

    logger.info(
        f"[SyncPartition][opt2] start: {len(lp_assign)} assigned nodes, "
        f"{len(chain_infos)} chains"
    )
    idx_set = {entry["idx"] for entry in instr_list if entry.get("idx") is not None}
    idx_to_instr = {entry.get("idx"): entry for entry in instr_list if entry.get("idx") is not None}
    # Debug: check succs for a specific instruction if present.
    # if 708 in idx_to_instr:
    #     succ_ids = list(succs.get(708, []))
    #     succ_names = []
    #     for s in succ_ids:
    #         entry = idx_to_instr.get(s, {})
    #         succ_names.append(f"[{s:04d}] {entry.get('lhs','')} = {entry.get('rhs','')}")
    #     logger.info(f"[SyncPartition][opt2] succs of [0708]: {succ_names if succ_names else 'NONE'}")

    # kernel0 stays unchanged
    new_assign: Dict[int, int] = {idx: gid for idx, gid in lp_assign.items() if gid == 0}

    chain_targets = [info.get("target") for info in chain_infos if info.get("target")]
    chain_targets_set = set(chain_targets)

    # Map target -> chain insts (based on lhs prefix)
    chain_to_nodes: Dict[str, Set[int]] = {t: set() for t in chain_targets}
    for entry in instr_list:
        idx = entry.get("idx")
        if idx is None:
            continue
        if idx in new_assign:
            continue
        lhs = entry.get("lhs") or ""
        for target in chain_targets:
            if lhs == target or lhs.startswith(f"{target}_"):
                chain_to_nodes[target].add(idx)
                break

    # Sort chains by the idx of the target instruction itself (lhs == target).
    chain_order: List[str] = []
    target_idx: Dict[str, int] = {}
    for entry in instr_list:
        idx = entry.get("idx")
        lhs = entry.get("lhs") or ""
        if idx is None:
            continue
        if lhs in chain_to_nodes and lhs == lhs:
            target_idx[lhs] = idx
    for target in chain_targets:
        nodes = chain_to_nodes.get(target, set())
        if nodes:
            chain_order.append(target)
    chain_order.sort(
        key=lambda t: target_idx.get(t, min(chain_to_nodes[t]))
    )
    
    # Stage1: assign each chain to its own kernel, sequentially from 1..N (ignore min_k).
    next_kernel = 1
    for target in chain_order:
        nodes = chain_to_nodes.get(target, set())
        if not nodes:
            continue
        for idx in nodes:
            new_assign[idx] = next_kernel
        next_kernel += 1

    # Stage1: put all non-chain instructions into a single trailing bucket (k+1).
    topo_order = _topo_sort(succs)
    non_chain_kernel = max(1, next_kernel)
    for idx in topo_order:
        if idx not in idx_set or idx in new_assign:
            continue
        new_assign[idx] = non_chain_kernel

    non_chain_kernel = max(new_assign.values())

    if stage1_log is not None:
        _log_assignment(
            new_assign,
            instr_list,
            prefix="[SyncPartition][Rebalance][opt2][Stage1]",
            log_path=stage1_log,
        )

    # Stage2: place non-chain instructions earlier while preserving constraints.
    preds_map = _build_preds(succs)
    kernel_sizes: Dict[int, int] = defaultdict(int)
    for gid in new_assign.values():
        kernel_sizes[gid] += 1
    max_kernel = max(new_assign.values())

    def shift_from(k_start: int) -> None:
        # Insert a new kernel at k_start by shifting all existing gids >= k_start up by 1.
        # This keeps kernel ids continuous and preserves relative order.
        nonlocal max_kernel
        for idx in list(new_assign.keys()):
            if new_assign[idx] >= k_start:
                new_assign[idx] += 1
        for k in sorted(kernel_sizes.keys(), reverse=True):
            if k >= k_start:
                kernel_sizes[k + 1] = kernel_sizes.get(k + 1, 0) + kernel_sizes[k]
                kernel_sizes[k] = 0
        max_kernel += 1

    # Stage2 uses a "bucket" kernel that holds all unplaced non-chain nodes.
    # The bucket is always the last kernel; processed nodes are never left in it.
    chain_node_set: Set[int] = set()
    for nodes in chain_to_nodes.values():
        chain_node_set |= nodes
    last_kernel_nodes = {
        idx for idx, gid in new_assign.items() if gid == non_chain_kernel
    }
    non_chain_nodes = [
        idx
        for idx in sorted(last_kernel_nodes)
        if idx in idx_set and idx not in chain_node_set
    ]
    non_chain_node_set = set(non_chain_nodes)
    # Prioritize non-chain nodes that are preds/succs of any chain node.
    # chain_related: Set[int] = set()
    # for cidx in chain_node_set:
    #     for p in preds_map.get(cidx, set()):
    #         if p in non_chain_node_set:
    #             chain_related.add(p)
    #     for s in succs.get(cidx, []):
    #         if s in non_chain_node_set:
    #             chain_related.add(s)
    # non_chain_nodes.sort(key=lambda i: (0 if i in chain_related else 1, i))
    pending = list(non_chain_nodes)
    pending_set = set(pending)
    max_iters = max(1, len(pending)) * 4
    iters = 0
    # Original kernels are the chain kernels from Stage1: 1..non_chain_kernel-1.
    orig_gids = set(range(1, non_chain_kernel))
    def _dump_stage2_kernels(tag: str) -> None:
        lines = [f"[SyncPartition][opt2][scan] {tag} kernels:"]
        kernels: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in new_assign.items():
            if gid == 0:
                continue
            kernels[gid].append(idx)
        max_gid = max(kernels.keys(), default=1)
        for gid in range(1, max_gid):
            idxs = sorted(kernels.get(gid, []))
            tag_gid = "orig" if any(i in chain_node_set for i in idxs) else "new"
            lines.append(
                f"[SyncPartition][opt2][scan] -- Kernel #{gid} [{tag_gid}]: "
                f"{', '.join(f'{i:04d}' for i in idxs)}"
            )
        if stage2_log is not None:
            with stage2_log.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        else:
            logger.info("\n".join(lines))

    # debug_idxs = {224, 225, 226, 227, 228, 229, 230}
    while pending_set and iters < max_iters:
        iters += 1
        moved_any = False
        next_pending: List[int] = []
        for idx in pending:
            if idx not in pending_set:
                continue
            _dump_stage2_kernels(f"iter={iters} before idx={idx:04d}")
            max_kernel = max(new_assign.values())
            bucket_gid = max_kernel
            cur_gid = new_assign.get(idx, bucket_gid)
            # if idx in debug_idxs:
            # logger.info(
            #     f"[SyncPartition][opt2][debug] idx={idx} cur_gid={cur_gid} max_kernel={max_kernel} "
            #     f"preds={sorted([p for p in preds_map.get(idx, set()) if p in idx_set])} "
            #     f"succs={sorted([s for s in succs.get(idx, []) if s in idx_set])}"
            # )
            # logger.info(
            #     f"[SyncPartition][opt2][debug] idx={idx} bucket_gid={max_kernel} "
            #     f"in_bucket={cur_gid == max_kernel}"
            # )
            def _pred_succ_bounds(cur_max: int) -> Tuple[int, int, bool]:
                # Compute bounds from preds/succs outside the trailing bucket.
                max_pred = 0
                has_real_pred = False
                for p in preds_map.get(idx, set()):
                    if p not in idx_set:
                        continue
                    g_p = new_assign.get(p, lp_assign.get(p, cur_gid))
                    if g_p == cur_max and p in pending_set:
                        # ignore preds still sitting in the trailing bucket
                        continue
                    # Stage2 inserts each non-chain into its own kernel, so we
                    # do not add w here (the separation already accounts for sync).
                    max_pred = max(max_pred, g_p)
                    if g_p > 0:
                        has_real_pred = True

                min_succ = cur_max
                for s in succs.get(idx, []):
                    if s not in idx_set:
                        continue
                    g_s = new_assign.get(s, lp_assign.get(s, cur_max))
                    if g_s == cur_max and s in pending_set:
                        # ignore succs still sitting in the trailing bucket
                        continue
                    # Stage2 inserts each non-chain into its own kernel, so we
                    # do not subtract w here.
                    min_succ = min(min_succ, g_s)

                if max_pred < 0:
                    max_pred = 0
                return (max_pred, min_succ, has_real_pred)

            # Compute bounds based on already-placed preds/succs.
            max_pred, min_succ, has_real_pred = _pred_succ_bounds(max_kernel)
            # if idx in debug_idxs:
            # logger.info(
            #     f"[SyncPartition][opt2][debug] idx={idx} range {max_pred}-{min_succ} "
            #     f"pred_gids={[new_assign.get(p, lp_assign.get(p, max_kernel)) for p in preds_map.get(idx, set()) if p in idx_set]} "
            #     f"succ_gids={[new_assign.get(s, lp_assign.get(s, max_kernel)) for s in succs.get(idx, []) if s in idx_set]}"
            # )

            # Always insert a new kernel to place this non-chain node.
            # Place immediately AFTER latest pred (max_pred + 1).
            guard = 0
            while (max_pred + 1 if has_real_pred else 1) > min_succ and guard < 8:
                # push succs forward to reopen the window
                shift_from(max(1, min_succ))
                max_kernel = max(new_assign.values())
                bucket_gid = max_kernel
                pending_set |= {
                    n for n in non_chain_node_set if new_assign.get(n) == bucket_gid
                }
                max_pred, min_succ, has_real_pred = _pred_succ_bounds(max_kernel)
                guard += 1
            # Allow preds in kernel0 to count (max_pred may be 0), but never insert into k0.
            insert_k = max(max_pred + 1, 1)
            # if idx in debug_idxs:
            # logger.info(
            #     f"[SyncPartition][opt2][debug] idx={idx} inserting new kernel at {insert_k} "
            #     f"(min_k={max_pred}, max_k={min_succ})"
            # )
            # if idx in (815, 818):
            #     logger.info(
            #         f"[SyncPartition][opt2][debug] idx={idx:04d} pre-shift insert_k={insert_k} "
            #         f"cur_gid={cur_gid} max_kernel={max_kernel}"
            #     )
            # Temporarily remove the node so it does not get shifted with the bucket.
            prev_gid = new_assign.pop(idx, cur_gid)
            shift_from(insert_k)
            new_assign[idx] = prev_gid
            # if idx in (815, 818):
            #     logger.info(
            #         f"[SyncPartition][opt2][debug] idx={idx:04d} post-shift "
            #         f"new_max={max(new_assign.values())} gid_{idx:04d}={new_assign.get(idx)}"
            #     )
            max_kernel = max(new_assign.values())
            bucket_gid = max_kernel
            pending_set |= {
                n for n in non_chain_node_set if new_assign.get(n) == bucket_gid
            }
            # After shift_from(insert_k), always place it into the newly created kernel.
            best_k = insert_k
            if new_assign.get(idx) != best_k:
                kernel_sizes[cur_gid] = max(0, kernel_sizes.get(cur_gid, 0) - 1)
                kernel_sizes[best_k] = kernel_sizes.get(best_k, 0) + 1
                new_assign[idx] = best_k
                moved_any = True
            # if idx in (815, 818):
            #     logger.info(
            #         f"[SyncPartition][opt2][debug] idx={idx:04d} after-assign "
            #         f"gid_{idx:04d}={new_assign.get(idx)} max_kernel={max(new_assign.values())}"
            #     )
            pending_set.discard(idx)
            _dump_stage2_kernels(f"iter={iters} after idx={idx:04d}")
        pending = next_pending
        if not moved_any and pending_set:
            logger.info(
                f"[SyncPartition][opt2] non-chain unresolved after iter {iters}: "
                f"{sorted(pending_set)}"
            )
            break

    if stage2_log is not None:
        _log_assignment(
            new_assign,
            instr_list,
            prefix="[SyncPartition][Rebalance][opt2][Stage2]",
            log_path=stage2_log,
        )
        
    # '''
    # Stage3: merge pass
    # Scan kernels from k1..kN and try to move whole kernels earlier when feasible,
    # while preserving dependency constraints and keeping at most one chain per kernel.
    node_to_chain: Dict[int, str | None] = {}
    for target, nodes in chain_to_nodes.items():
        for idx in nodes:
            node_to_chain[idx] = target
    for idx in idx_set:
        node_to_chain.setdefault(idx, None)

    def _kernel_chain_set(nodes: List[int]) -> Set[str]:
        # Collect chain targets present in this kernel.
        return {node_to_chain.get(n) for n in nodes if node_to_chain.get(n)}

    def _bounds_for(idx: int, max_kernel: int, ignore_nodes: Optional[Set[int]] = None) -> Tuple[int, int]:
        max_pred = 0
        for p in preds_map.get(idx, set()):
            if p not in idx_set:
                continue
            if ignore_nodes is not None and p in ignore_nodes:
                # internal edge; moving the whole kernel preserves this constraint
                continue
            g_p = new_assign.get(p, 0)
            w = edge_weights.get((p, idx), 0)
            max_pred = max(max_pred, g_p + w)
        min_succ = max_kernel
        for s in succs.get(idx, []):
            if s not in idx_set:
                continue
            if ignore_nodes is not None and s in ignore_nodes:
                # internal edge; moving the whole kernel preserves this constraint
                continue
            g_s = new_assign.get(s, max_kernel)
            w = edge_weights.get((idx, s), 0)
            min_succ = min(min_succ, g_s - w)
        if max_pred < 0:
            max_pred = 0
        return max_pred, min_succ

    def _kernel_bounds(nodes: List[int], max_kernel: int) -> Tuple[int, int]:
        node_set = set(nodes)
        min_k = 1
        max_k = max_kernel
        for idx in nodes:
            node_min, node_max = _bounds_for(idx, max_kernel, ignore_nodes=node_set)
            if node_min < 1:
                node_min = 1
            min_k = max(min_k, node_min)
            max_k = min(max_k, node_max)
        return min_k, max_k

    moved_any = True
    while moved_any:
        moved_any = False
        max_kernel = max(new_assign.values())
        kernels: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in new_assign.items():
            if gid == 0:
                continue
            kernels[gid].append(idx)
        for gid in sorted(kernels.keys()):
            nodes_in_gid = sorted(kernels.get(gid, []))
            if not nodes_in_gid:
                continue
            chain_set = _kernel_chain_set(nodes_in_gid)
            min_k, max_k = _kernel_bounds(nodes_in_gid, max_kernel)
            if min_k > max_k:
                continue
            if gid <= min_k:
                continue
            target = None
            for k in range(min_k, gid):
                nodes_k = sorted(kernels.get(k, []))
                chain_k = _kernel_chain_set(nodes_k)
                # Simple rule:
                # - non-chain kernel can merge into any target
                # - chain kernel only merges into target with no chain or same chain
                if not chain_set:
                    target = k
                    break
                if not chain_k or chain_k == chain_set:
                    target = k
                    break
            if target is None:
                continue
            for idx in nodes_in_gid:
                new_assign[idx] = target
            # Update in-memory kernel buckets so subsequent merges in this pass
            # see the new chain occupancy of the target kernel.
            kernels[target].extend(nodes_in_gid)
            kernels[gid] = []
            moved_any = True

    # '''
    # Compress kernel ids to remove gaps and make them continuous (keep k0=0).
    gids = sorted({g for g in new_assign.values() if g > 0})
    gid_map = {g: i + 1 for i, g in enumerate(gids)}
    for idx in list(new_assign.keys()):
        if new_assign[idx] == 0:
            continue
        new_assign[idx] = gid_map[new_assign[idx]]

    # Fill any missing nodes from lp_assign (fallback)
    for idx in idx_set:
        if idx not in new_assign:
            new_assign[idx] = lp_assign.get(idx, 0)

    if stage3_log is not None:
        try:
            idx_to_instr = {entry.get("idx"): entry for entry in instr_list if entry.get("idx") is not None}
            chain_targets = [info.get("target") for info in chain_infos if info.get("target")]
            chain_targets_set = set(chain_targets)

            def _is_chain_idx(idx: int) -> bool:
                entry = idx_to_instr.get(idx, {})
                lhs = entry.get("lhs", "") or ""
                for target in chain_targets_set:
                    if lhs == target or lhs.startswith(f"{target}_"):
                        return True
                return False

            kernels: Dict[int, List[int]] = defaultdict(list)
            for idx, gid in new_assign.items():
                kernels[gid].append(idx)
            lines = ["[SyncPartition][Rebalance][opt2][Stage3] Logging kernel assignment:"]
            for gid in sorted(kernels.keys()):
                idxs = sorted(kernels[gid])
                if chain_targets_set:
                    chain_idxs = [i for i in idxs if _is_chain_idx(i)]
                    non_chain_idxs = [i for i in idxs if not _is_chain_idx(i)]
                    ordered = chain_idxs + non_chain_idxs
                else:
                    ordered = idxs
                lines.append(
                    f"[SyncPartition][Rebalance][opt2][Stage3] -- Kernel #{gid} -- ({len(ordered)} instructions)"
                )
                for idx in ordered:
                    entry = idx_to_instr.get(idx, {})
                    lhs = entry.get("lhs", "")
                    rhs = entry.get("rhs", "")
                    idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                    lines.append(f"[SyncPartition][Rebalance][opt2][Stage3]   [{idx_str}] {lhs} = {rhs}")
            with stage3_log.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            _log_assignment(
                new_assign,
                instr_list,
                prefix="[SyncPartition][Rebalance][opt2][Stage3]",
                log_path=stage3_log,
            )
    logger.info(
        f"[SyncPartition][opt2] done: kernels={max(new_assign.values()) + 1} "
        f"assigned={len(new_assign)}"
    )
    return new_assign


def _build_preds(succs: Dict[int, List[int]] | Dict[int, Set[int]]) -> Dict[int, Set[int]]:
    preds: Dict[int, Set[int]] = defaultdict(set)
    for u, vs in succs.items():
        for v in vs:
            preds[v].add(u)
    return preds


def _preds_of(node: int, succs: Dict[int, List[int]] | Dict[int, Set[int]]) -> Set[int]:
    preds: Set[int] = set()
    for u, vs in succs.items():
        if node in vs:
            preds.add(u)
    return preds


def _topo_sort(succs: Dict[int, List[int]] | Dict[int, Set[int]]) -> List[int]:
    nodes = set(succs.keys())
    for vs in succs.values():
        nodes.update(vs)
    indeg = {n: 0 for n in nodes}
    for u, vs in succs.items():
        for v in vs:
            indeg[v] = indeg.get(v, 0) + 1
            indeg.setdefault(u, indeg.get(u, 0))
    q = [n for n, d in indeg.items() if d == 0]
    order: List[int] = []
    while q:
        n = q.pop()
        order.append(n)
        for v in succs.get(n, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order


def _log_assignment(
    assign: Dict[int, int],
    instr_list: List[Dict[str, Any]],
    *,
    prefix: str,
    log_path: Path,
) -> None:
    try:
        idx_to_instr = {
            entry.get("idx"): entry for entry in instr_list if entry.get("idx") is not None
        }
        kernels: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in assign.items():
            kernels[gid].append(idx)
        lines = [f"{prefix} Logging kernel assignment:"]
        for gid in sorted(kernels.keys()):
            idxs = sorted(kernels[gid])
            lines.append(f"{prefix} -- Kernel #{gid} -- ({len(idxs)} instructions)")
            for idx in idxs:
                entry = idx_to_instr.get(idx, {})
                lhs = entry.get("lhs", "")
                rhs = entry.get("rhs", "")
                idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                lines.append(f"{prefix}   [{idx_str}] {lhs} = {rhs}")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except Exception:
        return
