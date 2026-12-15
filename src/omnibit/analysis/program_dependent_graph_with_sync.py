"""
Extended PDG builder that can either tag sync nodes or insert explicit barrier nodes.
"""
from __future__ import annotations

from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict
from pathlib import Path

from .program_dependent_graph import PDGBuilder
from utils.ir_types import IRInstruction, OpType
from utils.logger import default_logger


class SyncAwarePDGBuilder(PDGBuilder):
    """
    mode="tag": only mark sync node indices (MatchStar/Advance) for downstream use.
    mode="barrier": insert virtual barrier instructions after MatchStar nodes
                    so PDG explicitly contains barrier nodes connected via dependences.
    """

    def __init__(self, logger=None, mode: str = "tag"):
        super().__init__(logger=logger or default_logger)
        assert mode in ("tag", "barrier"), "mode must be 'tag' or 'barrier'"
        self.mode = mode
        self.sync_nodes: Set[int] = set()
        self.matchstar_offset = 10**6
        self.advance_offset = 2 * 10**6
        # map ms_idx -> (pre_sync, global_scan, post_sync)
        self.matchstar_barriers: Dict[int, Tuple[int, int, int]] = {}
        self.advance_barriers: Dict[int, int] = {}

    def build(
        self,
        instrs: List[IRInstruction],
        cfg_succs: Dict[int, Set[int]] = None,
    ):
        original_instrs = instrs
        if self.mode == "barrier":
            instrs = self._insert_barrier_instructions(instrs)
        # Renumber to contiguous idx to satisfy PDGBuilder assumption
        old_to_new: Dict[int, int] = {}
        for new_idx, ins in enumerate(instrs):
            old_idx = getattr(ins, "idx", new_idx)
            setattr(ins, "original_idx", old_idx)
            ins.idx = new_idx
            old_to_new[old_idx] = new_idx
        # stash the working instr list (after insertion/renumber) for downstream use
        self.last_instrs = instrs

        # remap barrier dictionaries to new indices
        if self.mode == "barrier":
            ms_remap: Dict[int, Tuple[int, int, int]] = {}
            for ms_old, triple in self.matchstar_barriers.items():
                if not isinstance(triple, tuple) or len(triple) != 3:
                    continue
                pre_old, scan_old, post_old = triple
                if (
                    ms_old in old_to_new
                    and pre_old in old_to_new
                    and scan_old in old_to_new
                    and post_old in old_to_new
                ):
                    ms_remap[old_to_new[ms_old]] = (
                        old_to_new[pre_old],
                        old_to_new[scan_old],
                        old_to_new[post_old],
                    )
            self.matchstar_barriers = ms_remap

            adv_remap: Dict[int, int] = {}
            for adv_old, bar_old in self.advance_barriers.items():
                if adv_old in old_to_new and bar_old in old_to_new:
                    adv_remap[old_to_new[adv_old]] = old_to_new[bar_old]
            self.advance_barriers = adv_remap

        result = super().build(instrs, cfg_succs)

        # Extract sync nodes from original instructions (tag mode)
        self._extract_sync_nodes(original_instrs, old_to_new)
        # Link barriers only if all virtual nodes exist
        if self.mode == "barrier":
            self._link_barriers_safe()
        return result

    def _insert_barrier_instructions(self, instrs: List[IRInstruction]) -> List[IRInstruction]:
        new_instrs: List[IRInstruction] = []
        for ins in instrs:
            op = getattr(ins, "op_type", None)
            detail = getattr(ins, "op_detail", "")
            rhs = getattr(ins, "rhs", "")
            if op == OpType.ADVANCE:
                barrier_idx = ins.idx + self.advance_offset
                barrier = IRInstruction(lhs=f"adv_barrier_{ins.idx}", rhs="", idx=barrier_idx)
                barrier.op_type = OpType.BRANCH
                barrier.op_detail = "ADV_BARRIER"
                self.advance_barriers[ins.idx] = barrier_idx
                new_instrs.append(barrier)
                new_instrs.append(ins)
                continue
            if op == OpType.MATCH_STAR or "MATCHSTAR" in detail.upper() or "MATCHSTAR" in rhs.upper():
                # insert pre-sync, global-scan placeholder, post-sync
                pre_idx = ins.idx + self.matchstar_offset
                scan_idx = ins.idx + self.matchstar_offset + 1
                post_idx = ins.idx + self.matchstar_offset + 2

                pre_sync = IRInstruction(lhs=f"ms_sync_{ins.idx}_pre", rhs="", idx=pre_idx)
                pre_sync.op_type = OpType.BRANCH
                pre_sync.op_detail = "SYNC"

                scan = IRInstruction(lhs=f"ms_global_scan_{ins.idx}", rhs="", idx=scan_idx)
                scan.op_type = OpType.BRANCH
                scan.op_detail = "GLOBAL_SCAN"

                post_sync = IRInstruction(lhs=f"ms_sync_{ins.idx}_post", rhs="", idx=post_idx)
                post_sync.op_type = OpType.BRANCH
                post_sync.op_detail = "SYNC"

                self.matchstar_barriers[ins.idx] = (pre_idx, scan_idx, post_idx)
                # order: pre_sync -> ins(MatchStar) -> scan -> post_sync
                new_instrs.extend([pre_sync, ins, scan, post_sync])
                continue
            new_instrs.append(ins)
        return new_instrs

    def _extract_sync_nodes(self, instrs: List[IRInstruction], mapping: Optional[Dict[int, int]] = None) -> None:
        syncs: Set[int] = set()
        for ins in instrs:
            op = getattr(ins, "op_type", None)
            detail = getattr(ins, "op_detail", "")
            rhs = getattr(ins, "rhs", "")
            if op == OpType.MATCH_STAR or "MATCHSTAR" in detail.upper() or "MATCHSTAR" in rhs.upper():
                syncs.add(ins.idx)
            elif op == OpType.ADVANCE and "MatchStar" in rhs:
                syncs.add(ins.idx)
        if mapping:
            self.sync_nodes = {mapping.get(idx, idx) for idx in syncs}
        else:
            self.sync_nodes = syncs

    def _link_barriers_safe(self) -> None:
        # After super().build, nodes exist; link producer -> barrier -> consumer if needed
        for ms_idx, triple in self.matchstar_barriers.items():
            if ms_idx not in self.nodes:
                continue
            if not isinstance(triple, tuple) or len(triple) != 3:
                continue
            pre_idx, scan_idx, post_idx = triple
            if pre_idx not in self.nodes or scan_idx not in self.nodes or post_idx not in self.nodes:
                continue

            ms_node = self.nodes.get(ms_idx)
            pre_node = self.nodes.get(pre_idx)
            scan_node = self.nodes.get(scan_idx)
            post_node = self.nodes.get(post_idx)
            if not (ms_node and pre_node and scan_node and post_node):
                continue

            # Redirect preds(ms) -> pre_sync
            for u in list(ms_node.preds):
                ms_node.preds.discard(u)
                self.preds[ms_idx].discard(u)
                pre_node.preds.add(u)
                self.preds[pre_idx].add(u)
                if u in self.nodes:
                    self.nodes[u].succs.discard(ms_idx)
                    self.nodes[u].succs.add(pre_idx)
                if u in self.succs:
                    self.succs[u].discard(ms_idx)
                    self.succs[u].add(pre_idx)

            # pre_sync -> ms
            pre_node.succs.add(ms_idx)
            ms_node.preds.add(pre_idx)
            self.succs[pre_idx].add(ms_idx)
            self.preds[ms_idx].add(pre_idx)

            # ms -> scan
            ms_node.succs.add(scan_idx)
            scan_node.preds.add(ms_idx)
            self.succs[ms_idx].add(scan_idx)
            self.preds[scan_idx].add(ms_idx)

            # scan -> post_sync
            scan_node.succs.add(post_idx)
            post_node.preds.add(scan_idx)
            self.succs[scan_idx].add(post_idx)
            self.preds[post_idx].add(scan_idx)

            # Redirect original ms succs -> post_sync
            succs = list(ms_node.succs)
            for v in succs:
                if v in (scan_idx, post_idx):
                    continue
                ms_node.succs.discard(v)
                self.succs[ms_idx].discard(v)
                post_node.succs.add(v)
                self.succs[post_idx].add(v)
                if v in self.preds:
                    self.preds[v].discard(ms_idx)
                    self.preds[v].add(post_idx)

        for adv_idx, barrier_idx in self.advance_barriers.items():
            if adv_idx not in self.nodes or barrier_idx not in self.nodes:
                continue
            barrier_node = self.nodes[barrier_idx]
            adv_node = self.nodes[adv_idx]
            preds = list(adv_node.preds)
            for u in preds:
                if u == barrier_idx:
                    continue
                adv_node.preds.discard(u)
                self.preds[adv_idx].discard(u)
                barrier_node.preds.add(u)
                self.preds[barrier_idx].add(u)
                if u in self.nodes:
                    self.nodes[u].succs.discard(adv_idx)
                    self.nodes[u].succs.add(barrier_idx)
                if u in self.succs:
                    self.succs[u].discard(adv_idx)
                    self.succs[u].add(barrier_idx)
            barrier_node.succs.add(adv_idx)
            adv_node.preds.add(barrier_idx)
            self.succs[barrier_idx].add(adv_idx)
            self.preds[adv_idx].add(barrier_idx)

    # Simple PDG printer for debugging sync/global_scan nodes
    def print_pdg(self, max_nodes: int = 200) -> None:
        """Pretty-print PDG with preds/succs per node; full dump to logs/pdg_sync_dump.log."""
        nodes_sorted = [i for i in sorted(self.nodes.keys()) if i >= 0]
        self.logger.info(f"[PDG] total nodes={len(nodes_sorted)} (showing up to {max_nodes})")

        def _fmt(idx: int) -> str:
            nd = self.nodes.get(idx)
            instr = getattr(nd, "instr", None)
            op = getattr(instr, "op_detail", "") or getattr(instr, "op_type", "")
            lhs = getattr(instr, "lhs", "")
            rhs = getattr(instr, "rhs", "")
            core = f"{idx}({lhs},{op})"
            if rhs:
                core += f" = {rhs}"
            return core

        for idx in nodes_sorted[:max_nodes]:
            preds = sorted(list(self.preds.get(idx, [])))
            succs = sorted(list(self.succs.get(idx, [])))
            self.logger.info(f"{_fmt(idx)}")
            self.logger.info(f"  preds : {', '.join(_fmt(p) for p in preds)}")
            self.logger.info(f"  succs : {', '.join(_fmt(s) for s in succs)}")

        # full dump to file
        try:
            lines = [f"total nodes={len(nodes_sorted)} (full dump)"]
            for idx in nodes_sorted:
                preds = sorted(list(self.preds.get(idx, [])))
                succs = sorted(list(self.succs.get(idx, [])))
                lines.append(_fmt(idx))
                lines.append("  preds : " + ", ".join(_fmt(p) for p in preds))
                lines.append("  succs : " + ", ".join(_fmt(s) for s in succs))
            log_path = Path("logs/pdg_sync_dump.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("\n".join(lines), encoding="utf-8")
        except Exception:
            pass


class SyncEdgePDGBuilder:
    """
    Build a PDG whose edges represent sync constraints and data dependences.

    Nodes are original instructions only.
    Edges are added for:
      - data edges (weight 0)
      - sync edges (weight 1)
        * Advance: sync edge from its inputs -> Advance
        * MatchStar: sync edges from MatchStar -> its original succs
    """

    def __init__(self, logger=None) -> None:
        self.logger = logger or default_logger
        self.last_instrs: List[IRInstruction] = []
        self.edge_weights: Dict[Tuple[int, int], int] = {}
        self.preds: Dict[int, Set[int]] = defaultdict(set)
        self.succs: Dict[int, Set[int]] = defaultdict(set)

    def build(
        self,
        instrs: List[IRInstruction],
        cfg_succs: Dict[int, Set[int]] = None,
    ):
        # Build base PDG to obtain data preds/succs (used only to locate latest input / succ list).
        base = PDGBuilder(logger=self.logger)
        base_succs, base_preds, def_map, uses_by_idx, uses_by_var, topo_order, csr = base.build(
            instrs, cfg_succs
        )

        # Nodes are original instructions only.
        nodes: Dict[int, IRInstruction] = {ins.idx: ins for ins in instrs}

        # Build combined edges: data edges (weight 0) + sync edges (weight 1)
        succs: Dict[int, Set[int]] = defaultdict(set)
        preds: Dict[int, Set[int]] = defaultdict(set)

        def add_edge(u: int, v: int, w: int) -> None:
            succs[u].add(v)
            preds[v].add(u)
            prev = self.edge_weights.get((u, v), 0)
            self.edge_weights[(u, v)] = max(prev, w)

        # data edges: keep PDG deps but mark as weight 0
        for u, vs in base_succs.items():
            for v in vs:
                if u >= 0 and v >= 0:
                    add_edge(u, v, 0)

        for ins in instrs:
            op = getattr(ins, "op_type", None)
            detail = getattr(ins, "op_detail", "")
            rhs = getattr(ins, "rhs", "")
            import re
            adv_re = re.compile(r"\bpablo\.Advance\s*\(")
            ms_re = re.compile(r"\bpablo\.MatchStar\s*\(")
            is_advance = (
                op == OpType.ADVANCE
                or detail.upper() == "ADVANCE"
                or adv_re.search(rhs or "") is not None
            )
            is_matchstar = (
                op == OpType.MATCH_STAR
                or "MATCHSTAR" in detail.upper()
                or ms_re.search(rhs or "") is not None
            )
            if is_advance:
                latest_pred = max((p for p in base_preds.get(ins.idx, []) if p >= 0), default=None)
                if latest_pred is not None:
                    add_edge(latest_pred, ins.idx, 1)
                continue

            if is_matchstar:
                # sync edges from MatchStar to *real* consumers of its output
                lhs = getattr(ins, "lhs", None)
                if lhs:
                    for s in uses_by_var.get(lhs, []):
                        if s >= 0:
                            add_edge(ins.idx, s, 1)
                continue

        # Topological order over combined edges
        all_nodes = set(nodes.keys()) | set(succs.keys()) | set(preds.keys())
        indeg = {n: len(preds.get(n, set())) for n in all_nodes}
        q = [n for n, d in indeg.items() if d == 0]
        topo: List[int] = []
        q.sort()
        while q:
            u = q.pop(0)
            topo.append(u)
            for v in succs.get(u, set()):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
                    q.sort()

        self.last_instrs = [nodes[n] for n in topo if n in nodes]
        # keep for print/debug
        self.preds = preds
        self.succs = succs
        return succs, preds, def_map, uses_by_idx, uses_by_var, topo, csr

    def print_pdg(self, max_nodes: int = 200) -> None:
        nodes = {ins.idx: ins for ins in self.last_instrs}
        topo = [ins.idx for ins in self.last_instrs]
        self.logger.info(f"[PDG] total nodes={len(topo)} (showing up to {max_nodes})")

        def _fmt(idx: int) -> str:
            ins = nodes.get(idx)
            if not ins:
                return f"{idx}()"
            op = getattr(ins, "op_detail", "") or getattr(ins, "op_type", "")
            lhs = getattr(ins, "lhs", "")
            rhs = getattr(ins, "rhs", "")
            core = f"{idx}({lhs},{op})"
            if rhs:
                core += f" = {rhs}"
            return core

        # full dump
        try:
            self.logger.info(f"[PDG] total nodes={len(topo)} (showing up to {max_nodes})")
            lines = [f"total nodes={len(topo)} (full dump)"]
            for idx in topo:
                preds = sorted(list(self.preds.get(idx, [])))
                succs = sorted(list(self.succs.get(idx, [])))
                lines.append(_fmt(idx))
                lines.append("  preds : " + ", ".join(_fmt(p) for p in preds))
                lines.append("  succs : " + ", ".join(_fmt(s) for s in succs))
            log_path = Path("logs/pdg_sync_dump.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("\n".join(lines), encoding="utf-8")
        except Exception:
            pass
