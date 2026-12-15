"""
Helper utilities to prepare ILP solver inputs (instr_list, pdg_edges, sync nodes)
without modifying existing passes. Call build_ilp_inputs(...) with the list of
IRInstruction objects (the same ones used by fusion_pass/PDG) to obtain a dict
that can be serialized to JSON or fed directly to KernelFusionILPSolver.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import json
from pathlib import Path

from analysis.program_dependent_graph_with_sync import SyncAwarePDGBuilder
from utils.ir_types import IRInstruction, OpType


def _estimate_mem_cost(ins: IRInstruction, cfg: Optional[Dict[str, Any]]) -> float:
    """
    Approximate per-thread global-memory bytes touched by this instruction.
    Constants are intentionally simple:
      - Bitwise (default) : 4B load/store
      - Advance          : 4B (load current lane + carry-in)
      - MatchStar phase1/3 (block scans): 8B (two words: G/P)
      - MatchStar phase2 (device scan) : 4B
    """
    op = getattr(ins, "op_type", None)
    if op == OpType.MATCH_STAR:
        phase = getattr(ins, "matchstar_phase", "").upper()
        if phase == "PHASE2":
            return 4.0
        return 8.0
    detail = getattr(ins, "op_detail", "").upper()
    if "ADVANCE" in detail:
        return 4.0
    return 4.0


def _serialize_instruction(ins: IRInstruction, cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    op_type = getattr(ins, "op_type", None)
    op_name = getattr(op_type, "name", str(op_type)) if op_type is not None else ""
    entry = {
        "idx": getattr(ins, "idx", None),
        "original_idx": getattr(ins, "original_idx", getattr(ins, "idx", None)),
        "lhs": getattr(ins, "lhs", ""),
        "rhs": getattr(ins, "rhs", ""),
        "op": op_name,
        "op_detail": getattr(ins, "op_detail", ""),
        "defs": list(getattr(ins, "defs", [])),
        "uses": list(getattr(ins, "uses", [])),
        "mem_cost": getattr(ins, "mem_cost", _estimate_mem_cost(ins, cfg)),
    }
    for attr in ("kernel_group", "kernel_io", "matchstar_phase", "pre_sync_idx", "mem_cost"):
        if hasattr(ins, attr):
            entry[attr] = getattr(ins, attr)
    return entry


def build_ilp_inputs(
    instrs: List[IRInstruction],
    succs: Optional[Dict[int, Set[int]]] = None,
    preds: Optional[Dict[int, Set[int]]] = None,
    cfg_succs: Optional[Dict[int, Set[int]]] = None,
    sync_mode: str = "barrier",
    microbench_config: Optional[Dict[str, Any]] = None,
    live_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Returns a dict containing:
        - instr_list: serialized instruction info
        - pdg_edges: list of (u, v) dependency edges
        - succs/preds: adjacency dicts (with sets converted to sorted lists)
        - sync_nodes: sorted list of sync instruction idxs
    """
    builder = SyncAwarePDGBuilder(mode=sync_mode)
    if succs is None or preds is None:
        succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr = builder.build(instrs, cfg_succs)
    else:
        builder.build(instrs, cfg_succs)
        def_map = {}
        uses_by_idx = {}
        uses_by_var = {}
        topo_order = []

    pdg_edges = [(u, v) for u, outs in succs.items() for v in outs if u >= 0]
    instr_source = getattr(builder, "last_instrs", instrs)
    instr_list = [_serialize_instruction(ins, microbench_config) for ins in instr_source]
    dbg_builder = builder  # expose for external printing
    sync_nodes = sorted(builder.sync_nodes)
    idx_to_instr = {entry["idx"]: entry for entry in instr_list}

    spill_edges = []
    for u, v in pdg_edges:
        if u in idx_to_instr and v in idx_to_instr:
            cost = max(idx_to_instr[u].get("mem_cost", 1.0), idx_to_instr[v].get("mem_cost", 1.0))
            if cost <= 0:
                cost = 4.0
            spill_edges.append([u, v, cost])

    live_ranges = []
    if live_ctx and "live_ranges" in live_ctx:
        for var, (start, end) in live_ctx["live_ranges"].items():
            if start is None or end is None:
                continue
            live_ranges.append([start, end, 1])

    return {
        "instr_list": instr_list,
        "pdg_edges": pdg_edges,
        "succs": {u: sorted(list(outs)) for u, outs in succs.items()},
        "preds": {u: sorted(list(outs)) for u, outs in preds.items()},
        "def_map": def_map,
        "uses_by_idx": uses_by_idx,
        "sync_nodes": sync_nodes,
        "matchstar_barriers": builder.matchstar_barriers,
        "advance_barriers": builder.advance_barriers,
        "topo_order": topo_order,
        "spill_edges": spill_edges,
        "live_ranges": live_ranges,
        "dbg_builder": dbg_builder,
    }


def save_ilp_inputs(data: Dict[str, Any], path: Path = Path("configs/ilp_inputs.json")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


__all__ = ["build_ilp_inputs", "save_ilp_inputs"]
