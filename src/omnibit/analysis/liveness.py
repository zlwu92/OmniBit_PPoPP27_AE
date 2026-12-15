# analysis/liveness.py
from typing import List, Dict, Tuple, Set
from collections import defaultdict
from utils.logger import default_logger
from analysis.control_flow_graph import CFGBuilder

class LivenessAnalyzer:
    """
    Liveness + Reaching-Definitions analyzer that *requires* CFG (instr-level)
    for dataflow. If caller doesn't provide cfg_succs, we auto-create a
    sequential CFG via CFGBuilder (safe default for straight-line IR).

    Public API:
      analyze(instrs, pdg_succs=None, cfg_succs=None)

    If cfg_succs provided, it will be used. Otherwise pdg_succs is ignored
    for liveness (PDG still useful elsewhere).
    """
    def __init__(self, logger=None):
        self.logger = logger or default_logger
        self.live_in: Dict[int, Set[str]] = {}
        self.live_out: Dict[int, Set[str]] = {}
        self.cfg_builder = CFGBuilder(logger=self.logger)

    # --- defs / uses ---
    def compute_defs_uses(self, instrs: List[object]) -> Tuple[Dict[str,int], Dict[int, Set[str]], Dict[str, List[int]]]:
        defs: Dict[str,int] = {}
        uses_by_idx: Dict[int, Set[str]] = defaultdict(set)
        uses_by_var: Dict[str, List[int]] = defaultdict(list)

        for i, ins in enumerate(instrs):
            idx = getattr(ins, "idx", i)
            ins.idx = idx
            ins_uses = getattr(ins, "uses", None)
            ins_defs = getattr(ins, "defs", None)
            if ins_uses is None:
                ins_uses = getattr(ins, "uses_tokens", [])
            if ins_defs is None:
                ins_defs = [ins.lhs] if getattr(ins, "lhs", None) else []

            for v in ins_uses:
                uses_by_idx[idx].add(v)
                uses_by_var[v].append(idx)
            for v in ins_defs:
                if v is not None:
                    defs[v] = idx

        return defs, dict(uses_by_idx), dict(uses_by_var)

    # --- live-ranges ---
    def compute_live_ranges(self, defs: Dict[str,int], uses_by_var: Dict[str, List[int]]):
        live_ranges: Dict[str, Tuple[int,int]] = {}
        for var, use_list in uses_by_var.items():
            start = defs.get(var, -1)
            end = max(use_list) if use_list else start
            live_ranges[var] = (start, end)
        for var, d in defs.items():
            if var not in live_ranges:
                live_ranges[var] = (d, d)
        return live_ranges

    # --- kill/gen ---
    def compute_kill_gen(self, instrs: List[object]):
        all_defs: Dict[str, List[int]] = defaultdict(list)
        for ins in instrs:
            idx = ins.idx
            defs = getattr(ins, "defs", None)
            if defs is None:
                defs = [ins.lhs] if getattr(ins, "lhs", None) else []
            for d in defs:
                all_defs[d].append(idx)

        kill: Dict[int, Set[Tuple[str,int]]] = defaultdict(set)
        gen: Dict[int, Set[Tuple[str,int]]] = defaultdict(set)
        for ins in instrs:
            idx = ins.idx
            defs = getattr(ins, "defs", None)
            if defs is None:
                defs = [ins.lhs] if getattr(ins, "lhs", None) else []
            for v in defs:
                gen[idx].add((v, idx))
                for other_idx in all_defs.get(v, []):
                    if other_idx != idx:
                        kill[idx].add((v, other_idx))
        return dict(kill), dict(gen), dict(all_defs)

    # --- reaching defs (forward) using cfg_succs ---
    def reaching_defs(self, instrs: List[object], kill: Dict[int, Set[Tuple[str,int]]],
                      gen: Dict[int, Set[Tuple[str,int]]], cfg_succs: Dict[int, Set[int]]):
        # build preds map
        preds_map: Dict[int, Set[int]] = defaultdict(set)
        for u, outs in cfg_succs.items():
            for v in outs:
                preds_map[v].add(u)

        rd_in: Dict[int, Set[Tuple[str,int]]] = {}
        rd_out: Dict[int, Set[Tuple[str,int]]] = {}
        for ins in instrs:
            rd_in[ins.idx] = set()
            rd_out[ins.idx] = set()

        changed = True
        while changed:
            changed = False
            for ins in instrs:
                idx = ins.idx
                prev_in = rd_in[idx].copy()
                prev_out = rd_out[idx].copy()

                new_in = set()
                for p in preds_map.get(idx, set()):
                    new_in |= rd_out.get(p, set())
                rd_in[idx] = new_in

                gen_set = gen.get(idx, set())
                kill_set = set(kill.get(idx, set()))
                rd_out[idx] = set(gen_set) | (rd_in[idx] - kill_set)

                if rd_in[idx] != prev_in or rd_out[idx] != prev_out:
                    changed = True

        return rd_in, rd_out

    # --- liveness (backward) using cfg_succs ---
    def compute_live_in_out(self, instrs: List[object], cfg_succs: Dict[int, Set[int]]):
        def_set: Dict[int, Set[str]] = {}
        use_set: Dict[int, Set[str]] = {}
        for ins in instrs:
            idx = ins.idx
            def_set[idx] = set(getattr(ins, "defs", []) or ([ins.lhs] if getattr(ins, "lhs", None) else []))
            use_set[idx] = set(getattr(ins, "uses", []) or getattr(ins, "uses_tokens", []))

        live_in: Dict[int, Set[str]] = {ins.idx: set() for ins in instrs}
        live_out: Dict[int, Set[str]] = {ins.idx: set() for ins in instrs}

        changed = True
        while changed:
            changed = False
            for ins in reversed(instrs):
                idx = ins.idx
                prev_in = live_in[idx].copy()
                prev_out = live_out[idx].copy()

                out_i = set()
                for s in cfg_succs.get(idx, set()):
                    out_i |= live_in.get(s, set())
                live_out[idx] = out_i

                live_in[idx] = use_set[idx] | (live_out[idx] - def_set[idx])

                if live_in[idx] != prev_in or live_out[idx] != prev_out:
                    changed = True

        return live_in, live_out, def_set, use_set

    # --- top-level analyze ---
    def analyze(self, instrs: List[object], pdg_succs: Dict[int, Set[int]] = None, cfg_succs: Dict[int, Set[int]] = None):
        """
        Run full pipeline. Prefer cfg_succs if provided; otherwise build sequential CFG.
        pdg_succs is accepted for compatibility but not used for liveness unless
        caller explicitly passes a cfg_succs that equals pdg_succs.
        """
        # ensure idx/defs/uses present
        for i, ins in enumerate(instrs):
            if not hasattr(ins, "idx"):
                ins.idx = i
            if not hasattr(ins, "defs") or not hasattr(ins, "uses"):
                inst_defs = getattr(ins, "defs", None)
                if inst_defs is None and getattr(ins, "lhs", None):
                    ins.defs = [ins.lhs]
                else:
                    ins.defs = inst_defs or []
                inst_uses = getattr(ins, "uses", None)
                ins.uses = inst_uses or []

        # 1) defs/uses
        defs, uses_by_idx, uses_by_var = self.compute_defs_uses(instrs)
        print("finished computing defs/uses")
        # 2) live ranges
        live_ranges = self.compute_live_ranges(defs, uses_by_var)
        print("finished computing live ranges")
        # 3) kill/gen
        kill_set, gen_set, all_defs = self.compute_kill_gen(instrs)
        print("finished computing kill/gen sets")
        # 4) build/validate CFG
        if cfg_succs is None:
            cfg_succs = self.cfg_builder.build_instr_level_cfg(instrs)
        print("finished building CFG succs")
        # 5) reaching defs (forward) using CFG
        # rd_in, rd_out = self.reaching_defs(instrs, kill_set, gen_set, cfg_succs)
        # print("finished computing reaching definitions")
        # 6) liveness (backward) using CFG
        live_in, live_out, def_set, use_set = self.compute_live_in_out(instrs, cfg_succs)
        print("finished computing liveness")

        self.live_in = live_in
        self.live_out = live_out

        return {
            "defs": defs,
            "uses_by_idx": uses_by_idx,
            "uses_by_var": uses_by_var,
            "live_ranges": live_ranges,
            "live_in": live_in,
            "live_out": live_out,
            "def_set": def_set,
            "use_set": use_set,
            "kill_set": kill_set,
            "gen_set": gen_set,
            # "rd_in": rd_in,
            # "rd_out": rd_out,
            "cfg_succs": cfg_succs,
        }


    def print_liveness(self, instrs: List[object]):
        print("\n====== Liveness Analysis ======")
        for ins in instrs:
            idx = ins.idx
            lhs = getattr(ins, "lhs", "")
            rhs = getattr(ins, "rhs", "")
            in_set = sorted(list(self.live_in.get(idx, set())))
            out_set = sorted(list(self.live_out.get(idx, set())))
            print(f"[{idx:04d}] {lhs} = {rhs}")
            print(f"    live-in : {in_set}")
            print(f"    live-out: {out_set}")
