"""
ILP_solver.py
================
Prototype ILP formulation for instruction-level kernel fusion/rescheduling,
matching the OmniBit optimization problem described in docs/OmniBit_optimization.tex.

Dependencies:
    pip install pulp

Inputs expected (to be provided when instantiating the solver class):
    - instr_list: List[Dict], each dict at least has an "idx" field (unique instruction id).
    - pdg_edges: List[Tuple[int, int]], all dependence edges (u -> v) that must respect order.
    - sync_nodes: Iterable[int], instruction indices representing explicit sync nodes.
    - advance_info: Dict[int, int], maps Advance instruction idx -> its pre-sync idx.
    - matchstar_phases: Dict[str, Tuple[int, int, int]], maps each MatchStar to phase indices.
    - reg_costs: Dict[int, float], per-instruction intrinsic register cost r_i^{op}.
    - live_ranges: Optional structure for future use (currently not fully integrated).
    - spill_edges: List[Tuple[int, int, float]], RAW edges with spill cost (bytes) if cross-kernel.
    - max_registers: float, per-kernel register budget R_max.
    - max_kernel_id: int, upper bound on kernel index (e.g., len(instr_list)).
    - cost_params: Tuple[float, float, float] = (alpha, beta, gamma).

Design rationale:
    We model the problem exactly as in OmniBit_optimization.tex:
    - y_{i,j} indicates instruction i assigned to kernel j.
    - g_i = sum_j j * y_{i,j}.
    - z_k indicates kernel boundary between consecutive instructions (optional, used to enforce g_{k+1} >= g_k).
    - delta_{uv} indicates whether RAW edge (u->v) crosses kernel boundary -> incurring spill cost.
    The objective minimizes ALU + memory + launch + spill costs, controlled by (alpha, beta, gamma).
    Constraints enforce PDG order, Advance/MatchStar barriers, sync separations, and a conservative register budget.

Usage example (pseudo-code):
    solver = KernelFusionILPSolver(
        instr_list=instrs,
        pdg_edges=pdg_edges,
        sync_nodes=sync_nodes,
        advance_info=advance_map,
        matchstar_phases=matchstar_info,
        reg_costs=reg_costs,
        live_ranges=None,
        spill_edges=spill_edges,
        max_registers=64,
        max_kernel_id=len(instrs),
        cost_params=(1.0, 1.0, 1.0),
    )
    status = solver.solve()
    assignment = solver.extract_assignment()
"""

import json
import subprocess
import sys
from pathlib import Path

import pulp
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Iterable, Optional

try:
    from microbench.alu_bench import ALUBenchmark
    from microbench.mem_bench import MemBenchmark
    from microbench.launch_bench import LaunchBenchmark
except ImportError:  # pragma: no cover
    ALUBenchmark = MemBenchmark = LaunchBenchmark = None


class KernelFusionILPSolver:
    def __init__(
        self,
        instr_list: List[Dict[str, Any]],
        pdg_edges: List[Tuple[int, int]],
        sync_nodes: Iterable[int],
        advance_info: Dict[int, int],
        matchstar_phases: Dict[str, Tuple[int, int, int]],
        reg_costs: Dict[int, float],
        live_ranges: Optional[Dict[str, Tuple[int, int]]],
        spill_edges: List[Tuple[int, int, float]],
        max_registers: float,
        max_kernel_id: int,
        cost_params: Tuple[float, float, float] | None = None,
        microbench_config_path: str | None = "results/microbench_config.json",
    ) -> None:
        self.instr_list = instr_list
        self.idx_list = [ins["idx"] for ins in instr_list]
        self.idx_to_instr = {ins["idx"]: ins for ins in instr_list}
        self.max_kernel_id = max_kernel_id
        cfg = None

        if cost_params is not None:
            self.alpha, self.beta, self.gamma = cost_params
        else:
            cfg = self._load_microbench_config(microbench_config_path)
            if not cfg:
                cfg = self._generate_microbench_config(microbench_config_path)
            if cfg:
                self.alpha = cfg.get("alpha", {}).get("unit", 1.0)
                self.beta = cfg.get("beta", {}).get("unit", 1.0)
                self.gamma = cfg.get("gamma", {}).get("unit", 1.0)
                print(
                    f"[ILP] Loaded cost params from {microbench_config_path}: "
                    f"alpha={self.alpha:.3e}, beta={self.beta:.3e}, gamma={self.gamma:.3e}"
                )
            else:
                self.alpha, self.beta, self.gamma = self._auto_calibrate_costs()

        self.pdg_edges = list(pdg_edges)
        self.sync_nodes = set(sync_nodes)
        self.advance_info = dict(advance_info)
        self.matchstar_phases = dict(matchstar_phases)

        self.microbench_config = cfg
        self.reg_costs = self._init_reg_costs(reg_costs, cfg)
        self.live_range_list = self._normalize_live_ranges(live_ranges)
        self.spill_edges = list(spill_edges)
        self.max_registers = max_registers

        print(
            "[ILP] Config summary:",
            f"alpha={self.alpha:.3e}, beta={self.beta:.3e}, gamma={self.gamma:.3e}, "
            f"R_max={self.max_registers}, instructions={len(self.idx_list)}",
        )
        self._build_problem()

    def _build_problem(self) -> None:
        """Constructs the ILP using pulp, following the formulation in OmniBit_optimization.tex."""
        prob = pulp.LpProblem("KernelFusionILP", pulp.LpMinimize)

        # 1) Variables y_{i,j}
        y = pulp.LpVariable.dicts(
            "y",
            (self.idx_list, range(self.max_kernel_id + 1)),
            lowBound=0,
            upBound=1,
            cat=pulp.LpBinary,
        )
        # 2) g_i = kernel id
        g = pulp.LpVariable.dicts(
            "g",
            self.idx_list,
            lowBound=0,
            upBound=self.max_kernel_id,
            cat=pulp.LpInteger,
        )
        # 3) z_k for consecutive boundaries
        ordered_idxs = sorted(self.idx_list)
        z = pulp.LpVariable.dicts(
            "z",
            ordered_idxs[:-1],
            lowBound=0,
            upBound=1,
            cat=pulp.LpBinary,
        )
        # 4) delta_{uv} for spill decision
        delta = pulp.LpVariable.dicts(
            "delta",
            [(u, v) for (u, v, _) in self.spill_edges],
            lowBound=0,
            upBound=1,
            cat=pulp.LpBinary,
        )

        # Constraint: each instruction in exactly one kernel
        for i in self.idx_list:
            prob += pulp.lpSum(y[i][j] for j in range(self.max_kernel_id + 1)) == 1

        # Define g(i) = sum_j j * y_{i,j}
        for i in self.idx_list:
            prob += g[i] == pulp.lpSum(j * y[i][j] for j in range(self.max_kernel_id + 1))

        # (C1) PDG precedence g(v) >= g(u)
        for u, v in self.pdg_edges:
            if u in g and v in g:
                prob += g[v] >= g[u]

        # (C2) Sync nodes: ensure successors appear in later kernels
        for s in self.sync_nodes:
            succs = self._get_successors(s)
            for v in succs:
                if v in g:
                    prob += g[v] >= g[s] + 1

        # (C3) Advance requires pre-sync (strict separation)
        for adv_idx, sync_idx in self.advance_info.items():
            if adv_idx in g and sync_idx in g:
                prob += g[adv_idx] >= g[sync_idx] + 1
                producers = self._get_producers(adv_idx)
                for p in producers:
                    if p in g:
                        prob += g[sync_idx] >= g[p]

        # (C4) MatchStar 3-phase constraints
        for _, phases in self.matchstar_phases.items():
            if len(phases) == 3:
                p1, p2, p3 = phases
                if p1 in g and p2 in g:
                    prob += g[p2] >= g[p1] + 1
                if p2 in g and p3 in g:
                    prob += g[p3] >= g[p2] + 1

        # (C5) Register budget per kernel; include live-set footprint if provided.
        live_costs = self._compute_live_costs(y)
        for j in range(self.max_kernel_id + 1):
            op_cost = pulp.lpSum(self.reg_costs.get(i, 0.0) * y[i][j] for i in self.idx_list)
            prob += op_cost + live_costs[j] <= self.max_registers

        # (Optional) order linking removed: rescheduling freedom comes only from PDG constraints.

        # delta_{uv} indicates cross-kernel RAW edge
        big_M = self.max_kernel_id
        for (u, v, _) in self.spill_edges:
            if u in g and v in g:
                prob += g[v] - g[u] <= big_M * delta[(u, v)]
                prob += g[u] - g[v] <= big_M * delta[(u, v)]

        # Objective components
        alu_cost = pulp.lpSum(
            self._alu_cost(i) * y[i][j]
            for i in self.idx_list
            for j in range(self.max_kernel_id + 1)
        )
        mem_cost = pulp.lpSum(
            self._mem_cost(i) * y[i][j]
            for i in self.idx_list
            for j in range(self.max_kernel_id + 1)
        )
        launch_cost = pulp.lpSum(
            self._sync_indicator(i) * y[i][j] * self.gamma
            for i in self.idx_list
            for j in range(self.max_kernel_id + 1)
        )
        spill_cost = pulp.lpSum(
            bytes_ * delta[(u, v)] * self.beta
            for (u, v, bytes_) in self.spill_edges
        )

        prob += self.alpha * alu_cost + self.beta * mem_cost + launch_cost + spill_cost

        self.prob = prob
        self.y = y
        self.g = g
        self.z = z
        self.delta = delta

    def solve(self, solver=None) -> str:
        result = self.prob.solve(solver)
        return pulp.LpStatus[result]

    def extract_assignment(self) -> Dict[int, int]:
        return {i: int(pulp.value(self.g[i])) for i in self.idx_list}

    def verify_assignment(self, assignment: Dict[int, int]) -> Tuple[bool, List[str]]:
        """
        Checks whether a user-provided idx->kernel mapping satisfies all ILP constraints.
        Returns (is_valid, violation_messages).
        """
        violations: List[str] = []
        missing = [idx for idx in self.idx_list if idx not in assignment]
        if missing:
            violations.append(f"Missing assignments for idx: {missing[:5]}")

        def kid(idx: int) -> Optional[int]:
            return assignment.get(idx)

        # PDG precedence
        for u, v in self.pdg_edges:
            gu, gv = kid(u), kid(v)
            if gu is None or gv is None:
                continue
            if gv < gu:
                violations.append(f"PDG violation: {u}->{v} ({gu}>{gv})")

        # Sync separation
        for s in self.sync_nodes:
            gs = kid(s)
            if gs is None:
                continue
            for succ in self._get_successors(s):
                gv = kid(succ)
                if gv is None:
                    continue
                if gv <= gs:
                    violations.append(f"Sync violation: {s}->{succ} ({gs}>={gv})")

        # Advance barriers
        for adv_idx, sync_idx in self.advance_info.items():
            ga = kid(adv_idx)
            gs = kid(sync_idx)
            if ga is None or gs is None:
                continue
            if ga <= gs:
                violations.append(f"Advance violation adv={adv_idx}, sync={sync_idx}")
            for prod in self._get_producers(adv_idx):
                gp = kid(prod)
                if gp is None:
                    continue
                if gs < gp:
                    violations.append(f"Advance sync {sync_idx} before producer {prod}")

        # MatchStar phases
        for phases in self.matchstar_phases.values():
            if len(phases) >= 2:
                g1, g2 = kid(phases[0]), kid(phases[1])
                if g1 is not None and g2 is not None and g2 <= g1:
                    violations.append(f"MatchStar phase12 order: {phases[:2]}")
            if len(phases) >= 3:
                g2, g3 = kid(phases[1]), kid(phases[2])
                if g2 is not None and g3 is not None and g3 <= g2:
                    violations.append(f"MatchStar phase23 order: {phases[1:3]}")

        # Register budget
        kernel_regs = defaultdict(float)
        for idx, k in assignment.items():
            kernel_regs[k] += self.reg_costs.get(idx, 0.0)
        if self.live_range_list:
            for start, end, weight in self.live_range_list:
                involved = {
                    assignment[idx]
                    for idx in self.idx_list
                    if start <= idx <= end and idx in assignment
                }
                for k in involved:
                    kernel_regs[k] += weight
        for k, total in kernel_regs.items():
            if total > self.max_registers + 1e-6:
                violations.append(f"Register budget exceeded in kernel {k}: {total:.2f}")

        return (len(violations) == 0, violations)

    # Helper methods to derive PDG successors/producers
    def _get_successors(self, idx: int) -> List[int]:
        return [v for (u, v) in self.pdg_edges if u == idx]

    def _get_producers(self, idx: int) -> List[int]:
        return [u for (u, v) in self.pdg_edges if v == idx]

    def _alu_cost(self, idx: int) -> float:
        # Replace with real ALU cost model if available
        return self.reg_costs.get(idx, 1.0)

    def _mem_cost(self, idx: int) -> float:
        instr = self.idx_to_instr.get(idx, {})
        return instr.get("mem_cost", 0.0)

    def _sync_indicator(self, idx: int) -> int:
        return 1 if idx in self.sync_nodes else 0

    def _auto_calibrate_costs(self) -> Tuple[float, float, float]:
        if not (ALUBenchmark and MemBenchmark and LaunchBenchmark):
            print("[ILP] Microbench modules unavailable; using default cost params (1,1,1)")
            return 1.0, 1.0, 1.0
        print("[ILP] Running microbenchmarks to calibrate (alpha,beta,gamma)...")
        alpha, _ = ALUBenchmark().measure()
        beta, _ = MemBenchmark().measure()
        gamma, _ = LaunchBenchmark().measure()
        print(f"[ILP] alpha={alpha:.3e} s/op, beta={beta:.3e} s/byte, gamma={gamma:.3e} s/launch")
        return alpha, beta, gamma

    def _load_microbench_config(self, path: str | None) -> Optional[dict]:
        if path is None:
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"[ILP] microbench config {path} not found, falling back to auto calibration.")
            return None
        except json.JSONDecodeError as e:
            print(f"[ILP] Failed to parse {path}: {e}")
            return None

    def _generate_microbench_config(self, path: str | None) -> Optional[dict]:
        if path is None:
            return None
        script = Path(__file__).resolve().parents[1] / "microbench" / "microbench_config.py"
        if not script.exists():
            print(f"[ILP] microbench_config script not found at {script}")
            return None
        json_path = Path(path)
        csv_path = json_path.with_suffix(".csv")
        cmd = [
            sys.executable,
            str(script),
            "--json",
            str(json_path),
            "--csv",
            str(csv_path),
        ]
        try:
            print(f"[ILP] Generating microbench config via: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            return self._load_microbench_config(str(json_path))
        except subprocess.CalledProcessError as e:
            print(f"[ILP] Failed to run microbench_config: {e}")
            return None

    def _get_op_name(self, ins: Dict[str, Any]) -> str:
        if "op" in ins and ins["op"]:
            return str(ins["op"]).upper()
        op_type = ins.get("op_type")
        if isinstance(op_type, str):
            return op_type.upper()
        name = getattr(op_type, "name", None)
        if name:
            return name.upper()
        detail = ins.get("op_detail")
        if detail:
            return str(detail).upper()
        rhs = ins.get("rhs")
        if rhs and "MATCHSTAR" in rhs.upper():
            return "MATCH_STAR"
        if rhs and "ADVANCE" in rhs.upper():
            return "ADVANCE"
        return ""

    def _init_reg_costs(self, reg_costs: Dict[int, float], cfg: Optional[dict]) -> Dict[int, float]:
        if reg_costs:
            return dict(reg_costs)
        costs: Dict[int, float] = {}
        if not cfg:
            return costs
        bit_reg = cfg.get("bitwise", {}).get("regs") or 1.0
        adv_reg = cfg.get("advance_simple", {}).get("regs") or (
            bit_reg * cfg.get("advance_simple", {}).get("factor", 1.0)
        )
        blk_reg = cfg.get("block_scan", {}).get("regs") or (
            bit_reg * cfg.get("block_scan", {}).get("factor", 1.0)
        )
        dev_reg = cfg.get("device_scan", {}).get("regs") or (
            bit_reg * cfg.get("device_scan", {}).get("factor", 1.0)
        )
        phase1 = set()
        phase2 = set()
        phase3 = set()
        for phases in self.matchstar_phases.values():
            if len(phases) > 0:
                phase1.add(phases[0])
            if len(phases) > 1:
                phase2.add(phases[1])
            if len(phases) > 2:
                phase3.add(phases[2])
        for ins in self.instr_list:
            idx = ins["idx"]
            if idx in costs:
                continue
            if idx in phase2:
                costs[idx] = dev_reg
                continue
            if idx in phase1 or idx in phase3:
                costs[idx] = blk_reg
                continue
            op = self._get_op_name(ins)
            if op == "ADVANCE":
                costs[idx] = adv_reg
            elif op == "MATCH_STAR":
                costs[idx] = blk_reg
            else:
                costs[idx] = bit_reg
        return costs

    @staticmethod
    def _normalize_live_ranges(raw_ranges) -> List[Tuple[int, int, float]]:
        if not raw_ranges:
            return []
        result: List[Tuple[int, int, float]] = []
        iterable = raw_ranges.values() if isinstance(raw_ranges, dict) else raw_ranges
        for entry in iterable:
            if entry is None:
                continue
            if isinstance(entry, (list, tuple)):
                if len(entry) == 2:
                    start, end = entry
                    result.append((int(start), int(end), 1.0))
                elif len(entry) >= 3:
                    start, end, weight = entry[:3]
                    result.append((int(start), int(end), float(weight)))
            else:
                idx = int(entry)
                result.append((idx, idx, 1.0))
        return result

    def _compute_live_costs(self, y_vars) -> Dict[int, pulp.LpAffineExpression]:
        live_costs: Dict[int, pulp.LpAffineExpression] = {
            k: 0 for k in range(self.max_kernel_id + 1)
        }
        if not self.live_range_list:
            return live_costs
        for start_idx, end_idx, r_live in self.live_range_list:
            live_size = float(r_live)
            indices = [
                i for i in self.idx_list if start_idx <= i <= end_idx
            ]
            if not indices:
                continue
            for j in range(self.max_kernel_id + 1):
                live_costs[j] += live_size * pulp.lpSum(y_vars[i][j] for i in indices)
        return live_costs


if __name__ == "__main__":
    print(
        "This module defines KernelFusionILPSolver; "
        "instantiate with real PDG / cost data to solve the ILP problem."
    )

# --------------------------------------------------------------------------- #
# Simplified performance-aware solver
# --------------------------------------------------------------------------- #
from utils.logger import default_logger
from collections import defaultdict

class SimplePerfILPSolver:
    """
    A lightweight solver with fixed unit costs (no microbench dependency):
      - bitwise : 1
      - advance : 2
      - matchstar : 4
      - global_scan : 1.5
      - spilled global access : 50 per crossing
      - sync launch cost : 1 per kernel

    Kernel time = max(alu_time, mem_time); total objective = sum(kernel_time) + sum(sync_cost).
    Constraints:
      - PDG topo: g[v] >= g[u] for every edge (u,v)
      - Register heuristic: reuse fusion_pass-style estimate; if over budget, forbid co-locating.
    """

    COST_BIT = 1.0
    COST_ADV = 2.0
    COST_MS = 4.0
    COST_GSCAN = 1.5
    COST_SPILL = 50.0
    COST_SYNC = 1.0
    EST_REG_PER_TEMP = 1
    EST_REG_PER_INST = 0

    def __init__(
        self,
        data: Dict[str, Any],
        max_registers: int = 64,
        logger=None,
        enable_reg_constraint: bool = True,
    ) -> None:
        self.data = data
        self.max_registers = max_registers
        self.logger = logger or default_logger
        self.enable_reg_constraint = enable_reg_constraint

        self.instr_list = data.get("instr_list", [])
        self.edges = data.get("pdg_edges", [])
        self.sync_nodes = set(data.get("sync_nodes", []))
        self.matchstar_barriers = data.get("matchstar_barriers", {})
        self.advance_barriers = data.get("advance_barriers", {})
        self.def_map = data.get("def_map", {})
        self.uses_by_idx = data.get("uses_by_idx", {})
        self.preds = data.get("preds", {})
        self.succs = data.get("succs", {})
        self.live_ctx = data.get("live_ctx", {}) or {}
        self.live_in = self.live_ctx.get("live_in", {})
        self.live_out = self.live_ctx.get("live_out", {})

        self.idx_list = [ins.get("idx") for ins in self.instr_list if ins.get("idx") is not None]
        self.idx_to_ins = {ins.get("idx"): ins for ins in self.instr_list if ins.get("idx") is not None}

    def _cost_of(self, ins: Dict[str, Any]) -> float:
        op = (ins.get("op") or "").upper()
        detail = (ins.get("op_detail") or "").upper()
        if "GLOBAL_SCAN" in detail:
            return self.COST_GSCAN
        if "ADVANCE" in detail or op == "ADVANCE":
            return self.COST_ADV
        if "MATCH_STAR" in op or "MATCHSTAR" in detail:
            return self.COST_MS
        return self.COST_BIT

    def _reg_ok(self, kernel_instrs: List[int]) -> bool:
        est_live_set = set()
        for idx in kernel_instrs:
            est_live_set |= set(self.live_out.get(idx, set()))
        for idx in kernel_instrs:
            est_live_set |= set(self.live_in.get(idx, set()))
        est_regs = len(est_live_set) * self.EST_REG_PER_TEMP + (len(kernel_instrs)) * self.EST_REG_PER_INST
        return est_regs <= self.max_registers

    def solve(self, max_kernels: Optional[int] = None):
        prob = pulp.LpProblem("SimplePerfFusion", pulp.LpMinimize)

        max_gid = max_kernels if max_kernels is not None else len(self.idx_list)
        g = pulp.LpVariable.dicts("g", self.idx_list, lowBound=0, upBound=max_gid, cat="Integer")
        y = {i: {k: pulp.LpVariable(f"y_{i}_{k}", 0, 1, cat="Binary") for k in range(max_gid + 1)} for i in self.idx_list}

        # -------------------------------
        # 拓扑约束：g[v] >= g[u] 保证依赖顺序
        # -------------------------------
        for u, v in self.edges:
            if u in g and v in g:
                prob += g[v] >= g[u]

        # -------------------------------
        # SYNC 节点不独立成 kernel：与邻居同组（优先前驱，其次后继）
        # -------------------------------
        for sn in self.sync_nodes:
            bind_target = None
            for p in sorted(self.preds.get(sn, [])):
                if p in g:
                    bind_target = p
                    break
            if bind_target is None:
                for s in sorted(self.succs.get(sn, [])):
                    if s in g:
                        bind_target = s
                        break
            if bind_target is not None and sn in g and bind_target in g:
                prob += g[sn] == g[bind_target]

        # -------------------------------
        # 连接 g 和 y：
        #   y[i,k] ∈ {0,1} 且 Σ_k y[i,k]=1，表示指令 i 选择唯一的 kernel k
        #   大M法约束 g[i] 与 y[i,k] 对齐：当 y[i,k]=1 时 g[i] 被“夹”在 k ± M*(1-y[i,k]) 之间
        # -------------------------------
        for i in self.idx_list:
            prob += pulp.lpSum(y[i][k] for k in range(max_gid + 1)) == 1
            for k in range(max_gid + 1):
                prob += g[i] >= k - (1 - y[i][k]) * max_gid
                prob += g[i] <= k + (1 - y[i][k]) * max_gid

        # register constraint: choose between union-like (greedy-style) or sum model
        if self.enable_reg_constraint:
            if getattr(self, "use_union_reg", True):
                # Union-approx register model:
                #   reg_cap[k]  : reg pressure upper bound for kernel k
                #   y[i,k]      : 1 if instruction i is placed in kernel k
                #   live_sz(i)  : |live_in(i) ∪ live_out(i)|  (constant per instr)
                # Constraints:
                #   reg_cap[k] >= live_sz(i) * y[i,k]   ∀i
                #   reg_cap[k] <= max_registers
                # Rationale: reg_cap[k] is forced to be at least the maximum live_sz
                # among instructions assigned to kernel k (linear max approximation).
                reg_cap = {k: pulp.LpVariable(f"reg_cap_{k}", lowBound=0) for k in range(max_gid + 1)}
                for k in range(max_gid + 1):
                    for i in self.idx_list:
                        live_sz = len(set(self.live_in.get(i, set())) | set(self.live_out.get(i, set())))
                        prob += reg_cap[k] >= live_sz * y[i][k]
                    prob += reg_cap[k] <= self.max_registers
            else:
                # Sum model (stricter):
                #   reg_use = Σ_i live_sz(i) * y[i,k]  ≤ max_registers
                # This accumulates live sizes linearly and may over-split.
                for k in range(max_gid + 1):
                    reg_use = pulp.lpSum(
                        len(set(self.live_in.get(i, set())) | set(self.live_out.get(i, set())))
                        * y[i][k]
                        for i in self.idx_list
                    )
                    prob += reg_use <= self.max_registers

        # -------------------------------
        # kernel 成本：
        #   kernel_alu[k] = Σ cost(i)*y[i,k]
        #   kernel_mem 预留（下界 0），kernel_time >= max(alu, mem)
        # -------------------------------
        kernel_alu = {k: pulp.LpVariable(f"alu_{k}", lowBound=0) for k in range(max_gid + 1)}
        # 保留 mem/time 变量以保持接口一致，但溢出成本改为统一 total_spill（避免表达式相乘）
        kernel_mem = {k: pulp.LpVariable(f"mem_{k}", lowBound=0) for k in range(max_gid + 1)}
        kernel_time = {k: pulp.LpVariable(f"time_{k}", lowBound=0) for k in range(max_gid + 1)}

        for k in range(max_gid + 1):
            prob += kernel_alu[k] == pulp.lpSum(self._cost_of(self.idx_to_ins[i]) * y[i][k] for i in self.idx_list)

        # -------------------------------
        # spill 线性化：
        #   |g[v]-g[u]| <= M * delta_uv
        #   total_spill = Σ delta_uv * COST_SPILL
        # -------------------------------
        delta = {}
        M = max_gid if max_gid > 0 else 1
        for (u, v) in self.edges:
            if u in g and v in g:
                var = pulp.LpVariable(f"delta_{u}_{v}", 0, 1, cat="Binary")
                delta[(u, v)] = var
                prob += g[v] - g[u] <= M * var
                prob += g[u] - g[v] <= M * var

        # 为保持 kernel_mem/kernal_time 接口，设 mem[k] 下界为 0
        for k in range(max_gid + 1):
            prob += kernel_mem[k] >= 0

        for k in range(max_gid + 1):
            prob += kernel_time[k] >= kernel_alu[k]
            prob += kernel_time[k] >= kernel_mem[k]

        # 统一溢出成本（跨kernel的delta_uv）避免乘法
        total_spill = pulp.lpSum(self.COST_SPILL * delt for delt in delta.values())

        # 同步成本：若 kernel k 内包含 sync 节点，则付出 COST_SYNC
        total_sync = pulp.lpSum(self.COST_SYNC * pulp.lpSum(y[i][k] for i in self.sync_nodes) for k in range(max_gid + 1))

        # 目标：Σ kernel_time + Σ sync + Σ spill
        total_time = (
            pulp.lpSum(kernel_time[k] for k in range(max_gid + 1))
            + total_sync
            + total_spill
        )
        prob += total_time

        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        raw_assignment = {i: int(pulp.value(g[i])) for i in self.idx_list}

        # Normalize kernel ids to be dense 0..m-1 for readability
        unique_gids = sorted(set(raw_assignment.values()))
        gid_remap = {old: new for new, old in enumerate(unique_gids)}
        assignment = {i: gid_remap.get(gid, gid) for i, gid in raw_assignment.items()}

        # Pretty-print the grouped assignment, similar to fused_scheduler.print_kernels
        grouped: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in assignment.items():
            grouped[gid].append(idx)
        for gid in sorted(grouped.keys()):
            ids = sorted(grouped[gid])
            self.logger.info(f"-- ILP Kernel #{gid} -- ({len(ids)} instructions)")
            for idx in ids:
                ins = self.idx_to_ins.get(idx, {})
                lhs = ins.get("lhs", "")
                rhs = ins.get("rhs", "")
                self.logger.info(f"  [{idx:04d}] {lhs} = {rhs}")

        return assignment, pulp.value(total_time)

    # ------------------------------------------------------------------ #
    # Assignment verification
    # ------------------------------------------------------------------ #
    def verify_assignment(self, assignment: Dict[int, int]) -> Tuple[bool, List[str]]:
        """
        Check whether a given idx->kernel assignment satisfies:
          - topo constraints g[v] >= g[u] for all PDG edges
          - register heuristic within max_registers (skipped if enable_reg_constraint=False)
          - kernel ids are non-negative integers
        """
        issues: List[str] = []
        # 支持用 original_idx 或新 idx 提供的 assignment；
        # 缺失的虚拟节点（sync/scan/barrier）映射到其对应的原始 idx 所在的 kernel
        idx_map: Dict[int, int] = {}
        # 建立 original_idx -> new_idx 的反向映射
        orig_to_new: Dict[int, int] = {}
        for ins in self.instr_list:
            nidx = ins.get("idx")
            oidx = ins.get("original_idx", nidx)
            if nidx is None:
                continue
            orig_to_new.setdefault(oidx, nidx)
        for ins in self.instr_list:
            nidx = ins.get("idx")
            oidx = ins.get("original_idx", nidx)
            if nidx is None:
                continue
            # 优先使用 original_idx 的分配，避免虚拟节点 idx 与真实 idx 冲突导致误映射
            if oidx in assignment:
                idx_map[nidx] = assignment[oidx]
            elif nidx in assignment:
                idx_map[nidx] = assignment[nidx]
            else:
                # 填充虚拟节点：如果 original_idx 已分配，则沿用该 kernel
                if oidx is not None and oidx in assignment:
                    idx_map[nidx] = assignment[oidx]

        # 调试：查看特定原始指令（例如 145）在传入 assignment 与映射后的 gid
        debug_oidx = 145
        if self.logger:
            raw_gid = assignment.get(debug_oidx, None)
            mapped_nidx = orig_to_new.get(debug_oidx, debug_oidx)
            mapped_gid = idx_map.get(mapped_nidx, None)
            self.logger.info(
                f"[Verify] orig_idx={debug_oidx} raw_gid={raw_gid} "
                f"mapped_idx={mapped_nidx} mapped_gid={mapped_gid}"
            )

        # 对于 SYNC 节点，强制与相邻（优先前驱，其次后继）在同一 kernel，避免被单独分配新 kernel
        for sn in self.sync_nodes:
            ins = self.idx_to_ins.get(sn, {})
            op_name = (ins.get("op_detail") or ins.get("op") or "").upper()
            if "SYNC" not in op_name:
                continue
            cur_gid = idx_map.get(sn)
            neighbor_gid = None
            for p in sorted(self.preds.get(sn, [])):
                if p in idx_map:
                    neighbor_gid = idx_map[p]
                    break
            if neighbor_gid is None:
                for s in sorted(self.succs.get(sn, [])):
                    if s in idx_map:
                        neighbor_gid = idx_map[s]
                        break
            if neighbor_gid is not None and (cur_gid is None or cur_gid != neighbor_gid):
                idx_map[sn] = neighbor_gid

        # Basic checks
        for idx, gid in idx_map.items():
            if gid is None or gid < 0:
                issues.append(f"Invalid kernel id for instr {idx}: {gid}")

        # Topological order
        for u, v in self.edges:
            if u in idx_map and v in idx_map:
                if idx_map[v] < idx_map[u]:
                    issues.append(f"Topo violation: edge ({u}->{v}) with g[v]={idx_map[v]} < g[u]={idx_map[u]}")

        # Register heuristic per kernel
        kernel_to_instrs: Dict[int, List[int]] = defaultdict(list)
        for idx, gid in idx_map.items():
            if gid is None or gid < 0:
                continue
            kernel_to_instrs[gid].append(idx)

        for gid, instrs in kernel_to_instrs.items():
            if self.enable_reg_constraint:
                live_union = set()
                for i in instrs:
                    live_union |= set(self.live_in.get(i, set()))
                    live_union |= set(self.live_out.get(i, set()))
                est_regs = len(live_union) * self.EST_REG_PER_TEMP + len(instrs) * self.EST_REG_PER_INST
                if est_regs > self.max_registers:
                    issues.append(
                        f"Register budget exceeded in kernel {gid}: est_regs={est_regs} > {self.max_registers}"
                    )

        ok = len(issues) == 0

        # Dump the remapped assignment (including virtual nodes) for inspection, with preds/succs
        try:
            dump_path = Path("logs/ilp_assignment_mapped.log")
            lines = []
            lines.append(f"total nodes={len(idx_map)} (mapped assignment with preds/succs)")
            for i in sorted(idx_map.keys()):
                ins = self.idx_to_ins.get(i, {})
                lhs = ins.get("lhs", "")
                op = ins.get("op_detail", "") or ins.get("op", "")
                gid = idx_map[i]
                preds = sorted(self.preds.get(i, [])) if hasattr(self, "preds") else []
                succs = sorted(self.succs.get(i, [])) if hasattr(self, "succs") else []
                lines.append(f"{i}({lhs},{op}), gid={gid}, orig={ins.get('original_idx', i)}")
                lines.append(
                    "  preds : "
                    + ", ".join(
                        f"{p}({self.idx_to_ins.get(p, {}).get('lhs','')}, {self.idx_to_ins.get(p, {}).get('rhs','')})"
                        for p in preds
                    )
                )
                lines.append(
                    "  succs : "
                    + ", ".join(
                        f"{s}({self.idx_to_ins.get(s, {}).get('lhs','')}, {self.idx_to_ins.get(s, {}).get('rhs','')})"
                        for s in succs
                    )
                )
            dump_path.parent.mkdir(parents=True, exist_ok=True)
            dump_path.write_text("\n".join(lines), encoding="utf-8")
            if self.logger:
                self.logger.info(f"[SimpleILP] Mapped assignment dumped to {dump_path}")
        except Exception as exc:
            if self.logger:
                self.logger.warn(f"Failed to dump mapped assignment: {exc}")

        return ok, issues
