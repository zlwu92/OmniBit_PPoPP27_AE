# schedulers/fused_scheduler.py
import re
from typing import List, Dict, Set, Tuple, Optional
from scheduler.base_scheduler import SchedulerBase
from passes.pass_manager import PassManager
from passes.fusion_pass import FusionPass
from analysis.program_dependent_graph import PDGBuilder
from analysis.liveness import LivenessAnalyzer
from utils.logger import default_logger
from scheduler.kernel_metrics import KernelMetricsReporter
from pathlib import Path

# Heuristics / Limits (可调)
MAX_OPS_PER_KERNEL = 64           # 不要产生超大 megakernel（经验值）
MAX_EST_REGS_PER_THREAD = 64      # 保守估计寄存器预算（每线程）
EST_REG_PER_TEMP = 1              # 每个 live temporary 估算占 1 register（非常保守）
EST_REG_PER_INST = 0              # 除 temporaries 外，每条指令的固定额外寄存器（可保持 0 或小量）
_BASIS_RE = re.compile(r"\bbasis(\d+)\b")


class KernelGroup(list):
    def __init__(self, iterable=(), global_vars: Optional[List[str]] = None):
        super().__init__(iterable)
        self.global_vars = global_vars or []


class FusedScheduler(SchedulerBase):
    """
    Scheduler that:
      - builds PDG and liveness info (stored in context)
      - runs a conservative FusionPass (fuses by advance barrier)
      - groups instructions by assigned kernel_group attribute
        * barrier (Advance / MatchStar)
        * flow-dependence (all dependences must be within same kernel)
        * anti-dependence / WAW (avoid overwriting live temps)
        * register pressure estimation (based on live temporaries)
        * maximum number of instructions per kernel
      - returns list of kernels (each kernel: list of IRInstruction)
    """
    def __init__(self, logger=None, fusion_strategy: str = "base"):
        super().__init__(logger=logger)
        self.logger = logger or default_logger
        self.fusion_strategy = fusion_strategy
        self.pass_manager = PassManager(logger=self.logger)
        self.pass_manager.add_pass(FusionPass(logger=self.logger, strategy=fusion_strategy))
        self.metrics_reporter = KernelMetricsReporter(logger=self.logger)
        # self.pdg_builder = PDGBuilder(logger=self.logger)
        # self.liveness = LivenessAnalyzer(logger=self.logger)

    def schedule(
        self,
        instrs: List[object],
        pdg_data=None,
        liveness_ctx=None,
        reschedule=False,
        fusion_strategy: str = None,
    ) -> List[List[object]]:
        """
        Schedule instructions into fused kernels.

        Args:
            instrs: List of IRInstruction
            pdg_data: Optional tuple returned by PDGBuilder.build()
            liveness_ctx: Optional dict returned by LivenessAnalyzer.analyze()

        Returns:
            kernel_list: list of kernel instruction lists
        """

        # -----------------------------
        # 1) Build PDG / liveness if not provided
        # -----------------------------
        if pdg_data is None:
            pdg_builder = PDGBuilder(logger=self.logger)
            pdg_data = pdg_builder.build(instrs)

        if liveness_ctx is None:
            live_analyzer = LivenessAnalyzer(logger=self.logger)
            succs = pdg_data[0]  # succs
            liveness_ctx = live_analyzer.analyze(instrs, succs)

        # 解包 PDG
        succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr = pdg_data

        # 构建 pass context
        strategy = fusion_strategy or self.fusion_strategy
        if reschedule == False:
            context = {
                'pdg': (succs, preds, def_map, uses_by_idx, uses_by_var),
                'liveness': liveness_ctx,
                'def_map': def_map,
                'uses_by_idx': uses_by_idx,
                'uses_by_var': uses_by_var,
                'fusion_strategy': strategy,
                'ignore_reg_pressure': True,
            }
        else:
            context = {
                'pdg': (succs, preds, def_map, uses_by_idx, uses_by_var),
                'liveness': liveness_ctx,
                'def_map': def_map,
                'uses_by_idx': uses_by_idx,
                'uses_by_var': uses_by_var,
                'reschedule': True,
                "allow_cross_barrier": False,
                'fusion_strategy': strategy,
                'ignore_reg_pressure': True,
            }

        if context['fusion_strategy'] == "fuse_all":
            context["fuse_all_max_units"] = None#64
            self.logger.info(f"FusedScheduler: Using 'fuse_all' strategy with max units = {context['fuse_all_max_units']}")

        # -----------------------------
        # 2) Run FusionPass
        # -----------------------------
        instrs_after, ctx_after = self.pass_manager.run(instrs, context)

        # -----------------------------
        # 3) Group instructions by kernel_group
        # -----------------------------
        kernels: Dict[int, List[object]] = {}
        for ins in instrs_after:
            gid = getattr(ins, 'kernel_group', 0)
            kernels.setdefault(gid, []).append(ins)
            # self.logger.debug(f"Instruction [{getattr(ins, 'idx', 0)}] assigned to kernel group {gid}")

        kernel_list = [KernelGroup(kernels[k]) for k in sorted(kernels.keys())]
        self.logger.info(f"FusedScheduler produced {len(kernel_list)} kernels (groups)")
        
        if ctx_after['fusion_strategy'] == "base" or ctx_after['fusion_strategy'] == "opt2":
        # if ctx_after['fusion_strategy'] == "opt2":
            self.print_kernels(kernel_list, ctx_after['fusion_strategy'])
        
        try:
            self.logger.info("@@Collecting kernel metrics...")
            # Disabled advance958_debug.log logging.
            # try:
            #     log_path = Path("logs/advance958_debug.log")
            #     log_path.parent.mkdir(parents=True, exist_ok=True)
            #     with log_path.open("a", encoding="utf-8") as handle:
            #         handle.write("[fused_scheduler][before_metrics_collect] start....\n")
            #     for ins in instrs_after:
            #         lhs = getattr(ins, "lhs", "") or ""
            #         rhs_raw = getattr(ins, "rhs", "") or ""
            #         if lhs == "advance958" or "pablo.Advance(1, 1)" in rhs_raw or "pablo.Advance(1,1)" in rhs_raw:
            #             idx = getattr(ins, "idx", None)
            #             uses_attr = list(getattr(ins, "uses", []) or [])
            #             uses_by_idx = {}
            #             if isinstance(pdg_data, tuple) and len(pdg_data) > 3 and pdg_data[3]:
            #                 uses_by_idx = pdg_data[3]
            #             lines = [
            #                 "[fused_scheduler][before_metrics_collect]",
            #                 f"strategy={strategy}",
            #                 f"pdg_data_is_none={pdg_data is None}",
            #                 f"idx={idx}",
            #                 f"lhs={lhs}",
            #                 f"rhs={rhs_raw}",
            #                 f"uses_attr={uses_attr}",
            #                 f"uses_by_idx={list(uses_by_idx.get(idx, [])) if uses_by_idx else []}",
            #                 "",
            #             ]
            #             with log_path.open("a", encoding="utf-8") as handle:
            #                 handle.write("\n".join(lines) + "\n")
            # except Exception:
            #     pass
            self.metrics_reporter.collect(
                kernels=kernel_list,
                instrs=instrs_after,
                pdg_data=pdg_data,
                liveness_ctx=liveness_ctx,
                strategy=strategy,
            )
            if ctx_after['fusion_strategy'] == "opt2":
                self._log_non_cc_globals(kernel_list, instrs_after)
        except Exception as exc:
            self.logger.warn(f"Kernel metrics collection failed: {exc}")

        kernel_globals = self._collect_kernel_globals(kernel_list)
        for kernel, globals_list in zip(kernel_list, kernel_globals):
            kernel.global_vars = globals_list
            
        return kernel_list
    

    # -----------------------------
    # Debug / Print Helpers
    # -----------------------------
    def print_kernels(self, kernels: List[List[object]], fusion_strategy: str):
        print("\n====== Fused Kernels ======")
        total_instrs = sum(len(k) for k in kernels)
        if total_instrs <= 100:
            for i, k in enumerate(kernels):
                print(f"\n-- Kernel #{i} -- ({len(k)} instructions)")
                for ins in k:
                    print(f"  [{getattr(ins, 'idx', 0):04d}] {getattr(ins,'lhs','')} = {getattr(ins,'rhs','')}")
        else:
            print(f"[fused_scheduler] skip kernel dump (total instructions={total_instrs}).")

        # if fusion_strategy == "opt2":
        if fusion_strategy == "base" or fusion_strategy == "opt2":
            dump_path = getattr(self, "kernel_dump_path", "logs/fused_kernel_insts.log")
            if fusion_strategy == "base":
                dump_path = getattr(self, "kernel_dump_path", "logs/fused_kernel_insts_no_reshed.log")
            with open(dump_path, "w") as f:
                for i, k in enumerate(kernels):
                    f.write(f"-- Kernel #{i} -- ({len(k)} instructions)\n")
                    for ins in k:
                        f.write(f"  [{getattr(ins, 'idx', 0):04d}] {getattr(ins,'lhs','')} = {getattr(ins,'rhs','')}\n")
            self.logger.info(f"FusedScheduler dumped kernel list to {dump_path}")
            

    def print_ir_diff(self, instrs: List[object], kernels: List[List[object]]):
        """
        Print mapping from original IR instruction index -> kernel group
        """
        print("\n====== IR → Kernel Group Mapping ======")
        group_map = {}
        for gid, kernel in enumerate(kernels):
            for ins in kernel:
                group_map[getattr(ins, 'idx', 0)] = gid

        for ins in instrs:
            idx = getattr(ins, 'idx', 0)
            gid = group_map.get(idx)
            print(f"  {idx:04d}  ->  group {gid}")

    def _log_non_cc_globals(self, kernels: List[List[object]], instrs: List[object]) -> None:
        idx_to_kernel: Dict[int, int] = {}
        for gid, kernel in enumerate(kernels):
            for ins in kernel:
                idx = getattr(ins, "idx", None)
                if idx is not None:
                    idx_to_kernel[idx] = gid

        kernel_globals: Dict[int, List[str]] = {}
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            if idx is None:
                continue
            io_info = getattr(ins, "kernel_io", None)
            if not isinstance(io_info, dict):
                continue
            gid = idx_to_kernel.get(idx, getattr(ins, "kernel_group", None))
            if gid is None:
                continue
            kernel_globals.setdefault(gid, [])

            def add_var(name: str) -> None:
                if not name or name.startswith("CC__"):
                    return
                if name not in kernel_globals[gid]:
                    kernel_globals[gid].append(name)

            lhs = getattr(ins, "lhs", None)
            if io_info.get("output") == "global":
                add_var(lhs or "")
            for var, loc in io_info.get("inputs", {}).items():
                if loc == "global":
                    add_var(var)

        ordered_globals: List[str] = []
        seen: Set[str] = set()
        for gid in sorted(kernel_globals.keys()):
            vars_list = kernel_globals[gid]
            if vars_list and gid == 0:
                self.logger.info(f"[KernelGlobals] kernel {gid}: {vars_list}")
            for var in vars_list:
                if var not in seen:
                    seen.add(var)
                    ordered_globals.append(var)

        # self.logger.info(
        #     f"[KernelGlobals] non-CC globals total={len(ordered_globals)} vars={ordered_globals}"
        # )

    def _collect_kernel_globals(self, kernels: List[List[object]]) -> List[List[str]]:
        kernel_globals: List[List[str]] = []
        for kernel in kernels:
            vars_set: Set[str] = set()
            for ins in kernel:
                io_info = getattr(ins, "kernel_io", None) or {}
                if isinstance(io_info, dict):
                    lhs = getattr(ins, "lhs", None)
                    if lhs and io_info.get("output") == "global":
                        vars_set.add(lhs)
                    for name, loc in (io_info.get("inputs") or {}).items():
                        if loc == "global" and name:
                            vars_set.add(name)
                rhs = getattr(ins, "rhs", "") or ""
                if isinstance(rhs, str) and rhs.strip().startswith("pablo.MatchStar"):
                    match_inputs = (
                        getattr(ins, "matchstar_meta", {}).get("inputs")
                        or getattr(ins, "uses", None)
                        or []
                    )
                    for name in match_inputs:
                        if name:
                            vars_set.add(name)
                if isinstance(rhs, str):
                    for m in _BASIS_RE.finditer(rhs):
                        vars_set.add(f"basis{m.group(1)}")
            kernel_globals.append(sorted(vars_set))
        return kernel_globals
