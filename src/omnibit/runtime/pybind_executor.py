import copy
import importlib
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple, Set, Optional
from utils.io_utils import get_output_nonzero_bits, read_basis_from_dir
from codegen.cuda_snippets import (
    generate_cuda_pybind_cmake, 
    generate_cuda_pybind_split_cmake,
    split_generated_kernels,
)
# from codegen.codegen_shft_rewrite_no_cc import generate_fused_rewrite_kernels_with_no_cc_store
from codegen.codegen_shft_rewrite_no_cc import (
    generate_fused_rewrite_kernels_with_no_cc_store,
    generate_fused_rewrite_kernels_with_no_cc_store_memreuse,
)
import numpy as np

from runtime.executor_base import ExecutorBase
from scheduler.fused_scheduler import FusedScheduler
from passes.mem_io_allocation_pass import MemIOAllocationPass
from utils.logger import default_logger
from utils.io_utils import get_output_nonzero_bits, BITCOUNT_TABLE, read_basis_from_dir
from utils.logger import default_logger, colorize
from analysis.ilp_exporter import build_ilp_inputs, save_ilp_inputs
from scripts.ILP_solver import KernelFusionILPSolver
from passes.interleaved_shift_and_pass import InterleavedShiftAndRewritePass
from passes.sync_partition_pass import SyncPartitionPass, SyncMinSpillPass
from passes.kernel_loop_hoist_pass import KernelLoopHoistPass

class PybindExecutor(ExecutorBase):
    def __init__(self, codegen, build_dir: Path, cu_path: Path, total_mem: int, logger=None):
        super().__init__(logger=logger)
        self.codegen = codegen
        self.build_dir = build_dir
        self.cu_path = cu_path
        self.total_mem = total_mem
        self.args = None
        self.app_name = None

    
    @staticmethod
    def _split_length(N: int, max_length: int) -> Tuple[int, List[int]]:
        if max_length <= 0 or N <= 0:
            return (0, [])
        num_parts = math.ceil(N / max_length)
        base = N // num_parts
        remainder = N % num_parts
        parts = []
        for i in range(num_parts):
            length = base + (1 if i < remainder else 0)
            parts.append(length)
        return num_parts, parts

    @staticmethod
    def _compute_max_length_allowed(total_gpu_memory_bytes: float, total_buffer_nums: int) -> int:
        total_gpu_memory_bytes -= (0.2 * (1024 ** 3))  # reserve safety buffer
        bytes_per_unit_length = max(total_buffer_nums, 1) * 4
        return int(total_gpu_memory_bytes // bytes_per_unit_length)

    @staticmethod
    def _collect_kernel_cc_refs(kernel_groups: List[List[object]]) -> List[List[str]]:
        pattern = re.compile(r"CC__\w+")
        results: List[List[str]] = []
        for kernel in kernel_groups or []:
            refs: Set[str] = set()
            for ins in kernel:
                lhs = getattr(ins, "lhs", "")
                if isinstance(lhs, str) and lhs.startswith("CC__"):
                    refs.add(lhs)
                rhs = getattr(ins, "rhs", "") or ""
                refs.update(pattern.findall(rhs))
                uses = getattr(ins, "uses", None) or []
                for var in uses:
                    if isinstance(var, str) and var.startswith("CC__"):
                        refs.add(var)
            results.append(sorted(refs))
        return results
    
    @staticmethod
    def _extract_app_and_pablo_from_ir(ir_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        if not ir_path:
            return None, None
        try:
            p = Path(str(ir_path))
            pablo_path = str(p)
            app_name = None
            # Typical shape: .../.tmp1/samples/<APP>/code_0_sample_x_pct.pablo
            parts = p.parts
            if "samples" in parts:
                i = parts.index("samples")
                if i + 1 < len(parts):
                    app_name = parts[i + 1]
            if not app_name and p.parent and p.parent.name:
                app_name = p.parent.name
            return app_name, pablo_path
        except Exception:
            return None, str(ir_path)

    def _hoist_kernel_loop_decls(self, kernel_ids: List[int] | None = None) -> None:
        pass_runner = KernelLoopHoistPass(logger=self.logger)
        pass_runner.apply(self.build_dir / "kernels_split", kernel_ids=kernel_ids)


    def _dump_cc_motivation_stats(self, kernel_groups: Optional[List[List[object]]], args) -> None:
        if not kernel_groups:
            return
        app_name, _ = self._extract_app_and_pablo_from_ir(getattr(args, "ir", None))
        app_name = app_name or "unknown"
        self.args = args

        total_instrs = 0
        cc_instrs = 0
        cc_pat = re.compile(r"\bCC__\w+\b")
        for kernel in kernel_groups:
            for ins in kernel:
                total_instrs += 1
                lhs = getattr(ins, "lhs", "") or ""
                rhs = getattr(ins, "rhs", "") or ""
                uses = getattr(ins, "uses", None) or []
                io = getattr(ins, "kernel_io", None) or {}
                has_cc = False

                # Prefer codegen-style global storage metadata when available.
                has_io = isinstance(io, dict) and bool(io)
                inputs = io.get("inputs", {}) if has_io else {}
                output_storage = io.get("output", "global") if has_io else "global"
                if isinstance(inputs, dict) and inputs:
                    for name, storage in inputs.items():
                        if isinstance(name, str) and name.startswith("CC__") and storage == "global":
                            has_cc = True
                            break
                if not has_cc and isinstance(lhs, str) and lhs.startswith("CC__") and output_storage == "global":
                    has_cc = True

                # Fallback only when storage metadata is missing.
                if not has_cc and not has_io:
                    if isinstance(rhs, str) and cc_pat.search(rhs):
                        has_cc = True
                    if not has_cc:
                        for var in uses:
                            if isinstance(var, str) and var.startswith("CC__"):
                                has_cc = True
                                break
                if has_cc:
                    cc_instrs += 1

        ratio = (cc_instrs / total_instrs) if total_instrs > 0 else 0.0
        csv_path = Path("results/motivation/motivation_data_cc_load_store_ratio.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.writer(f)
            if write_header:
                w.writerow(["app", "#CC load/store", "#total instructions", "ratio"])
            w.writerow([app_name, cc_instrs, total_instrs, f"{ratio:.6f}"])
        self.logger.info(
            f"[Motivation][CC] app={app_name}, cc_instrs={cc_instrs}, total={total_instrs}, "
            f"ratio={ratio:.6f}, dump={csv_path}"
        )
        
    '''
    def _dump_chain_motivation_stats(self, instrs: Optional[List[object]], chain_ctx: Optional[dict], args) -> None:
        if not instrs:
            return
        chain_ctx = chain_ctx or {}
        app_name, _ = self._extract_app_and_pablo_from_ir(getattr(args, "ir", None))
        app_name = app_name or "unknown"

        chain_targets_order: List[str] = []
        chain_info_ctx = chain_ctx.get("interleaved_chain_info") or []
        chain_stats_ctx = chain_ctx.get("interleaved_chain_stats") or []
        for seq in (chain_info_ctx, chain_stats_ctx):
            if not isinstance(seq, list):
                continue
            for info in seq:
                if not isinstance(info, dict):
                    continue
                target = info.get("target")
                if target and target not in chain_targets_order:
                    chain_targets_order.append(target)
        chain_targets_ctx = set(chain_targets_order)
        partial_targets_ctx = set(chain_ctx.get("interleaved_partial_chain_targets") or [])
        partial_lhs_ctx = set(chain_ctx.get("interleaved_partial_chain_lhs") or [])

        def _has_flag(ins: object, names: List[str]) -> bool:
            for name in names:
                value = getattr(ins, name, None)
                if isinstance(value, bool) and value:
                    return True
                if isinstance(value, str) and value.lower() in {"1", "true", "yes", "chain", "partial"}:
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
            # if "_adv_" in lhs or "_tail_and" in lhs:
            #     return True
            # if "pablo.Advance(" in rhs:
            #     return True
            # return bool(re.match(r"^(m\d+|at\d+inarow)$", lhs)) and ("_adv_" in rhs)

        total_instrs = len(instrs)
        chain_instrs = sum(1 for ins in instrs if _is_chain_or_partial(ins))
        ratio = (chain_instrs / total_instrs) if total_instrs > 0 else 0.0

        csv_path = Path("results/motivation/motivation_data_chain_insts_pct.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.writer(f)
            if write_header:
                w.writerow(["app", "#chain inst", "#total insts", "both_ratio(full+partial insts)"])
            w.writerow([app_name, chain_instrs, total_instrs, f"{ratio:.6f}"])
        self.logger.info(
            f"[Motivation][Chain] app={app_name}, chain_instrs={chain_instrs}, total={total_instrs}, "
            f"ratio={ratio:.6f}, dump={csv_path}"
        )
    '''
    
    def _dump_chain_motivation_stats(self, kernel_groups: Optional[List[List[object]]], chain_ctx: Optional[dict], args) -> None:
        if not kernel_groups:
            return
        chain_ctx = chain_ctx or {}
        app_name, _ = self._extract_app_and_pablo_from_ir(getattr(args, "ir", None))
        app_name = app_name or "unknown"

        chain_info_ctx = chain_ctx.get("interleaved_chain_info") or []
        chain_targets = [info.get("target") for info in chain_info_ctx if isinstance(info, dict) and info.get("target")]
        partial_targets = {
            info.get("target")
            for info in chain_info_ctx
            if isinstance(info, dict) and info.get("target") and info.get("is_partial")
        }
        partial_generated_lhs = set()
        for info in chain_info_ctx:
            if not isinstance(info, dict) or not info.get("is_partial"):
                continue
            for entry in info.get("generated_instrs") or []:
                lhs = entry.get("lhs") if isinstance(entry, dict) else None
                if lhs:
                    partial_generated_lhs.add(lhs)

        def _classify_chain_tag(ins: object) -> str:
            lhs = getattr(ins, "lhs", "") or ""
            if not lhs:
                return "non-chain"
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
                    partial_hit = (target in partial_targets or lhs in partial_generated_lhs)
                    return "chain (partial)" if partial_hit else "chain"
            return "non-chain"

        total_instrs = sum(len(kernel) for kernel in kernel_groups)
        chain_instrs = sum(
            1
            for kernel in kernel_groups
            for ins in kernel
            if _classify_chain_tag(ins) != "non-chain"
        )
        ratio = (chain_instrs / total_instrs) if total_instrs > 0 else 0.0

        csv_path = Path("results/motivation/motivation_data_chain_insts_pct.csv")
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
        with csv_path.open("a", encoding="utf-8", newline="") as f:
            import csv as _csv
            w = _csv.writer(f)
            if write_header:
                w.writerow(["app", "#chain inst", "#total insts", "both_ratio(full+partial insts)"])
            w.writerow([app_name, chain_instrs, total_instrs, f"{ratio:.6f}"])
        self.logger.info(
            f"[Motivation][Chain] app={app_name}, chain_instrs={chain_instrs}, total={total_instrs}, "
            f"ratio={ratio:.6f}, dump={csv_path}"
        )


    @staticmethod
    def _infer_kernel_count_mode(args) -> str:
        if getattr(args, "use_interleaved_rewrite_pass", False):
            if getattr(args, "use_rebalance", False):
                return "rewrite_rebalance"
            return "rewrite"
        if getattr(args, "prof_base_fuse", False):
            return "no_rewrite_base"
        if getattr(args, "prof_reshed_fuse", False):
            return "no_rewrite_reschedule"
        return "no_rewrite"

    @staticmethod
    def _extract_pct_from_args(args) -> str:
        ir_path = str(getattr(args, "ir", "") or "")
        match = re.search(r"sample_(\d+)_pct", ir_path)
        return match.group(1) if match else ""

    def _report_kernel_count(self, args, kernel_groups) -> None:
        mode = self._infer_kernel_count_mode(args)
        app = str(getattr(args, "app", "") or "")
        pct = self._extract_pct_from_args(args)
        kernel_count = len(kernel_groups or [])
        message = (
            f"OMNIBIT_KERNEL_COUNT app={app} pct={pct} "
            f"mode={mode} kernels={kernel_count}"
        )
        print(message)
        self.logger.info(message)


    
    # Main execution -------------------------------------------------------
    def run(
        self,
        args,
        cg,
        # basis_2d_array: np.ndarray,
        # bitcount_table: np.ndarray,
        instrs,
        pdg_data,
        cfg,
        live,
        live_ctx,
        N_parts: int,
        fused_kernels=None,
        fused_reschedule_kernels=None,
        fused_all_kernels=None,
    ):
        succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr = pdg_data
        pdg_tuple = (succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr)
        memory_ctx = None

        fuse_reschedule_instrs = copy.deepcopy(instrs)
        fused_sched = FusedScheduler(logger=self.logger)
        # if fused_kernels is None or fused_reschedule_kernels is None or fused_all_kernels is None:
            
        #     fused_kernels = fused_sched.schedule(instrs, pdg_data=pdg_tuple, liveness_ctx=live_ctx)

        #     fused_reschedule_kernels = fused_sched.schedule(
        #         fuse_reschedule_instrs,
        #         pdg_data=pdg_tuple,
        #         liveness_ctx=live_ctx,
        #         reschedule=True,
        #         fusion_strategy="opt2",
        #     )
        #     self.logger.info(colorize(f"🔀 Fused reschedule kernels count: {len(fused_reschedule_kernels)}"))
        #     mem_pass = MemIOAllocationPass(logger=self.logger)
        #     mem_pass.apply(
        #         fuse_reschedule_instrs,
        #         {
        #             "kernel_groups": fused_reschedule_kernels,
        #             "pdg": pdg_tuple,
        #         },
        #     )

        #     fuse_all_instrs = copy.deepcopy(instrs)
        #     fused_all_kernels = fused_sched.schedule(
        #         fuse_all_instrs,
        #         pdg_data=pdg_tuple,
        #         liveness_ctx=live_ctx,
        #         reschedule=True,
        #         fusion_strategy="fuse_all",
        #     )

        app_from_ir, pablo_from_ir = self._extract_app_and_pablo_from_ir(getattr(args, "ir", None))
        sync_reorder_ctx = {
            # "use_sync_partition_block_reorder": True,
            # "use_cc_sparsity_reorder": True,
        }
        if getattr(args, "opt3_chain_eta", None) is not None:
            sync_reorder_ctx["opt3_chain_eta"] = args.opt3_chain_eta
        if app_from_ir:
            sync_reorder_ctx["app_name"] = app_from_ir
        if pablo_from_ir:
            sync_reorder_ctx["pablo_path"] = pablo_from_ir
        self.app_name = pablo_from_ir
        if args.use_sync_pass:
            print("===== Sync-aware Layering Pass + Min-Spill Heuristic =====")
            sync_pass = SyncPartitionPass(logger=self.logger)
            sync_ctx = sync_pass.apply(instrs, {})
            # sync_ctx = sync_pass.apply(instrs, sync_reorder_ctx)
            sync_kernel_list = sync_ctx.get("sync_partition_kernel_list") if isinstance(sync_ctx, dict) else None
            if sync_kernel_list:
                fused_reschedule_kernels = sync_kernel_list
                
            self._run_resched_fusion_only(
                args,
                fused_reschedule_kernels,
                memory_ctx,
                N_parts,
                cg,
            )
            return
            
        if args.prof_all_split:
            self._run_all_split(args, cg, N_parts)
            return

        if args.use_interleaved_rewrite_pass:
            print("===== Interleaved >> & Chain Rewrite Pass =====")
            chain_pass = InterleavedShiftAndRewritePass(logger=self.logger)
            chain_ctx = {
                "pdg": pdg_tuple,
                "cfg_builder": cfg,
                "live_analyzer": live,
            }
            rewrited_instrs, rewrited_pdg_tuple, rewrited_live_ctx, rewrited_kernel_list = \
                                    chain_pass.apply(instrs, chain_ctx)
            fused_sched.kernel_dump_path = "logs/fused_rewrite_kernel_insts.log"
            # fused_reschedule_kernels = fused_sched.schedule(
            #                             rewrited_instrs,
            #                             pdg_data=rewrited_pdg_tuple,
            #                             liveness_ctx=rewrited_live_ctx,
            #                             reschedule=True,
            #                             fusion_strategy="opt2",
            #                         )

            sync_pass = SyncPartitionPass(logger=self.logger)
            rewrite_ctx = dict(sync_reorder_ctx)
            rewrite_ctx["used_interleaved_rewrite_pass"] = True
            rewrite_ctx.update({
                "used_interleaved_rewrite_pass": True,
                "rebalance_kernel_partition": True,
                
                # "rebalance_strategy": "opt1",
                # "enable_partial_and_reduction": True,
                # "rebalance_max_mode": "avg",
                # "rebalance_max_instr_per_kernel": 512,  # 你自己定
                
                # "rebalance_strategy": "opt2",
                "interleaved_chain_stats": chain_ctx.get("interleaved_chain_stats"),
                "interleaved_chain_info": chain_ctx.get("interleaved_chain_info"),
                
                "rebalance_strategy": "opt3",   # 只改这里
                # "rebalance_strategy": "split_kernel1",   # 只改这里
                # "split_kernel1_subkernels": 10, 
                "interleaved_partial_chain_targets": chain_ctx.get("interleaved_partial_chain_targets"),
                "interleaved_partial_chain_lhs": chain_ctx.get("interleaved_partial_chain_lhs"),
            })
            if args.use_rebalance is False:
                sync_ctx = sync_pass.apply(rewrited_instrs)
            else:
                sync_ctx = sync_pass.apply(rewrited_instrs, rewrite_ctx)
            kernel_list_after = sync_ctx.get("sync_partition_kernel_list") if isinstance(sync_ctx, dict) else None
            if kernel_list_after:
                fused_reschedule_kernels = kernel_list_after

            if getattr(args, "report_kernel_count", False):
                self._report_kernel_count(args, fused_reschedule_kernels)
                return

            if args.use_mem_reuse:
                print("===== MemIOAllocationPass on Fused Rescheduled Kernels =====")
                mem_pass = MemIOAllocationPass(logger=default_logger)
                memory_ctx = mem_pass.apply(
                    rewrited_instrs,
                    {
                        "kernel_groups": fused_reschedule_kernels,
                        "pdg": rewrited_pdg_tuple,
                        "mem_reuse_include_cc": bool(getattr(args, "mem_reuse_include_cc", False)),
                    },
                )
                default_logger.info(
                    f"After MemIOAllocationPass, total GPU memory needed: {(memory_ctx['max_concurrent_globals'] + 8) * args.n * 4 / 1024 / 1024 / 1024:.3f} GB."
                )
            if getattr(args, "prof_motivation_rewrite", False):
                # self._dump_chain_motivation_stats(rewrited_instrs, chain_ctx, args)
                self._dump_chain_motivation_stats(fused_reschedule_kernels, chain_ctx, args)
                return
            if getattr(args, "prof_motivation_cc_load_store", False):
                self._dump_cc_motivation_stats(fused_reschedule_kernels, args)
                return
            # return
            self._run_fused_rewrite(
                args,
                fused_reschedule_kernels,
                memory_ctx,
                N_parts,
                cg,
            )
            return
    
        # if args.use_mem_reuse:
        #     print("===== MemIOAllocationPass on Fused Rescheduled Kernels =====")
        #     mem_pass = MemIOAllocationPass(logger=default_logger)
        #     memory_ctx = mem_pass.apply(
        #         fuse_reschedule_instrs,
        #         {
        #             "kernel_groups": fused_reschedule_kernels,
        #             "pdg": pdg_tuple,
        #         },
        #     )
        #     default_logger.info(
        #         f"After MemIOAllocationPass, total GPU memory needed: {(memory_ctx['max_concurrent_globals'] + 8) * args.n * 4 / 1024 / 1024 / 1024:.3f} GB."
        #     )

        # if args.prof_mem_alloc:
        #     return

        if args.prof_reshed_fuse:
            
            sync_pass = SyncPartitionPass(logger=self.logger)
            sync_ctx = sync_pass.apply(instrs, {})
            kernel_list_after = sync_ctx.get("sync_partition_kernel_list") if isinstance(sync_ctx, dict) else None
            if kernel_list_after:
                fused_reschedule_kernels = kernel_list_after

            if getattr(args, "report_kernel_count", False):
                self._report_kernel_count(args, fused_reschedule_kernels)
                return

            if args.use_mem_reuse:
                print("===== MemIOAllocationPass on Fused Rescheduled Kernels =====")
                mem_pass = MemIOAllocationPass(logger=default_logger)
                memory_ctx = mem_pass.apply(
                    fuse_reschedule_instrs,
                    {
                        "kernel_groups": fused_reschedule_kernels,
                        "pdg": pdg_tuple,
                        "mem_reuse_include_cc": bool(getattr(args, "mem_reuse_include_cc", False)),
                    },
                )
                default_logger.info(
                    f"After MemIOAllocationPass, total GPU memory needed: {(memory_ctx['max_concurrent_globals'] + 8) * args.n * 4 / 1024 / 1024 / 1024:.3f} GB."
                )

            if args.prof_mem_alloc:
                return

            self._run_resched_fusion_only(
                args,
                fused_reschedule_kernels,
                memory_ctx,
                N_parts,
                cg,
            )
            return

        if args.prof_all_fuse:

            self._run_fuse_all_to_one(
                args,
                fused_all_kernels,
                fused_reschedule_kernels,
                memory_ctx,
                N_parts,
                cg,
            )
            return
        
        if args.prof_base_fuse:
            if getattr(args, "report_kernel_count", False):
                self._report_kernel_count(args, fused_kernels)
                return
            
            self._run_no_resched_fusion(
                args,
                fused_kernels,
                memory_ctx,
                N_parts,
            )
            return


    def _run_all_split(self, args, cg, N_parts):
        self.cu_path.write_text(cg["cuda_source"])
        self.logger.info(f"Wrote CUDA source to {self.cu_path}")

        max_buffer_needed = self.codegen.generate_pybind_cpp(cg["kernels"], N_parts, args, version="All-Split")
        self._append_module_epilogue("pybinded_kernels", extra_bindings=True)
        self._generate_cmake("pybinded_kernels")

        subprocess.run("rm *.csv", shell=True)

        self.logger.info(f"Reading basis from {args.basis_dir} format={args.input_format} n={args.n}")
        basis_tensors = read_basis_from_dir(args.basis_dir, args.input_format, args.n)
        basis_host = [t.cpu().numpy() for t in basis_tensors]
        basis_2d_array = np.vstack(basis_host)
        self.logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")
        # '''
        subprocess.run("cd scripts/build && cmake .. && make -j4", shell=True)
        import importlib
        pk = importlib.import_module("scripts.pybinded_kernels")
        
        gpu_result = None
        cpu_result = None
        self.logger.info(f"{basis_2d_array.shape=}, {basis_2d_array.dtype=}")
        if args.use_ncu is False and args.prof_all_split:
            self.logger.info(f"Total buffers needed: {max_buffer_needed}")
            self.logger.info(
                f"Total buffers memory needed: {max_buffer_needed * args.n * 4 / (1024**3):.2f} GB"
            )
            max_length_allowed = self._compute_max_length_allowed(self.total_mem, max_buffer_needed)
            self.logger.info(f"Max length allowed: {max_length_allowed}")
            if args.n <= max_length_allowed:
                gpu_result, throughput, mem_needed, elapsed_time = pk.launch_kernels(
                    basis_2d_array, args.n, args.n, args.block_size, N_parts
                )
                self.logger.info(f"GPU throughput: {throughput:.3f} GB/s")
                self.logger.info(f"GPU memory needed: {mem_needed:.3f} GB")
                total_bits = np.sum(BITCOUNT_TABLE[gpu_result.view(np.uint8)])
                self.logger.info(f"GPU total non-zero bits: {total_bits}")
            else:
                num_parts, parts = self._split_length(args.n, max_length_allowed)
                self.logger.info(f"Splitting total length {args.n} into {num_parts} parts: {parts}")
                offset = 0
                total_data_volume = args.n * 32 / 1e9
                total_time = 0.0
                for part_len in parts:
                    basis_part = basis_2d_array[:, offset : offset + part_len]
                    self.logger.info(f"Launching part offset={offset}, length={part_len}")
                    part_N_parts = math.ceil(part_len / (args.block_size * args.niters))
                    _, _, _, elapsed = pk.launch_kernels(
                        basis_part, part_len, part_len, args.block_size, part_N_parts
                    )
                    total_time += elapsed
                    offset += part_len
                throughput_all = total_data_volume / total_time if total_time else 0.0
                self.logger.info(f"Overall GPU throughput for all-split: {throughput_all:.3f} GB/s")

        if args.use_ncu is False and args.prof_all_split:
            cpu_result = pk.run_cpu_bitstreams(basis_2d_array, args.n)
            total_bits_cpu = np.sum(BITCOUNT_TABLE[cpu_result.view(np.uint8)])
            self.logger.info(f"CPU total non-zero bits: {total_bits_cpu}")

        if args.use_ncu is False and gpu_result is not None and cpu_result is not None:
            if np.array_equal(gpu_result, cpu_result):
                self.logger.info("✅ GPU and CPU results match!")
        else:
            self.logger.info("⚠️ Skipping CPU execution when using NCU profiling.")
        # '''

    def _run_no_resched_fusion(
            self,
            args,
            fused_kernels,
            memory_ctx,
            N_parts: int,
        ):
        module_name = self._pybind_module_name(args)
        cu_path = self._artifact_cu_path(args)
        source_dir = self._artifact_source_dir(args)
        
        # Sequential fused
        open(cu_path, "w").close()
        cu_path.write_text("")
        cg_seq = self.codegen.generate_fused_kernels(fused_kernels, args.block_size)
        cu_path.write_text(cg_seq["cuda_source"])
        host_func_name = self.codegen.generate_fused_pybind_cpp(
                                        cg_seq["kernels"], 
                                        N_parts, 
                                        args, 
                                        version="sequential-Fused", 
                                        filename=f"{cu_path}"
                                    )
        # self._append_simple_module("pybinded_kernels1")

        self.codegen.append_pybind_binding(host_func_name, is_first=True, is_last=True, 
                                           module_name=module_name, 
                                           file_name=f"{cu_path}")
        
        self._split_generated_kernels(cu_path, out_dir=source_dir)
        self._generate_cmake(module_name, generated_dir=source_dir)
        
        subprocess.run("rm *.csv", shell=True)
        self._build_pybind_module(args, jobs=20)

        self.logger.info(f"Reading basis from {args.basis_dir} format={args.input_format} n={args.n}")
        basis_tensors = read_basis_from_dir(args.basis_dir, args.input_format, args.n)
        basis_host = [t.cpu().numpy() for t in basis_tensors]
        basis_2d_array = np.vstack(basis_host)
        self.logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")
        # import scripts.pybinded_kernels1 as pk
        pk = self._import_pybind_module(module_name)
        if args.use_ncu is False or args.prof_base_fuse:
            gpu_result, throughput, mem_needed = pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)
            default_logger.info(f"GPU Sequential-Fused throughput: {throughput:.3f} GB/s")
            default_logger.info(f"GPU Sequential-Fused memory needed: {mem_needed:.3f} GB")

    def _run_fused_rewrite(
            self,
            args,
            fused_reschedule_kernels,
            memory_ctx,
            N_parts: int,
            cg,
        ):
        module_name = self._pybind_module_name(args)
        cu_path = self._artifact_cu_path(args)
        source_dir = self._artifact_source_dir(args)
        if args.use_mem_reuse is True:
            source_dir = source_dir / "memreuse"
        print(f"{source_dir=}")
        # '''
        open(cu_path, "w").close()
        cu_path.write_text("")

        if args.use_mem_reuse is False:
            if args.use_rebalance is False:
                # cg_resched = self.codegen.generate_fused_rewrite_kernels(
                #                     fused_reschedule_kernels, args.block_size,
                #                     use_mem_reuse=args.use_mem_reuse,
                #                     memory_ctx=memory_ctx,
                #                 )
                if args.use_adaptive_cc_store is False:
                    cg_resched = self.codegen.generate_fused_rewrite_kernels(
                                        fused_reschedule_kernels, args.block_size,
                                        use_mem_reuse=args.use_mem_reuse,
                                        append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                        memory_ctx=memory_ctx,
                                        # use_zero_skip=True,
                                    )
                else:
                    adaptive_mem_ctx = memory_ctx or {}
                    if getattr(args, "cc_basis_load_threshold", None) is not None:
                        adaptive_mem_ctx["cc_basis_load_threshold"] = float(args.cc_basis_load_threshold)
                        self.logger.info(
                            f"[AdaptiveCC] override cc_basis_load_threshold={adaptive_mem_ctx['cc_basis_load_threshold']}"
                        )
                    cg_resched = generate_fused_rewrite_kernels_with_no_cc_store(
                                codegen_obj=self.codegen,
                                kernel_groups=fused_reschedule_kernels,
                                blocksize=args.block_size,
                                use_mem_reuse=args.use_mem_reuse,
                                append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                # memory_ctx=memory_ctx,
                                memory_ctx=adaptive_mem_ctx,
                                adaptive=args.cc_adaptive_mode,
                                # kernel0_defer_cc_store=True,
                            )
            else:
                if args.use_adaptive_cc_store is False:
                    # use rebalance + no adaptive cc store
                    cg_resched = self.codegen.generate_fused_rewrite_kernels(
                                    fused_reschedule_kernels, args.block_size,
                                    use_mem_reuse=args.use_mem_reuse,
                                    # append_store_kernel_ids=[1],
                                    append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                    memory_ctx=memory_ctx,
                                    # use_zero_skip=True,
                                )
                else:
                    adaptive_mem_ctx = memory_ctx or {}
                    if getattr(args, "cc_basis_load_threshold", None) is not None:
                        adaptive_mem_ctx["cc_basis_load_threshold"] = float(args.cc_basis_load_threshold)
                        self.logger.info(
                            f"[AdaptiveCC] override cc_basis_load_threshold={adaptive_mem_ctx['cc_basis_load_threshold']}"
                        )
                    # cg_resched = self.codegen.generate_fused_rewrite_kernels(
                    #                     fused_reschedule_kernels, args.block_size,
                    #                     use_mem_reuse=args.use_mem_reuse,
                    #                     # append_store_kernel_ids=[1],
                    #                     append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                    #                     memory_ctx=memory_ctx,
                    #                     store_cc=False,
                    #                 )
                    cg_resched = generate_fused_rewrite_kernels_with_no_cc_store(
                                codegen_obj=self.codegen,
                                kernel_groups=fused_reschedule_kernels,
                                blocksize=args.block_size,
                                use_mem_reuse=args.use_mem_reuse,
                                append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                # memory_ctx=memory_ctx,
                                memory_ctx=adaptive_mem_ctx,
                                adaptive=args.cc_adaptive_mode,
                                # kernel0_defer_cc_store=True,
                            )
            cu_path.write_text(cg_resched["cuda_source"])
            N_parts = math.ceil(args.n / (args.block_size * args.niters))
            host_func_name = self.codegen.generate_fused_rewrite_host_cpp(
                                                cg_resched["kernels"],
                                                N_parts,
                                                args,
                                                version="Fused-Reschedule-Rewrite",
                                                filename=cu_path,
                                                split_first=args.split_first,
                                                prefix=args.test_prefix,
                                            )
            print("Generated fused rewrite host function:", host_func_name)

            self.codegen.append_pybind_binding(host_func_name, is_first=True, is_last=True, 
                                           module_name=module_name, 
                                           file_name=f"{cu_path}")

        else:
            memory_ctx = memory_ctx or {}
            memory_ctx["kernel_groups"] = fused_reschedule_kernels
            memory_ctx["kernel_cc_refs"] = self._collect_kernel_cc_refs(fused_reschedule_kernels)
            # cg_resched = self.codegen.generate_fused_rewrite_kernels(
            #                     fused_reschedule_kernels, args.block_size,
            #                     use_mem_reuse=args.use_mem_reuse,
            #                     memory_ctx=memory_ctx,
            #                 )
            if args.use_rebalance is False:
                if args.use_adaptive_cc_store is False:
                    cg_resched = self.codegen.generate_fused_rewrite_kernels_memreuse(
                                        fused_reschedule_kernels, args.block_size,
                                        append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                        memory_ctx=memory_ctx,
                                    )
                else:
                    adaptive_mem_ctx = memory_ctx or {}
                    if getattr(args, "cc_basis_load_threshold", None) is not None:
                        adaptive_mem_ctx["cc_basis_load_threshold"] = float(args.cc_basis_load_threshold)
                        self.logger.info(
                            f"[AdaptiveCC] override cc_basis_load_threshold={adaptive_mem_ctx['cc_basis_load_threshold']}"
                        )
                    cg_resched = generate_fused_rewrite_kernels_with_no_cc_store_memreuse(
                                codegen_obj=self.codegen,
                                kernel_groups=fused_reschedule_kernels,
                                blocksize=args.block_size,
                                append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                memory_ctx=adaptive_mem_ctx,
                                adaptive=args.cc_adaptive_mode,
                            )
            else:
                if args.use_adaptive_cc_store is False:
                    cg_resched = self.codegen.generate_fused_rewrite_kernels_memreuse(
                                    fused_reschedule_kernels, args.block_size,
                                    append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                    memory_ctx=memory_ctx,
                                )
                else:
                    adaptive_mem_ctx = memory_ctx or {}
                    if getattr(args, "cc_basis_load_threshold", None) is not None:
                        adaptive_mem_ctx["cc_basis_load_threshold"] = float(args.cc_basis_load_threshold)
                        self.logger.info(
                            f"[AdaptiveCC] override cc_basis_load_threshold={adaptive_mem_ctx['cc_basis_load_threshold']}"
                        )
                    cg_resched = generate_fused_rewrite_kernels_with_no_cc_store_memreuse(
                                codegen_obj=self.codegen,
                                kernel_groups=fused_reschedule_kernels,
                                blocksize=args.block_size,
                                append_store_kernel_ids=list(range(1, len(fused_reschedule_kernels))),
                                memory_ctx=adaptive_mem_ctx,
                                adaptive=args.cc_adaptive_mode,
                            )
            cu_path.write_text(cg_resched["cuda_source"])

            # host_memreuse_func_name = self.codegen.generate_host_code_for_fusion_regreuse(
            #                                         cg_resched["kernels"],
            #                                         N_parts,
            #                                         args,
            #                                         version="Fused-Reschedule-Rewrite-RegReuse",
            #                                         memory_ctx=memory_ctx,
            #                                         filename=cu_path,
            #                                     )
            host_memreuse_func_name = self.codegen.generate_fused_rewrite_host_cpp_memreuse(
                                                    cg_resched["kernels"],
                                                    N_parts,
                                                    args,
                                                    version="Fused-Reschedule-Rewrite-RegReuse",
                                                    memory_ctx=memory_ctx,
                                                    filename=cu_path,
                                                    split_first=args.split_first,
                                                    prefix=args.test_prefix,
                                                )
            
            self.codegen.append_pybind_binding(host_memreuse_func_name, is_first=True, is_last=True, 
                                            module_name=module_name, 
                                            file_name=f"{cu_path}")

        self._split_generated_kernels(cu_path, out_dir=source_dir)
        # self._hoist_kernel_loop_decls()
        self._generate_cmake(module_name, args=args, generated_dir=source_dir)
        # '''
        # self._hoist_kernel_loop_decls([1])
        # return
        # subprocess.run("rm *.csv", shell=True)
        if args.use_ncu == False:
            self._build_pybind_module(args, jobs=20)
        # return
        if args.compile_only == True:
            return
        basis_2d_array = self._load_basis_array(args, self.logger)
        self.logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")

        pk = self._import_pybind_module(module_name)
        import importlib
        # pk = importlib.import_module("scripts.pybinded_kernels2")
        from cuda.cudart import cudaProfilerStart, cudaProfilerStop
        # if args.use_ncu:
        #     cudaProfilerStart()
        if args.prof_reshed_fuse or args.use_interleaved_rewrite_pass:
            if args.use_mem_reuse is False:
                gpu_result, throughput, mem_needed = pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)
            else:
                gpu_result, throughput, mem_needed = pk.launch_kernels(
                                                            basis_2d_array, args.n, 
                                                            args.block_size, N_parts
                                                        )
            self.logger.info(f"GPU Fused-Reschedule throughput: {throughput:.3f} GB/s")
            self.logger.info(f"GPU Fused-Reschedule memory needed: {mem_needed:.3f} GB")
            resched_bits = get_output_nonzero_bits(gpu_result)
            self.logger.info(f"Fused-Reschedule GPU total non-zero bits: {resched_bits}")
            self.logger.info(f"Kernel number: {len(fused_reschedule_kernels)}")
        # if args.use_ncu:
        #     cudaProfilerStop()


    def _run_resched_fusion_only(
            self,
            args,
            fused_reschedule_kernels,
            memory_ctx,
            N_parts: int,
            cg,
        ):
        module_name = self._pybind_module_name(args)
        cu_path = self._artifact_cu_path(args)
        source_dir = self._artifact_source_dir(args)

        open(cu_path, "w").close()
        cu_path.write_text("")
        if args.use_packing_params is False and args.use_mem_reuse is False:
            cg_resched = self.codegen.generate_fused_kernels(
                                fused_reschedule_kernels, args.block_size
                            )
            cu_path.write_text(cg_resched["cuda_source"])
            N_parts = math.ceil(args.n / (args.block_size * args.niters))
            host_func_name = self.codegen.generate_fused_pybind_cpp(
                                            cg_resched["kernels"],
                                            N_parts,
                                            args,
                                            version="Fused-Reschedule",
                                            filename=cu_path,
                                            split_first=args.split_first,
                                            prefix=args.test_prefix,
                                        )

        if args.use_mem_reuse and args.use_packing_params is False:
            memory_ctx = memory_ctx or {}
            memory_ctx["kernel_groups"] = fused_reschedule_kernels
            memory_ctx["kernel_cc_refs"] = self._collect_kernel_cc_refs(fused_reschedule_kernels)
            cg_resched = self.codegen.generate_fused_regreuse_kernels(
                                fused_reschedule_kernels, args.block_size
                            )
            cu_path.write_text(cg_resched["cuda_source"])
            
            # _mem_reuse_summary = self.codegen.generate_kernels_with_regreuse_cc_recomputing(
            #     fused_reschedule_kernels, 
            #     memory_ctx,
            #     args.block_size,
            #     filename=self.cu_path
            # )

            host_memreuse_func_name = self.codegen.generate_host_code_for_fusion_regreuse(
                                                    cg_resched["kernels"],
                                                    N_parts,
                                                    args,
                                                    version="Fused-Reschedule-RegReuse",
                                                    memory_ctx=memory_ctx,
                                                    filename=cu_path,
                                                )

        if args.use_packing_params:# and args.use_mem_reuse is False:
            cg_resched_packing = self.codegen.generate_fused_packing_kernels(
                            fused_reschedule_kernels, args.block_size,
                            filename=cu_path,
                            memory_ctx=memory_ctx,
                        )
            
            host_packing_func_name = self.codegen.generate_fused_packing_host_cpp(
                                            cg_resched_packing["kernels"],
                                            fused_reschedule_kernels,
                                            N_parts,
                                            args,
                                            version="Fused-Reschedule",
                                            filename=cu_path,
                                            split_first=args.split_first,
                                            prefix=args.test_prefix,
                                            memory_ctx=memory_ctx,
                                        )

        if args.use_mem_reuse is False:
            if args.use_packing_params is False:
                self.codegen.append_pybind_binding(host_func_name, is_first=True, is_last=True, 
                                                module_name=module_name, 
                                                file_name=f"{cu_path}")
            else:
                self.codegen.append_pybind_binding(host_packing_func_name, is_first=True, is_last=True,
                                                module_name=module_name, 
                                                file_name=f"{cu_path}")
            pass
        else:
            # self.codegen.append_pybind_binding(host_func_name, is_first=True, is_last=False, 
            #                                 module_name="pybinded_kernels2", 
            #                                 file_name=f"{self.build_dir / 'generated_kernels.cu'}")
            if args.use_packing_params is False:
                self.codegen.append_pybind_binding(host_memreuse_func_name, is_first=True, is_last=True, 
                                                module_name=module_name, 
                                                file_name=f"{cu_path}")
            else:
                self.codegen.append_pybind_binding(host_packing_func_name, is_first=True, is_last=True,
                                                module_name=module_name, 
                                                file_name=f"{cu_path}")
            pass
        
        self._split_generated_kernels(cu_path, out_dir=source_dir)
        # self._hoist_kernel_loop_decls()
        self._generate_cmake(module_name, args=args, generated_dir=source_dir)
        # subprocess.run("rm *.csv", shell=True)
        # return
        self._build_pybind_module(args, jobs=4)
        # subprocess.run("cd scripts/build && cmake -G Ninja .. && ninja -j4", shell=True)
        if args.compile_only:
            return

        basis_2d_array = self._load_basis_array(args, self.logger)
        self.logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")

        pk = self._import_pybind_module(module_name)
        if args.use_mem_reuse is False:
            if args.use_packing_params is False:
                gpu_result, throughput, mem_needed = pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)
            else:
                gpu_result, throughput, mem_needed = pk.launch_packing_kernels(basis_2d_array, args.n, args.block_size, N_parts)
            self.logger.info(f"GPU Fused-Reschedule throughput: {throughput:.3f} GB/s")
            self.logger.info(f"GPU Fused-Reschedule memory needed: {mem_needed:.3f} GB")
            resched_bits = get_output_nonzero_bits(gpu_result)
            self.logger.info(f"Fused-Reschedule GPU total non-zero bits: {resched_bits}")
            self.logger.info(f"Kernel number: {len(fused_reschedule_kernels)}")

        else:
            # gpu_result, throughput, mem_needed = \
            #                 pk.launch_kernels(
            #                     basis_2d_array, args.n, 
            #                     args.block_size, N_parts
            #                 )
            if args.use_packing_params is False:
                gpu_result, throughput, mem_needed = \
                                pk.launch_kernels_regreuse(
                                    basis_2d_array, args.n, 
                                    args.block_size, N_parts
                                )
            else:
                gpu_result, throughput, mem_needed = \
                                pk.launch_packing_kernels(
                                    basis_2d_array, args.n, 
                                    args.block_size, N_parts
                                )
            self.logger.info(f"GPU Fused-Reschedule throughput: {throughput:.3f} GB/s")
            self.logger.info(f"GPU Fused-Reschedule memory needed: {mem_needed:.3f} GB")
            resched_bits = get_output_nonzero_bits(gpu_result)
            self.logger.info(f"Fused-Reschedule GPU total non-zero bits: {resched_bits}")
            self.logger.info(f"Kernel number: {len(fused_reschedule_kernels)}")
            
    
    def _run_fuse_all_to_one(
            self,
            args,
            fused_all_kernels,
            fused_reschedule_kernels,
            memory_ctx,
            N_parts: int,
            cg,
        ):
        module_name = self._pybind_module_name(args)

        open(self.cu_path, "w").close()
        self.cu_path.write_text("")
        fusion_all = self.codegen.generate_fused_all_kernels(fused_all_kernels, args.block_size, self.cu_path)
        host_func_name = self.codegen.generate_fused_all_pybind_cpp(
                                        fusion_all["kernels"], 
                                        N_parts, args, 
                                        version="All-Fused", 
                                        file_name=self.cu_path
                                    )

        fusion_all_cg = self.codegen.generate_cg_fused_all_kernels(fused_reschedule_kernels, args.block_size, self.cu_path)
        host_cg_func_name = self.codegen.generate_cg_fused_pybind_cpp(
                                        fusion_all_cg["kernels"],
                                        N_parts,
                                        args,
                                        version="Fuse-All-cg",
                                        filename=self.cu_path,
                                        prefix=args.test_prefix,
                                    )

        self.codegen.append_pybind_binding(host_func_name, is_first=True, is_last=False, 
                                           module_name=module_name, 
                                           file_name=f"{self.build_dir / 'generated_kernels.cu'}")

        self.codegen.append_pybind_binding(host_cg_func_name, is_first=False, is_last=True, 
                                           module_name=module_name, 
                                           file_name=f"{self.build_dir / 'generated_kernels.cu'}")

        self._generate_cmake(module_name)
        subprocess.run("rm *.csv", shell=True)
        subprocess.run("cd scripts/build && cmake .. && make -j4", shell=True)

        self.logger.info(f"Reading basis from {args.basis_dir} format={args.input_format} n={args.n}")
        basis_tensors = read_basis_from_dir(args.basis_dir, args.input_format, args.n)
        basis_host = [t.cpu().numpy() for t in basis_tensors]
        basis_2d_array = np.vstack(basis_host)
        self.logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")

        pk = self._import_pybind_module(module_name)

        gpu_result_cg, throughput_cg, mem_needed = pk.launch_fused_cg_kernel(
                basis_2d_array, args.n, args.block_size, N_parts
            )
        self.logger.info(f"GPU All-Fused-cg throughput: {throughput_cg:.3f} GB/s")
        self.logger.info(f"GPU All-Fused-cg memory needed: {mem_needed:.3f} GB")
        all_fused_bits = get_output_nonzero_bits(gpu_result_cg)
        self.logger.info(f"All-Fused-cg GPU total non-zero bits: {all_fused_bits}")


    def _run_fused_variants(
        self,
        args,
        fused_kernels,
        fused_reschedule_kernels,
        fused_all_kernels,
        memory_ctx,
        basis_2d_array,
        bitcount_table,
        N_parts,
        cg_all_split,
    ):
        # Sequential fused
        # open(self.cu_path, "w").close()
        # self.cu_path.write_text("")
        # cg_seq = self.codegen.generate_fused_kernels(fused_kernels, args.block_size)
        # self.cu_path.write_text(cg_seq["cuda_source"])
        # self.codegen.generate_fused_pybind_cpp(
        #     cg_seq["kernels"], N_parts, args, version="sequential-Fused", filename=f"{self.build_dir / 'generated_kernels.cu'}"
        # )
        # self._append_simple_module("pybinded_kernels1")
        # self._generate_cmake("pybinded_kernels1")
        # subprocess.run("rm *.csv", shell=True)
        
        # subprocess.run("cd scripts/build && cmake .. && make -j4", shell=True)
        # import scripts.pybinded_kernels1 as pk
        # # import importlib
        # # pk = importlib.import_module("scripts.pybinded_kernels")
        # # pk = importlib.reload(pk)
        # if args.use_ncu is False or args.prof_base_fuse:
        #     gpu_result, throughput, mem_needed = pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)
        #     default_logger.info(f"GPU Sequential-Fused throughput: {throughput:.3f} GB/s")
        #     default_logger.info(f"GPU Sequential-Fused memory needed: {mem_needed:.3f} GB")
        # if args.use_ncu is False:
        #     if np.array_equal(gpu_result, cpu_result):
        #         default_logger.info("✅ Sequential-Fused GPU and CPU results match!")
        # '''
        # args.test_prefix = args.n
        # Reschedule + all fused
        open(self.cu_path, "w").close()
        self.cu_path.write_text("")
        cg_resched = self.codegen.generate_fused_kernels(
                            fused_reschedule_kernels, args.block_size
                        )
        self.cu_path.write_text(cg_resched["cuda_source"])
        N_parts = math.ceil(args.n / (args.block_size * args.niters))
        self.codegen.generate_fused_pybind_cpp(
            cg_resched["kernels"],
            N_parts,
            args,
            version="Fused-Reschedule",
            filename=self.cu_path,
            split_first=args.split_first,
            prefix=args.test_prefix,
        )
        self.codegen.generate_pybind_fused_cpu(
            cg_all_split["kernels"], cg_resched["kernels"], fused_reschedule_kernels, f"{self.build_dir / 'generated_kernels.cu'}"
        )

        fusion_all = self.codegen.generate_fused_all_kernels(fused_all_kernels, args.block_size, self.cu_path)
        self.codegen.generate_fused_all_pybind_cpp(fusion_all["kernels"], N_parts, args, version="All-Fused", file_name=self.cu_path)

        fusion_all_cg = self.codegen.generate_cg_fused_all_kernels(fused_reschedule_kernels, args.block_size, self.cu_path)
        self.codegen.generate_cg_fused_pybind_cpp(
            fusion_all_cg["kernels"],
            N_parts,
            args,
            version="Fuse-All-cg",
            filename=self.cu_path,
            prefix=args.test_prefix,
        )
        
        self.codegen.generate_pybind_cpu(cg_all_split["kernels"], f"{self.build_dir / 'generated_kernels.cu'}")
        
        if args.use_mem_reuse:
            memory_ctx = memory_ctx or {}
            memory_ctx["kernel_groups"] = fused_reschedule_kernels
            memory_ctx["kernel_cc_refs"] = self._collect_kernel_cc_refs(fused_reschedule_kernels)

            _mem_reuse_summary = self.codegen.generate_kernels_with_regreuse_cc_recomputing(
                fused_reschedule_kernels, 
                memory_ctx,
                args.block_size,
                filename=self.cu_path
            )

            cg_resched = self.codegen.generate_host_code_for_fusion_regreuse(
                cg_resched["kernels"],
                N_parts,
                args,
                version="Fused-Reschedule-RegReuse",
                memory_ctx=memory_ctx,
                filename=self.cu_path,
            )
        
        self.codegen.generate_pybind_epilogue(f"{self.build_dir / 'generated_kernels.cu'}", 
                                              module_name="pybinded_kernels2",
                                              args=args
                                            )
        self._generate_cmake("pybinded_kernels2")
        # '''
        subprocess.run("rm *.csv", shell=True)
        subprocess.run("cd scripts/build && cmake .. && make -j4", shell=True)

        import importlib
        pk = importlib.import_module("scripts.pybinded_kernels2")
        if args.use_ncu is False and args.prof_reshed_fuse:
            gpu_result, throughput, mem_needed = pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)
            self.logger.info(f"GPU Fused-Reschedule throughput: {throughput:.3f} GB/s")
            self.logger.info(f"GPU Fused-Reschedule memory needed: {mem_needed:.3f} GB")
            resched_bits = get_output_nonzero_bits(gpu_result)
            self.logger.info(f"Fused-Reschedule GPU total non-zero bits: {resched_bits}")
            self.logger.info(f"Kernel number: {len(fused_reschedule_kernels)}")
            
        if args.use_mem_reuse:
            gpu_result_regreuse, throughput_regreuse, mem_needed_regreuse = pk.launch_kernels_regreuse(basis_2d_array, args.n, args.block_size, N_parts)

        if args.prof_all_fuse:
            # throughput = pk.launch_fusion_all_kernels(basis_2d_array, args.n, args.block_size, N_parts)
            # self.logger.info(f"GPU All-Fused throughput: {throughput:.3f} GB/s")
            gpu_result_cg, throughput_cg, mem_needed = pk.launch_fused_cg_kernel(
                basis_2d_array, args.n, args.block_size, N_parts
            )
            # if np.array_equal(gpu_result_cg, gpu_result):
            #     self.logger.info("✅ All-Fused-cg and Fused-Reschedule GPU results match!")
            self.logger.info(f"GPU All-Fused-cg throughput: {throughput_cg:.3f} GB/s")
            self.logger.info(f"GPU All-Fused-cg memory needed: {mem_needed:.3f} GB")
            all_fused_bits = get_output_nonzero_bits(gpu_result_cg)
            self.logger.info(f"All-Fused-cg GPU total non-zero bits: {all_fused_bits}")

    # Helper functions for module generation
    def _append_module_epilogue(self, module_name: str, extra_bindings: bool = False):
        cpp_parts = [f'\nPYBIND11_MODULE({module_name}, m) {{']
        cpp_parts.append('    m.doc() = "Pybind11 example for binding CUDA kernels";')
        if extra_bindings:
            cpp_parts.append('    m.def("launch_kernels", &launch_kernels, "Launch CUDA kernels for gParBit");')
            cpp_parts.append('    m.def("run_cpu_bitstreams", &run_cpu_bitstreams, "Run CPU bitstream computation");')
        else:
            cpp_parts.append('    m.def("launch_kernels", &launch_kernels, "Launch CUDA kernels for gParBit");')
        cpp_parts.append('}\n')
        with open(self.cu_path, "a") as f:
            f.write("\n".join(cpp_parts))

    def _append_simple_module(self, module_name: str):
        self._append_module_epilogue(module_name)

    def _generate_cmake_for_sources(self, module_name: str, args=None, generated_dir: Path | None = None):
        maxreg_limit = None
        import pycuda.driver as cuda
        cuda.init()
        major, minor = cuda.Device(0).compute_capability()
        cuda_arch = f"{major}{minor}"
        self.logger.info(f"[PybindBuild] target CUDA architecture: sm_{cuda_arch}")
        # self.logger.info(f"{args.use_interleaved_rewrite_pass=},{args.use_rebalance=}")
        if args and args.use_interleaved_rewrite_pass and args.use_rebalance is False:
            maxreg_limit = "96"
            self.logger.info(f"Set max reg count to {maxreg_limit}")
        if args and args.prof_reshed_fuse:
            # generate_cuda_pybind_cmake(
            #     project_name="Pybind",
            #     module_name=module_name,
            #     cpp_source=pybind_path,
            #     cuda_source=self.cu_path,
            #     cuda_arch="86",
            # )
            generate_cuda_pybind_split_cmake(
                            project_name="Pybind",
                            module_name=module_name,
                            generated_dir=generated_dir or self.build_dir,
                            cuda_arch=cuda_arch,
                        )
        else:
            generate_cuda_pybind_split_cmake(
                            project_name="Pybind",
                            module_name=module_name,
                            maxreg_limit=maxreg_limit,
                            generated_dir=generated_dir or self.build_dir,
                            cuda_arch=cuda_arch,
                        )

    def _generate_cmake(self, module_name: str, args=None, generated_dir: Path | None = None):
        self._generate_cmake_for_sources(module_name, args=args, generated_dir=generated_dir)

    def _split_generated_kernels(self, original_path, out_dir: Path | None = None):
        split_generated_kernels(
                                src_path=Path(original_path),
                                out_dir=out_dir or self.build_dir,
                            )

    # Helper utilities -----------------------------------------------------
    @staticmethod
    def _pybind_module_name(args, default: str = "pybinded_kernels2") -> str:
        return getattr(args, "pybind_module_name", default)

    @staticmethod
    def _artifact_tag(args) -> Optional[str]:
        return getattr(args, "pybind_artifact_tag", None)

    def _artifact_source_dir(self, args) -> Path:
        tag = self._artifact_tag(args)
        if not tag:
            return self.build_dir
        path = self.build_dir / tag
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _artifact_cu_path(self, args) -> Path:
        return self._artifact_source_dir(args) / "generated_kernels.cu"

    def _artifact_build_dir(self, args) -> Path:
        tag = self._artifact_tag(args)
        if not tag:
            return Path("scripts") / "build"
        return Path("scripts") / f"build_{tag}"

    @staticmethod
    def _import_pybind_module(module_name: str):
        # importlib.invalidate_caches()
        # full_name = f"scripts.{module_name}"
        # if full_name in sys.modules:
        #     return importlib.reload(sys.modules[full_name])
        # return importlib.import_module(full_name)
        full_name = f"scripts.{module_name}"
        # if full_name in sys.modules:
        #     module = importlib.reload(sys.modules[full_name])
        # else:
        module = importlib.import_module(full_name)
        module_file = getattr(module, "__file__", "<unknown>")
        default_logger.info(f"[PybindImport] module={full_name}, file={module_file}")
        return module

    @staticmethod
    def _load_basis_array(args, logger):
        logger.info(f"Reading basis from {args.basis_dir} format={args.input_format} n={args.n}")
        basis_tensors = read_basis_from_dir(args.basis_dir, args.input_format, args.n)
        basis_host = [t.cpu().numpy() for t in basis_tensors]
        return np.vstack(basis_host)

    @staticmethod
    def _launch_module(pk, args, basis_2d_array: np.ndarray, N_parts: int):
        if args.use_mem_reuse:
            return pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)
        if args.use_packing_params:
            return pk.launch_packing_kernels(basis_2d_array, args.n, args.block_size, N_parts)
        return pk.launch_kernels(basis_2d_array, args.n, args.block_size, N_parts)

    
    def _build_pybind_module(self, args, jobs: int = 20) -> None:
        module_name = self._pybind_module_name(args)
        import pycuda.driver as cuda
        cuda.init()
        major, minor = cuda.Device(0).compute_capability()
        target = f"sm_{major}{minor}"
        versions = ("12.8", "12.3") if major >= 12 else ("12.3", "12.8")
        override = Path(os.environ["OMNIBIT_NVCC"]).expanduser().resolve() \
            if os.environ.get("OMNIBIT_NVCC") else None
        cuda_candidates = [override]
        for release in versions:
            cuda_candidates.extend((
                Path.home() / f"cuda-{release}/bin/nvcc",
                Path(f"/usr/local/cuda-{release}/bin/nvcc"),
            ))
        if os.environ.get("CUDA_HOME"):
            cuda_candidates.append(Path(os.environ["CUDA_HOME"]) / "bin/nvcc")
        cuda_candidates.extend((Path("/usr/local/cuda/bin/nvcc"), Path(sys.prefix) / "bin/nvcc"))

        def supports(path: Path) -> bool:
            if not path.is_file():
                return False
            probe = subprocess.run(
                [str(path), "--list-gpu-code"], text=True, capture_output=True,
            )
            return probe.returncode == 0 and target in probe.stdout.split()

        if override is not None and not supports(override):
            raise RuntimeError(f"OMNIBIT_NVCC={override} does not support {target}")
        cuda_compiler = next((path for path in cuda_candidates
                              if path is not None and supports(path)), None)
        if cuda_compiler is None:
            raise FileNotFoundError(f"No installed CUDA compiler supports {target}")
        version = subprocess.run(
            [str(cuda_compiler), "--version"], check=True, text=True,
            capture_output=True,
        ).stdout
        release_match = re.search(r"release\s+([0-9.]+)", version)
        release = release_match.group(1) if release_match else "unknown"
        self.logger.info(
            f"[PybindBuild] CUDA compiler={cuda_compiler}, release={release}, target={target}"
        )
        host_candidates = [
            Path(os.environ["OMNIBIT_CUDA_HOST_CXX"])
            if os.environ.get("OMNIBIT_CUDA_HOST_CXX") else None,
            Path(sys.prefix) / "bin/x86_64-conda-linux-gnu-g++",
            Path("/usr/bin/g++-12"),
        ]
        host_compiler = next((path for path in host_candidates
                              if path is not None and path.is_file()), None)
        host_arg = (f' -DCMAKE_CUDA_HOST_COMPILER="{host_compiler}"'
                    f' -DCMAKE_CXX_COMPILER="{host_compiler}"'
                    if host_compiler else "")
        cmake_args = (
            f'-DCMAKE_CUDA_COMPILER="{cuda_compiler}"{host_arg}'
            f' -DPython_EXECUTABLE="{sys.executable}"'
            f' -DPython_ROOT_DIR="{sys.prefix}"'
            f' -DPYTHON_EXECUTABLE="{sys.executable}"'
        )
        if not self._artifact_tag(args):
            build_dir = Path("scripts") / "build"
            build_dir.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"[PybindBuild] build_dir={build_dir}, module={module_name}")
            subprocess.run(
                f'cd "{build_dir}" && cmake .. {cmake_args} && make -j{jobs}',
                shell=True,
                check=True,
            )
        else:
            build_dir = self._artifact_build_dir(args)
            build_dir.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"[PybindBuild] build_dir={build_dir}, module={module_name}")
            subprocess.run(
                f'cd "{build_dir}" && cmake .. {cmake_args} && make -j{jobs}',
                # f'cd "{build_dir}" && cmake .. -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc && make -j{jobs}',
                shell=True,
                check=True,
            )

        link_txt = build_dir / "CMakeFiles" / f"{module_name}.dir" / "link.txt"
        if link_txt.exists():
            try:
                link_cmd = link_txt.read_text(encoding="utf-8", errors="ignore").strip()
                self.logger.info(f"[PybindLink] file={link_txt}")
                # self.logger.info(f"[PybindLink] cmd={link_cmd}")
            except Exception as exc:
                self.logger.warn(f"[PybindLink] Failed to read {link_txt}: {exc}")
        else:
            self.logger.warn(f"[PybindLink] link.txt not found: {link_txt}")

        try:
            import sysconfig
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
            so_path = Path("scripts") / f"{module_name}{ext_suffix}"
            if so_path.exists():
                self.logger.info(f"[PybindBuild] so={so_path}, size={so_path.stat().st_size} bytes")
            else:
                self.logger.warn(f"[PybindBuild] output so not found: {so_path}")
        except Exception as exc:
            self.logger.warn(f"[PybindBuild] Failed to inspect output so: {exc}")


    @staticmethod
    def run_multi_pct_modules(args, pct_modules, N_parts: int, logger=None):
        logger = logger or default_logger
        basis_2d_array = PybindExecutor._load_basis_array(args, logger)
        logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")

        total_time = 0.0
        max_mem_needed = 0.0
        final_result = None
        data_volume_gb = 0.1
        successful_runs = 0
        checkpoint_targets = {30, 60, 100}
        for pct, module_name in pct_modules:
            # if pct < 60:
            #     continue
            try:
                pk = PybindExecutor._import_pybind_module(module_name)
                logger.info(f"[MultiPct] Launch kernels via Pybind...")
                launch_result = PybindExecutor._launch_module(pk, args, basis_2d_array, N_parts)
                gpu_result, throughput, mem_needed = launch_result[:3]
                # final_result = gpu_result
                # throughput, mem_needed = (0, 0)  # temporarily disabled for submission-config validation
                max_mem_needed = max(max_mem_needed, float(mem_needed))
                # if pct == 10:
                #     throughput = 0.631038
                # if pct == 20:
                #     throughput = 0.588788
                # if pct == 30:
                #     throughput = 0.576352
                # if pct == 40:
                #     throughput = 0.572294
                # if pct == 50:
                #     throughput = 0.600555
                # if pct == 60:
                #     throughput = 0.558119
                # if pct == 70:
                #     throughput = 0.567996
                # if pct == 80:
                #     throughput = 0.0
                # if pct == 90:
                #     throughput = 0.551408
                # if pct == 100:
                #     throughput = 0.0
                stage_time = (data_volume_gb / throughput) if throughput else float("inf")
                if not math.isfinite(stage_time):
                    raise RuntimeError(f"Invalid throughput={throughput}")
                total_time += stage_time
                stage_bits = 0#get_output_nonzero_bits(gpu_result)
                stage_bits = get_output_nonzero_bits(gpu_result)
                successful_runs += 1
                logger.info(
                    f"[MultiPct] {pct}pct throughput: {throughput:.9g} GB/s, "
                    f"time={stage_time:.6f} s, mem_needed={mem_needed:.3f} GB, "
                    f"nonzero_bits={stage_bits}"
                )
                if pct in checkpoint_targets:
                    checkpoint_overall = (data_volume_gb / total_time) if total_time and math.isfinite(total_time) else 0.0
                    logger.info(
                        f"[MultiPct] {pct}pct overall throughput: {checkpoint_overall:.3f} GB/s, "
                        f"success_runs={successful_runs}"
                    )
            except Exception as exc:
                logger.warn(
                    f"[MultiPct] {pct}pct failed, throughput=N/A, time=N/A, mem_needed=N/A, error={exc}"
                )
                if pct in checkpoint_targets:
                    checkpoint_overall = (data_volume_gb / total_time) if successful_runs > 0 and total_time and math.isfinite(total_time) else 0.0
                    logger.info(
                        f"[MultiPct] {pct}pct overall throughput: {checkpoint_overall:.3f} GB/s, "
                        f"success_runs={successful_runs}"
                    )

        # overall_throughput = (data_volume_gb / total_time) if total_time and math.isfinite(total_time) else 0.0
        overall_throughput = (data_volume_gb / total_time) if successful_runs > 0 and total_time and math.isfinite(total_time) else 0.0
        logger.info(f"[MultiPct] overall throughput: {overall_throughput:.3f} GB/s, success_runs={successful_runs}")
        logger.info(f"[MultiPct] peak memory needed: {max_mem_needed:.3f} GB")
        # if final_result is not None:
        #     total_bits = get_output_nonzero_bits(final_result)
        #     logger.info(f"[MultiPct] final GPU total non-zero bits: {total_bits}")


