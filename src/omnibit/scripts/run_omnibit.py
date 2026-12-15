#!/usr/bin/env python3
import sys
from pathlib import Path

# Ensure project root takes precedence over scripts/ to avoid name collisions
# like scripts/common vs common.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))
    
import numpy as np
import torch
from utils.io_utils import BasisReader
from utils.io_utils import get_output_nonzero_bits, read_basis_from_dir
from frontend.pablo_parser import PabloParser
from scheduler.baseline_scheduler import BaselineScheduler
from codegen.cuda_codegen import CUDACodeGen
from runtime.pybind_executor import PybindExecutor
from scheduler.fused_scheduler import FusedScheduler
from analysis.program_dependent_graph import PDGBuilder
from analysis.control_flow_graph import CFGBuilder
from analysis.liveness import LivenessAnalyzer
from utils.logger import default_logger, colorize
from utils.bitstream_intervals import BitstreamIntervals
from analysis.ilp_exporter import build_ilp_inputs, save_ilp_inputs
from scripts.ILP_solver import KernelFusionILPSolver
from passes.mem_io_allocation_pass import MemIOAllocationPass
from passes.interleaved_shift_and_pass import InterleavedShiftAndRewritePass
from passes.sync_partition_pass import SyncPartitionPass, SyncMinSpillPass
from scripts.ILP_solver import SimplePerfILPSolver
import json
import argparse
import math
import copy
import csv



def parse_cli():
    p = argparse.ArgumentParser(description='gParBit runner')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/Brill/code_0_sample_186.pablo', help='Path to Pablo IR file')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/CAV/code_0_sample_10.pablo', help='Path to Pablo IR file')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/TCP/code_0_sample_100_pct_1.pablo', help='Path to Pablo IR file')
    p.add_argument('--ir', default='../BitGen/.tmp1/samples/Brill/code_0_sample_10_pct.pablo', help='Path to Pablo IR file')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/CAV/code_0_sample_20_pct_1.pablo', help='Path to Pablo IR file')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/CAV/code_0_min_single_11.pablo', help='Path to Pablo IR file')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/Brill/code_0_min_single_18.pablo', help='Path to Pablo IR file')
    # p.add_argument('--ir', default='../BitGen/.tmp1/samples/Brill/split/code_0.pablo', help='Path to Pablo IR file')
    p.add_argument('--basis_dir', default='../BitGen/.basis/Brill', help='Directory containing basis files')
    # p.add_argument('--ir', default='/home/zlwu/workspace/bitstream/.tmp/code_0.pablo', help='Path to Pablo IR file')
    # p.add_argument('--basis_dir', default='/home/zlwu/workspace/bitstream/', help='Directory containing basis files')
    
    p.add_argument('--backend', choices=['pycuda', 'cudabindings', 'cupy', 'pybind'], default='pybind')
    p.add_argument('--n', type=int, default=3125000, help='# words in the bitstreams')
    p.add_argument('--block_size', type=int, default=128, help='block size in CUDA kernel launches')
    p.add_argument('--niters', type=int, default=1, help='number of iterations for each CTA execution')
    p.add_argument('--recompile', action='store_true', help='Whether to recompile the CUDA kernels with pybind')
    p.add_argument('--use_ncu', action='store_true', help='Whether to use ncu to profile the CUDA kernels')
    p.add_argument('--use_cudagraph', action='store_true', help='Whether to use CUDA graph for execution')
    p.add_argument('--input_format', choices=['text','binary'], default='text', help='basis input format: text (octal per-line) or binary (raw uint32)')
    p.add_argument("--verbose", action="store_true", help="Print extra analysis information")
    p.add_argument('--prof_all_split', action='store_true', help='Profile all-split scheduler separately')
    p.add_argument('--prof_base_fuse', action='store_true', help='Profile baseline and fused schedulers separately')
    p.add_argument('--prof_reshed_fuse', action='store_true', help='Profile different fusion strategies separately')
    p.add_argument('--prof_all_fuse', action='store_true', help='Profile all-fused scheduler separately')
    p.add_argument('--split_first', action='store_true', help='Whether to split the first kernel from fused kernels')
    p.add_argument('--test_prefix', type=int, default=3125000, help='Prefix n for testing fused kernel generation')
    p.add_argument('--ilp_register_budget', type=float, default=64.0, help='Per-kernel register budget for ILP solver')
    p.add_argument('--app', type=str, default='Brill', help='Application name for logging purposes')
    p.add_argument('--prof_mem_alloc', action='store_true', help='Profile memory allocation only for reduction experiment')
    p.add_argument('--use_mem_reuse', action='store_true', help='Whether to use memory reuse optimization')
    p.add_argument('--use_sync_pass', action='store_true', help='Whether to use sync-aware layering pass')
    p.add_argument('--use_interleaved_rewrite_pass', action='store_true', help='Rewrite interleaved >> & chains')
    p.add_argument('--use_packing_params', action='store_true', help='Use packing parameters for memory allocation')
    p.add_argument('--use_rebalance', action='store_true', help='Use rebalance optimization in sync partitioning')
    p.add_argument('--use_adaptive_cc_store', action='store_true', help='Use adaptive CC store optimization in codegen')
    p.add_argument('--cc_adaptive_mode', choices=['use_model', 'all', 'None'], default='None', help='Adaptive CC store mode: use_model / all / none')
    p.add_argument('--cc_basis_load_threshold', type=float, default=None, help='Override CC_BASIS_LOAD_THRESHOLD used by adaptive CC load replacement')
    p.add_argument('--opt3_chain_eta', type=float, default=None, help='Override OPT3 chain eta used by resolve_opt3_chain_eta')
    p.add_argument('--compile_only', action='store_true', help='only compile')
    p.add_argument('--pybind_module_name', default='pybinded_kernels2', help='Unique pybind module name')
    p.add_argument('--pybind_artifact_tag', default=None, help='Unique generated-source and build-directory tag')
    
    p.add_argument('--prof_app_stats', action='store_true', help='Parse IR and report app-level operation statistics only')
    p.add_argument('--app_stats_csv', default='', help='Optional CSV path for app-level IR statistics output')
    p.add_argument('--prof_motivation_rewrite', action='store_true', help='Collect rewrite chain-instruction motivation stats only')
    p.add_argument('--prof_motivation_cc_load_store', action='store_true', help='Collect CC load/store motivation stats only')
    
    p.add_argument('--run_10pct', action='store_true', help='Compile and run 10 percent IR only')
    p.add_argument('--run_30pct', action='store_true', help='Compile and run 10/20/30 percent IRs sequentially')
    p.add_argument('--run_60pct', action='store_true', help='Compile and run 10/20/30/40/50/60 percent IRs sequentially')
    p.add_argument('--run_100pct', action='store_true', help='Compile and run 10..100 percent IRs sequentially')
    p.add_argument(
        '--run_precompiled_multi_pct', action='store_true',
        help='Run previously compiled 10..100 percent pybind modules without recompiling',
    )
    
    p.add_argument('--mem_reuse_include_cc', action='store_true', help='Include CC__ variables in memory-reuse slot analysis')
    p.add_argument('--report_kernel_count', action='store_true', help='report selected compiler kernel count without codegen/build/run')
    return p.parse_args()

def _get_total_gpu_memory_bytes() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    return int(torch.cuda.get_device_properties(0).total_memory)

import os
import re

def _extract_pctid_from_ir(ir_path: str) -> str:
    m = re.search(r"sample_(\d+)_pct", str(ir_path))
    return m.group(1) if m else ""


def _resolve_app_name(args) -> str:
    app_name = str(getattr(args, "app", "") or "").strip()
    if app_name:
        return app_name
    ir_text = str(getattr(args, "ir", "") or "")
    m = re.search(r"/samples/([^/]+)/", ir_text)
    if m:
        return m.group(1)
    return "unknown"


def _sanitize_name(text: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", text.strip())
    return cleaned or "unknown"




def _run_single_ir(args):
    logger = default_logger
    os.environ["DEPENBIT_APP_NAME"] = str(getattr(args, "app", "") or "")
    os.environ["DEPENBIT_PCTID"] = _extract_pctid_from_ir(str(getattr(args, "ir", "") or ""))
    if args.app:
        logger.info(f"===== Running app: {args.app} =====")
    
    print("===== Parsing IR =====")
    parser = PabloParser()
    instrs = parser.parse(args.ir)
    if args.prof_app_stats:
        _print_ir_program_stats(args, instrs, logger)
        return
    
    # =============================================================================
    # Baseline
    # =============================================================================
    print("===== Baseline Scheduler =====")
    baseline = BaselineScheduler(logger=logger)
    baseline_kernels = baseline.schedule(instrs)
    # baseline.print_kernels(baseline_kernels)
    kernels = baseline_kernels
    print("===== PDG Construction =====")
    pdg = PDGBuilder(logger=logger)
    succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr = pdg.build(instrs)
    pdg_tuple = (succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr)
    # pdg_tuple = (succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr)
    # pdg.print_pdg(topo_order, succs)
    # pdg.export_cc_dependency_pdf("cc_dep_graph")
    print("===== CFG Construction =====")
    cfg = CFGBuilder(logger=logger)
    cfg_succs = cfg.build_instr_level_cfg(instrs)

    # pdg.export_dot_file("pdg.dot", topo_order, succs)

    print("===== Liveness Analysis =====")
    live = LivenessAnalyzer(logger=logger)
    # live_ctx = live.analyze(instrs, succs)
    live_ctx = live.analyze(instrs, cfg_succs=cfg_succs)
    # live.print_liveness(instrs)
    
    # with open("microbench/microbench_config.json") as f:
    #     microbench_cfg = json.load(f)

    print("===== Fused Scheduler =====")
    fused_sched = FusedScheduler(logger=logger)
    fuse_instrs = copy.deepcopy(instrs)
    fused_kernels = fused_sched.schedule(fuse_instrs, pdg_data=pdg_tuple, liveness_ctx=live_ctx)

    # if args.prof_reshed_fuse:
    fuse_reschedule_instrs = copy.deepcopy(instrs)
    fused_reschedule_kernels = fused_sched.schedule(
        fuse_reschedule_instrs,
        pdg_data=pdg_tuple,
        liveness_ctx=live_ctx,
        reschedule=True,
        fusion_strategy="opt2",
    )
    
    # if args.prof_all_fuse:
    # if not (args.prof_mem_alloc and args.app == "Yara"):
    fuse_all_instrs_copy = copy.deepcopy(instrs)
    fused_all_kernels = fused_sched.schedule(
        fuse_all_instrs_copy,
        pdg_data=pdg_tuple,
        liveness_ctx=live_ctx,
        reschedule=True,
        fusion_strategy="fuse_all",
    )

    
    '''
    ilp_data = build_ilp_inputs(
        instrs,
        succs=None,
        preds=None,
        cfg_succs=None,  # skip control edges for ILP PDG; use data deps only
        sync_mode="barrier",
        microbench_config=None,
        live_ctx=live_ctx,
    )
    ilp_data["live_ctx"] = live_ctx
    
    # PDG sanity check: list sync/global_scan nodes and some incident edges, and full print via builder
    try:
        instr_map = {ins["idx"]: ins for ins in ilp_data.get("instr_list", []) if ins.get("idx") is not None}
        sync_ids = set(ilp_data.get("sync_nodes", []))
        gs_ids = {i for i, ins in instr_map.items() if "GLOBAL_SCAN" in (ins.get("op_detail", "") or "").upper()}
        logger.info(f"[PDG] sync nodes (first 10): {sorted(sync_ids)[:10]}{'...' if len(sync_ids) > 10 else ''}")
        logger.info(f"[PDG] global_scan nodes (first 10): {sorted(gs_ids)[:10]}{'...' if len(gs_ids) > 10 else ''}")
        sample_edges = [
            (u, v) for (u, v) in ilp_data.get("pdg_edges", [])
            if u in sync_ids or v in sync_ids or u in gs_ids or v in gs_ids
        ][:10]
        for u, v in sample_edges:
            uop = instr_map.get(u, {}).get("op_detail", "")
            vop = instr_map.get(v, {}).get("op_detail", "")
            logger.info(f"[PDG] edge {u}({uop}) -> {v}({vop})")

        # reuse builder from ilp_data to print PDG
        dbg_builder = ilp_data.get("dbg_builder")
        if dbg_builder is not None and hasattr(dbg_builder, "print_pdg"):
            dbg_builder.print_pdg(max_nodes=20)
    except Exception as exec:
        logger.warn(f"[PDG] sanity-check failed: {exec}")

    simple_solver = SimplePerfILPSolver(ilp_data, 
                                        max_registers=64, 
                                        logger=logger,
                                        enable_reg_constraint=True,
                                    )
    # assign_simple, obj_simple = simple_solver.solve()
    # logger.info(f"[SimpleILP] total_time={obj_simple:.3f}, assignment size={len(assign_simple)}")
    
    # Verify baseline and opt2 assignments (if available)
    try:
        baseline_assign = assignment_from_kernels(baseline_kernels)
        ok_base, issues_base = simple_solver.verify_assignment(baseline_assign)
        if ok_base:
            logger.info("[SimpleILP] Baseline assignment is feasible.")
        else:
            logger.warn(f"[SimpleILP] Baseline assignment violates constraints: {issues_base[:5]}")
    except Exception as exc:
        logger.warn(f"[SimpleILP] Failed to verify baseline assignment: {exc}")

    # try:
    #     opt2_assign = assignment_from_kernels(fused_reschedule_kernels)
    #     ok_opt, issues_opt = simple_solver.verify_assignment(opt2_assign)
    #     if ok_opt:
    #         logger.info("[SimpleILP] Opt2 assignment is feasible.")
    #     else:
    #         logger.warn(f"[SimpleILP] Opt2 assignment violates constraints: {issues_opt[:5]}")
    # except Exception as exc:
    #     logger.warn(f"[SimpleILP] Failed to verify opt2 assignment: {exc}")
    '''
    '''
    try:
        ilp_solver = KernelFusionILPSolver(
            instr_list=ilp_data["instr_list"],
            pdg_edges=ilp_data["pdg_edges"],
            sync_nodes=ilp_data.get("sync_nodes", []),
            advance_info=ilp_data.get("advance_barriers", {}),
            matchstar_phases=ilp_data.get("matchstar_phases", {}),
            reg_costs={},
            live_ranges=ilp_data.get("live_ranges", []),
            spill_edges=ilp_data.get("spill_edges", []),
            max_registers=args.ilp_register_budget,
            max_kernel_id=len(instrs),
            microbench_config_path="microbench/microbench_config.json",
        )
        base_assign = assignment_from_kernels(baseline_kernels)
        ok, issues = ilp_solver.verify_assignment(base_assign)
        if ok:
            logger.info(colorize("Baseline scheduler assignment is ILP-feasible.", "green"))
        else:
            logger.warn(colorize(f"Baseline assignment violates constraints: {issues[:5]}", "yellow"))

        opt_assign = assignment_from_kernels(fused_reschedule_kernels)
        ok_opt, issues_opt = ilp_solver.verify_assignment(opt_assign)
        if ok_opt:
            logger.info(colorize("Opt2 fused assignment is ILP-feasible.", "green"))
        else:
            logger.warn(colorize(f"Opt2 assignment violates constraints: {issues_opt[:5]}", "yellow"))
    
        ilp_status = ilp_solver.solve()
        logger.info(f"ILP solver status: {ilp_status}")
        if ilp_status in {"Optimal", "Integer Feasible"}:
            assignment = ilp_solver.extract_assignment()
            preview = sorted(assignment.items())[:10]
            logger.info(f"ILP assignment preview (idx->kernel): {preview}")
        else:
            logger.warn("ILP solver did not reach optimal solution; skipping assignment dump.")
    except Exception as ilp_exc:  # pragma: no cover - diagnostic only
        logger.warn(f"ILP solver failed: {ilp_exc}")
    '''
    # return
    # '''
    # import pycuda.driver as cuda
    # cuda.init()
    # dev = cuda.Device(0)
    # total_mem = dev.total_memory()  # bytes
    total_mem = _get_total_gpu_memory_bytes()
    print(f"GPU Total Memory: {total_mem} bytes")
    
    # return
    # read basis
    # default_logger.info(f"Reading basis from {args.basis_dir} format={args.input_format} n={args.n}")
    # basis_tensors = read_basis_from_dir(args.basis_dir, args.input_format, args.n)
    # basis_host = [t.cpu().numpy() for t in basis_tensors]
    # basis_2d_array = np.vstack(basis_host)
    # # precompute bitcount table
    # BITCOUNT_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    # default_logger.info(f"use_ncu: {args.use_ncu}, backend: {args.backend}")

    if args.backend == "pybind":

        codegen = CUDACodeGen(args.n, gpu_memory_bytes=total_mem, logger=logger)
        cg = codegen.generate_all_kernels([inst for s in kernels for inst in s], args.block_size)
        # codegen.generate_python_code(cg["kernels"], args)
        build_dir = Path("build")
        build_dir.mkdir(parents=True, exist_ok=True)
        cu_path = build_dir / "generated_kernels.cu"
        N_parts = math.ceil(args.n / (args.block_size * args.niters))

        pybind_exec = PybindExecutor(
            codegen=codegen,
            build_dir=build_dir,
            cu_path=cu_path,
            total_mem=total_mem,
            logger=logger,
        )
        pybind_exec.run(
            args=args,
            cg=cg,
            # basis_2d_array=basis_2d_array,
            # bitcount_table=BITCOUNT_TABLE,
            instrs=instrs,
            pdg_data=pdg_tuple,
            cfg=cfg,
            live=live,
            live_ctx=live_ctx,
            N_parts=N_parts,
            fused_kernels=fused_kernels,
            fused_reschedule_kernels=fused_reschedule_kernels,
            fused_all_kernels=fused_all_kernels,
        )
        
    else:
        from runtime.executor import Executor

        default_logger.info(f"Reading basis from {args.basis_dir} format={args.input_format} n={args.n}")
        basis_tensors = read_basis_from_dir(args.basis_dir, args.input_format, args.n)
        basis_host = [t.cpu().numpy() for t in basis_tensors]
        # execute
        executor = Executor(backend_name=args.backend)
        executor.run(cg['cuda_source'], cg['kernels'], basis_host, args.n, cu_name = cu_path.name)


def assignment_from_kernels(kernels):
    mapping = {}
    for kid, kernel in enumerate(kernels):
        for inst in kernel:
            idx = getattr(inst, "idx", None)
            if idx is None:
                continue
            mapping[idx] = kid
    return mapping


def _selected_multi_pct_targets(args):
    selected = []
    if args.run_10pct:
        selected.append([10])
    if args.run_30pct:
        selected.append([10, 20, 30])
    if args.run_60pct:
        selected.append([10, 20, 30, 40, 50, 60])
    if args.run_100pct:
        selected.append([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    if len(selected) > 1:
        raise ValueError("Only one of --run_30pct/--run_60pct/--run_100pct can be set")
    return selected[0] if selected else None


# def _module_name_for_pct(pct: int) -> str:
#     return f"pybinded_kernels_{pct}pct"
def _module_name_for_pct(pct: int, app_name: str) -> str:
    return f"pybinded_kernels_{_sanitize_name(app_name)}_{pct}pct"


def _resolve_ir_for_pct(ir_path: str, pct: int) -> Path:
    base_path = Path(ir_path)
    parent = base_path.parent
    candidates = [
        parent / f"code_0_sample_{pct}_pct.pablo",
    ]
    if base_path.exists():
        stem = base_path.stem
        candidates.append(base_path.with_name(f"{stem}_{pct}_pct{base_path.suffix}"))
    for candidate in candidates:
        if candidate.exists():
            return candidate

    globs = [
        f"*_{pct}_pct.pablo",
    ]
    for pattern in globs:
        matches = sorted(parent.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Cannot find IR for {pct}pct under {parent}")


def _collect_ir_program_stats(instrs):
    stats = {
        "and": 0,
        "or": 0,
        "not": 0,
        "xor": 0,
        "advance": 0,
        "addition": 0,
        "matchstar": 0,
        "total_instrs": len(instrs),
    }
    for ins in instrs:
        rhs = str(getattr(ins, "rhs", "") or "")
        if "pablo.MatchStar" in rhs:
            stats["matchstar"] += 1
            stats["and"] += 1
            stats["or"] += 1
            stats["not"] += 1
            stats["xor"] += 1
            stats["addition"] += 1
            continue
        if "pablo.Advance" in rhs:
            stats["advance"] += 1
        if "&" in rhs:
            stats["and"] += rhs.count("&")
        if "|" in rhs:
            stats["or"] += rhs.count("|")
        if "~" in rhs:
            stats["not"] += rhs.count("~")
        if "^" in rhs:
            stats["xor"] += rhs.count("^")
        stats["addition"] += rhs.count("+")
    return stats


def _print_ir_program_stats(args, instrs, logger) -> None:
    stats = _collect_ir_program_stats(instrs)
    row = {
        "app": str(getattr(args, "app", "") or ""),
        "ir_path": str(getattr(args, "ir", "") or ""),
        "input_size": str(getattr(args, "n", "") or ""),
        "total_instrs": stats["total_instrs"],
        "matchstar": stats["matchstar"],
        "and": stats["and"],
        "or": stats["or"],
        "not": stats["not"],
        "xor": stats["xor"],
        "advance": stats["advance"],
        "addition": stats["addition"],
    }
    logger.info(
        "[AppStats] "
        f"app={row['app']} ir={row['ir_path']} "
        f"total_instrs={stats['total_instrs']} matchstar={stats['matchstar']} "
        f"and={stats['and']} or={stats['or']} not={stats['not']} xor={stats['xor']} "
        f"advance={stats['advance']} addition={stats['addition']}"
    )
    csv_path = str(getattr(args, "app_stats_csv", "") or "").strip()
    if csv_path:
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(row.keys())
        write_header = True
        if out_path.exists():
            try:
                first_line = out_path.read_text(encoding="utf-8").splitlines()[:1]
                if first_line and first_line[0].split(",") == fieldnames:
                    write_header = False
            except Exception:
                write_header = True
        with out_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)



def main():
    # print(f'当前版本: {torch.__version__}')
    args = parse_cli()
    if args.run_precompiled_multi_pct:
        if any((args.run_10pct, args.run_30pct, args.run_60pct, args.run_100pct)):
            raise ValueError(
                "--run_precompiled_multi_pct cannot be combined with --run_*pct"
            )
        if args.backend != "pybind":
            raise ValueError("Precompiled multi-percent mode requires --backend pybind")
        app_name = _resolve_app_name(args)
        pct_modules = [
            (pct, _module_name_for_pct(pct, app_name))
            for pct in range(10, 101, 10)
        ]
        N_parts = math.ceil(args.n / (args.block_size * args.niters))
        PybindExecutor.run_multi_pct_modules(
            args=args,
            pct_modules=pct_modules,
            N_parts=N_parts,
            logger=default_logger,
        )
        return
    multi_pct_targets = _selected_multi_pct_targets(args)
    if not multi_pct_targets:
        _run_single_ir(args)
        return

    if args.backend != "pybind":
        raise ValueError("Multi-percent run modes currently require --backend pybind")

    compiled_modules = []
    app_name = _resolve_app_name(args)
    app_tag = _sanitize_name(app_name)
    for pct in multi_pct_targets:
        # if pct != 60 and pct != 10 and pct != 20 and pct != 30 and pct != 40:
        #     continue
        run_args = copy.deepcopy(args)
        run_args.ir = str(_resolve_ir_for_pct(args.ir, pct))
        run_args.pybind_module_name = _module_name_for_pct(pct, app_name)
        run_args.compile_only = True
        run_args.pybind_artifact_tag = f"multi_pct_{app_tag}_{pct}"
        default_logger.info(
            f"[MultiPct] compiling {pct}pct IR: {run_args.ir} -> scripts.{run_args.pybind_module_name}"
        )
        _run_single_ir(run_args)
        compiled_modules.append((pct, run_args.pybind_module_name))

    N_parts = math.ceil(args.n / (args.block_size * args.niters))
    PybindExecutor.run_multi_pct_modules(
        args=args,
        pct_modules=compiled_modules,
        N_parts=N_parts,
        logger=default_logger,
    )


if __name__ == '__main__':
    import time

    _t0 = time.time()
    main()
    _elapsed_min = (time.time() - _t0) / 60.0
    default_logger.info(f"[OmniBit] End-to-end time: {_elapsed_min:.3f} min")
