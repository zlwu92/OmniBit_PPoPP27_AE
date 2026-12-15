from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
from collections import defaultdict
from utils.ir_types import OpType
from pathlib import Path
import re
from utils.logger import default_logger
from codegen.cuda_snippets import (
    header_includes_block,
    cuda_macro_block,
    gpu_timer_struct,
    _emit_fused_kernel_prologue,
    _collect_idents,
    _collect_basis_indices,
    _translate_advance_in_expr,
    _is_matchstar,
    _is_advance,
    _strip_semicolon,
    allocate_basis_block,
    scan_setup_block,
    final_output_debug_block,
    pybind_includes_block,
    BASIS_RE,
    IDENT_RE,
    ADVANCE_RE,
    MATCHSTAR_RE,
)

from datetime import datetime
from codegen.codegen_shft_rewrite_no_cc import generate_fused_rewrite_kernels_with_no_cc_store
timestamp = datetime.now().strftime("%Y%m%d_")

class CodeGenShiftRewrite:
    """
    A class to handle shift rewrite code generation.
    """
    
    def __init__(self, *args, **kwargs) -> None:
        self._mem_reuse_summary: Dict[str, Any] = {}
        self.blocksize: int = 128
        super().__init__(*args, **kwargs)

    def _emit_append_store_kernel(
                                self,
                                group_idx: int,
                                instrs: List[object],
                                generated_dependent_matchstar: Set(),
                                use_mem_reuse: bool,
                                use_zero_skip: bool = False,
                                use_rebalance: bool = False,
                            ) -> tuple[str, Dict[str, Any]]:
        """Emit a single kernel using the append-store-to-compute rewrite path."""
        def _order_instrs_by_deps(items: List[object]) -> List[object]:
            lhs_to_inst: Dict[str, object] = {}
            for inst in items:
                lhs = getattr(inst, "lhs", "") or ""
                if lhs:
                    lhs_to_inst[lhs] = inst

            idx_map = {id(inst): i for i, inst in enumerate(items)}
            indeg: Dict[object, int] = {inst: 0 for inst in items}
            succs: Dict[object, Set[object]] = {inst: set() for inst in items}
            for inst in items:
                rhs = _strip_semicolon(getattr(inst, "rhs", ""))
                idents = _collect_idents(rhs)
                for name in idents:
                    if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                        continue
                    if BASIS_RE.match(name):
                        continue
                    dep = lhs_to_inst.get(name)
                    if dep is None or dep is inst:
                        continue
                    if inst not in succs[dep]:
                        succs[dep].add(inst)
                        indeg[inst] += 1

            ready = [inst for inst, d in indeg.items() if d == 0]
            ready.sort(key=lambda x: idx_map.get(id(x), 0))
            ordered: List[object] = []
            while ready:
                cur = ready.pop(0)
                ordered.append(cur)
                for nxt in succs[cur]:
                    indeg[nxt] -= 1
                    if indeg[nxt] == 0:
                        ready.append(nxt)
                if ready:
                    ready.sort(key=lambda x: idx_map.get(id(x), 0))

            if len(ordered) != len(items):
                return items
            return ordered

        # for inst in instrs:
        #     rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        #     lhs = getattr(inst, "lhs", "")
        #     if use_rebalance is False and group_idx == 2:
        #         print(f"kernel {group_idx}: {lhs} = {rhs}")
        #     if use_rebalance is True and group_idx == 11:
        #         print(f"kernel {group_idx}: {lhs}= {rhs}")

        ordered_instrs = _order_instrs_by_deps(instrs)
        fused_kname = f'memory_reuse_fused_kernel_{group_idx}'
        used_basis_set: Set[int] = set()
        other_inputs: Set[str] = set()
        global_outputs: Set[str] = set()
        ordered_outputs = {}
        matchstar_outputs: List[str] = []
        matchstar_inputs: List[str] = []
        dependent_matchstar_deps: Dict[str, Dict] = {}
        dependent_matchstar_inputs: Set[str] = set()
        for inst in ordered_instrs:
            rhs = getattr(inst, "rhs", "")
            io = getattr(inst, "kernel_io", None) or {}
            if _is_matchstar(rhs):
                lhs = getattr(inst, "lhs", None)
                if lhs and lhs not in matchstar_outputs:
                    matchstar_outputs.append(lhs)
                matchstar_inputs.append(io.get("inputs", []))
            deps = io.get("matchstar_deps", [])
            for dep in deps or []:
                dep_key = dep.get("output") or dep.get("var")
                if dep_key:
                    dependent_matchstar_deps[dep_key] = dep
            inputs = io.get("inputs", {})
            for name, storage in inputs.items():
                if storage != "global":
                    continue
                basis_match = BASIS_RE.match(name)
                if basis_match:
                    used_basis_set.add(int(basis_match.group(1)))
                    continue
                # print(f"DEBUG: kernel {group_idx}, found other input {name} with storage {storage}")
                other_inputs.add(name)
            output_storage = io.get("output", "global")
            lhs = getattr(inst, "lhs", None)
            if lhs and output_storage == "global":
                global_outputs.add(lhs)
                ordered_outputs[lhs] = inst.idx
            if not io:
                stripped_rhs = _strip_semicolon(rhs)
                used_basis_set |= set(_collect_basis_indices(stripped_rhs))
            matchstar_deps = io.get("matchstar_deps", []) or []
            if matchstar_deps:
                matchstar_dep_inputs = [
                    list(dep.get("inputs") or dep.get("args", []))
                    for dep in matchstar_deps
                ]
                for inputs in matchstar_dep_inputs:
                    dependent_matchstar_inputs.add(inputs[0])
                    dependent_matchstar_inputs.add(inputs[1])

        param_list: List[str] = []
        for b in sorted(used_basis_set):
            param_list.append(f'uint32_t* basis{b}')
        for name in sorted(other_inputs):
            param_list.append(f'uint32_t* {name}_buf')
        for name in sorted(global_outputs):
            if name in other_inputs:
                continue
            param_list.append(f'uint32_t* {name}_buf')
        for inputs in matchstar_inputs:
            for name in inputs.keys():
                if f"uint32_t* {name}_buf" not in param_list:
                    param_list.append(f'uint32_t* {name}_buf')
        for name in sorted(dependent_matchstar_inputs):
            if f"uint32_t* {name}_buf" not in param_list:
                param_list.append(f'uint32_t* {name}_buf')

        param_list.append('uint32_t n')
        param_list.append('uint32_t kernel_idx')
        param_list.append('uint32_t W')
        matchstar_dep_outputs_list = []
        for dep_name in sorted(dependent_matchstar_deps):
            param_list.append(f'GPState* d_blk_carrys_{dep_name}')
            matchstar_dep_outputs_list.append(f"d_blk_carrys_{dep_name}")
        for ms in matchstar_outputs:
            param_list.append(f'GPState* d_blk_carrys_{ms}')

        fused_body = _emit_fused_kernel_prologue(fused_kname, param_list)

        declared_vars: Set[str] = set()
        advance_inputs: Set[str] = set()
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            stripped_rhs = _strip_semicolon(rhs)
            idents = _collect_idents(stripped_rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if _is_advance(rhs):
                    advance_inputs.add(name)

        preload_lines: List[str] = []
        advance_init_lines: List[str] = []
        advance_src_exprs: Dict[str, tuple[str, str]] = {}
        all_lhs: Set[str] = {getattr(inst, "lhs", "") for inst in instrs if getattr(inst, "lhs", "")}
        # Collect all CC inputs up front. Direct CC uses always map to tp0; non-zero
        # offsets only arise from Advance(CC__*, k).
        cc_inputs_seen: Set[str] = set()
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if name.startswith("CC__"):
                    cc_inputs_seen.add(name)
            io = getattr(inst, "kernel_io", None) or {}
            for dep in io.get("matchstar_deps", []) or []:
                for name in list(dep.get("inputs") or dep.get("args", [])):
                    if isinstance(name, str) and name.startswith("CC__"):
                        cc_inputs_seen.add(name)
        for b in sorted(used_basis_set):
            preload_lines.append(f'        uint32_t basis{b}_val = basis{b}[tid];')
            declared_vars.add(f'basis{b}_val')
        matchstar_input_names: Set[str] = set()
        for ms_inputs in matchstar_inputs:
            if isinstance(ms_inputs, dict):
                matchstar_input_names.update(ms_inputs.keys())
        for name in sorted(other_inputs):
            dep_meta = dependent_matchstar_deps.get(name)
            if dep_meta is None:
                if name in cc_inputs_seen:
                    continue
                if name not in advance_inputs:
                    preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 1')
                    declared_vars.add(name)
                if name in matchstar_input_names and name not in declared_vars:
                    # print(f"[CodeGenShiftRewrite] kernel {group_idx}: adding matchstar input preload for {name}")
                    preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 2')
                    declared_vars.add(name)
        # self.logger.debug(f"[CodeGenShiftRewrite] kernel {group_idx}: {matchstar_inputs=}")
        # self.logger.debug(f"[CodeGenShiftRewrite] kernel {group_idx}: {other_inputs=}")
        extra_preload: Set[str] = set()
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            if _is_advance(rhs) or _is_matchstar(rhs):
                continue
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if name in all_lhs:
                    continue
                extra_preload.add(name)
        for name in sorted(extra_preload):
            if name in declared_vars:
                continue
            if name.startswith("CC__"):
                continue
            preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 3')
            declared_vars.add(name)

        # Predeclare normal-expression outputs so we only assign later.
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            lhs = getattr(inst, "lhs", "")
            # if use_rebalance is False and group_idx == 2:
            #     print(f"kernel {group_idx}: {lhs} = {rhs}")
            # if use_rebalance is True and group_idx == 11:
            #     print(f"kernel {group_idx}: {lhs}= {rhs}")
            if _is_advance(rhs) or _is_matchstar(rhs):
                continue
            if not lhs or lhs in declared_vars:
                continue
            # if use_rebalance is False and group_idx == 2:
            #     print(f"kernel {group_idx}: uint32_t {lhs}")
            # if use_rebalance is True and group_idx == 11:
            #     print(f"kernel {group_idx}: uint32_t {lhs}")
            preload_lines.append(f'        uint32_t {lhs} = 0;')
            declared_vars.add(lhs)

        def _cc_preload_var(src: str, offset: int) -> str:
            suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
            return f"{src}_t{suffix}"

        def _cc_idx_expr(offset: int) -> str:
            return f"tid - {offset}" if offset >= 0 else f"tid + {abs(offset)}"

        # Preload CC__ buffers for all word offsets used by Advance ops and CC__ uses at tid.
        cc_offsets: Dict[str, Set[int]] = defaultdict(set)
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            if not _is_advance(rhs):
                continue
            idents = _collect_idents(rhs)
            src = None
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                src = name
                break
            if not src or not src.startswith("CC__"):
                continue
            adv_match = ADVANCE_RE.search(rhs)
            adv_shift = int(adv_match.group(2)) if adv_match else 1
            word_shift = (adv_shift + 31) // 32
            cc_offsets[src].add(word_shift)
            cc_offsets[src].add(word_shift - 1)
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            if _is_advance(rhs) or _is_matchstar(rhs):
                continue
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if name.startswith("CC__"):
                    cc_offsets[name].add(0)
        for inst in ordered_instrs:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            if not _is_matchstar(rhs):
                continue
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if name.startswith("CC__"):
                    cc_offsets[name].add(0)
            io = getattr(inst, "kernel_io", None) or {}
            for dep in io.get("matchstar_deps", []) or []:
                for name in list(dep.get("inputs") or dep.get("args", [])):
                    if isinstance(name, str) and name.startswith("CC__"):
                        cc_offsets[name].add(0)

        cc_preload_zero: Dict[str, str] = {}
        for src, offsets in sorted(cc_offsets.items()):
            for offset in sorted(offsets):
                var = _cc_preload_var(src, offset)
                idx_expr = _cc_idx_expr(offset)
                preload_lines.append(
                    f'        uint32_t {var} = {idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0;'
                )
                declared_vars.add(var)
                if offset == 0:
                    cc_preload_zero[src] = var

        matchstar_dep_outputs_all = []
        matchstar_cnt = 0
        matchstar_out_cnt = 0
        output_instr_map = {}
        # generated_dependent_matchstar = set()
        store_vars = []
        store_code_lines = []
        final_output = None
        # Precompute all Advance() results before main compute so they don't interleave.
        for inst in ordered_instrs:
            lhs = getattr(inst, "lhs", "")
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            stripped_rhs = _strip_semicolon(rhs)
            if not _is_advance(rhs):
                continue
            io = getattr(inst, "kernel_io", None) or {}
            needs_global_write = bool(lhs) and lhs in global_outputs
            matchstar_consumers = io.get("matchstar_consumers", [])
            needs_global_write |= bool(matchstar_consumers)
            params_in_order = []
            idents = _collect_idents(stripped_rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                params_in_order.append(name)
            adv_match = ADVANCE_RE.search(stripped_rhs)
            adv_shift = int(adv_match.group(2)) if adv_match else 1
            word_shift = (adv_shift + 31) // 32
            bit_shift = adv_shift % 32
            carry_shift = 32 - bit_shift
            src = params_in_order[0] if params_in_order else (adv_match.group(1) if adv_match else "")
            if not src:
                continue
            base_idx = f"{lhs}_base_idx"
            next_idx = f"{lhs}_next_idx"
            src_low = f"src_low__{lhs}_base_idx"
            src_high = f"src_high__{lhs}_next_idx"
            advance_init_lines.append(f'        uint32_t {lhs} = 0;')
            if lhs == "advance958":
                try:
                    log_path = Path("logs/advance958_debug.log")
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write("[codegen_shft_rewrite][advance_precompute]\n")
                        handle.write(f"rhs={stripped_rhs}\n")
                        handle.write(f"adv_shift={adv_shift} word_shift={word_shift} bit_shift={bit_shift}\n")
                        handle.write(f"src={src}\n")
                        handle.write("\n")
                except Exception:
                    pass
            if src.startswith("CC__"):
                src_low_var = _cc_preload_var(src, word_shift)
                src_high_var = _cc_preload_var(src, word_shift - 1)
                if src_low_var in declared_vars:
                    low_expr = src_low_var
                else:
                    idx_expr = _cc_idx_expr(word_shift)
                    low_expr = f'({idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0)'
                if src_high_var in declared_vars:
                    high_expr = src_high_var
                else:
                    idx_expr = _cc_idx_expr(word_shift - 1)
                    high_expr = f'({idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0)'
                advance_src_exprs[lhs] = (low_expr, high_expr)
            else:
                if src.isdigit():
                    const_val = int(src)
                    const_word = "0xFFFFFFFFu" if const_val == 1 else "0"
                    advance_init_lines.append(f'        int {base_idx} = tid - {word_shift};')
                    advance_init_lines.append(
                        f'        uint32_t {src_low} = {base_idx} >= 0 ? {const_word} : 0;'
                    )
                    advance_init_lines.append(f'        int {next_idx} = {base_idx} + 1;')
                    advance_init_lines.append(
                        f'        uint32_t {src_high} = {next_idx} >= 0 ? {const_word} : 0;'
                    )
                    advance_src_exprs[lhs] = (src_low, src_high)
                    declared_vars.add(lhs)
                    continue
                advance_init_lines.append(f'        int {base_idx} = tid - {word_shift};')
                advance_init_lines.append(
                    f'        uint32_t {src_low} = {base_idx} >= 0 ? {src}_buf[{base_idx}] : 0;'
                )
                advance_init_lines.append(f'        int {next_idx} = {base_idx} + 1;')
                advance_init_lines.append(
                    f'        uint32_t {src_high} = {next_idx} >= 0 ? {src}_buf[{next_idx}] : 0;'
                )
                advance_src_exprs[lhs] = (src_low, src_high)
            declared_vars.add(lhs)

        fused_body.extend(preload_lines)
        if preload_lines:
            fused_body.append("")
        fused_body.extend(advance_init_lines)
        if advance_init_lines:
            fused_body.append("")
        skip_label_set = set()
        # self.logger.debug(f"[CodeGenShiftRewrite] use_zero_skip={use_zero_skip} for kernel {group_idx}")
        for inst in ordered_instrs:
            lhs = getattr(inst, "lhs", "")
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            stripped_rhs = _strip_semicolon(rhs)
            expr = _translate_advance_in_expr(stripped_rhs)
            needs_global_write = bool(lhs) and lhs in global_outputs
            io = getattr(inst, "kernel_io", None) or {}
            matchstar_deps = io.get("matchstar_deps", []) or []
            matchstar_dep_outputs = [dep.get("output") or dep.get("var") for dep in matchstar_deps if dep.get("output") or dep.get("var")]
            matchstar_dep_inputs = [list(dep.get("args", [])) for dep in matchstar_deps]

            output_instr_map[lhs] = rhs
            matchstar_consumers = io.get("matchstar_consumers", [])
            needs_global_write |= bool(matchstar_consumers)
            if _is_advance(rhs):
                params_in_order = []
                idents = _collect_idents(stripped_rhs)
                for name in idents:
                    if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                        continue
                    if BASIS_RE.match(name):
                        continue
                    params_in_order.append(name)
                adv_match = ADVANCE_RE.search(stripped_rhs)
                adv_shift = int(adv_match.group(2)) if adv_match else 1
                bit_shift = adv_shift % 32
                carry_shift = 32 - bit_shift
                base_idx = f"{lhs}_base_idx"
                next_idx = f"{lhs}_next_idx"
                src_low = f"src_low__{lhs}_base_idx"
                src_high = f"src_high__{lhs}_next_idx"
                low_expr, high_expr = advance_src_exprs.get(lhs, (src_low, src_high))
                if lhs == "advance958":
                    try:
                        log_path = Path("logs/advance958_debug.log")
                        log_path.parent.mkdir(parents=True, exist_ok=True)
                        with log_path.open("a", encoding="utf-8") as handle:
                            handle.write("[codegen_shft_rewrite][advance_emit]\n")
                            handle.write(f"rhs={stripped_rhs}\n")
                            handle.write(f"low_expr={low_expr}\n")
                            handle.write(f"high_expr={high_expr}\n")
                            handle.write(f"bit_shift={bit_shift} carry_shift={carry_shift}\n")
                            handle.write("\n")
                    except Exception:
                        pass
                fused_body.append(f'        // Advance by {adv_shift} bits for {lhs}')
                if bit_shift == 0:
                    fused_body.append(f'        {lhs} = {low_expr};')
                else:
                    fused_body.append(f'        {lhs} |= ({low_expr} >> {carry_shift});')
                    fused_body.append(f'        {lhs} |= ({high_expr} << {bit_shift});')
                    skip_prefix = lhs.split("_", 1)[0] if "_" in lhs else lhs
                    # lhs_dbg = getattr(inst, "lhs", "")
                    # rhs_dbg = getattr(inst, "rhs", "")
                    # idx_dbg = getattr(inst, "idx", None)
                    # msg = (
                    #     f"[CodeGenShiftRewrite] [{idx_dbg}] {lhs_dbg} = {rhs_dbg} "
                    #     f"is_chain_inst={getattr(inst, 'is_chain_inst', False)}"
                    # )
                    # try:
                    #     log_path = Path("logs/codegen_shift_rewrite.log")
                    #     log_path.parent.mkdir(parents=True, exist_ok=True)
                    #     with log_path.open("a", encoding="utf-8") as handle:
                    #         handle.write(msg + "\n")
                    # except Exception:
                    #     pass
                    if getattr(inst, "is_chain_inst", False) and use_zero_skip:
                        fused_body.append(f'        if (warp_all_zeros({lhs})   ) {{ goto SKIP_{skip_prefix}; }}')
                        skip_label_set.add(f'SKIP_{skip_prefix}')
                if needs_global_write:
                    if use_mem_reuse is False:
                        fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                        # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                        
                    else:
                        fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                    store_vars.append(lhs)
                    final_output = lhs
                continue
            if matchstar_deps:
                for i in range(len(matchstar_dep_outputs)):
                    if matchstar_dep_outputs[i] not in generated_dependent_matchstar:
                        generated_dependent_matchstar.add(matchstar_dep_outputs[i])
                        inputs = matchstar_dep_inputs[i]
                        # print(f"kernel {group_idx}: add global MatchStar for {matchstar_dep_outputs[i]}")
                        fused_body.append(f'        // global MatchStar for {matchstar_dep_outputs[i]}')
                        if matchstar_cnt == 0:
                            fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                            fused_body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                            fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                            fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                            fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                            fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                            fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                            fused_body.append(f'        GPState prefix_gp;')
                            fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                            fused_body.append("")

                            fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                            fused_body.append("")

                        if matchstar_cnt > 0:
                            fused_body.append(f'        M_word = {inputs[0]}_buf[tid];')
                            fused_body.append(f'        C_word = {inputs[1]}_buf[tid];')
                            fused_body.append(f'        T0 = M_word & C_word;')
                            fused_body.append(f'        T0_plus_C = T0 + C_word;')
                            fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                            fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                            fused_body.append(f'        thread_input = {{G_val, P_val}};')
                            fused_body.append(f'        prefix_gp = GPState();')
                            fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                            fused_body.append("")

                            fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                            fused_body.append("")

                        if matchstar_out_cnt == 0:
                            fused_body.append(f'        uint32_t T1 = T0_plus_C + prefix_gp.G;')
                            fused_body.append(f'        uint32_t T2 = T1 ^ C_word;')
                            fused_body.append(f'        uint32_t M2 = T2 | M_word;')
                            fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                            fused_body.append("")

                        if matchstar_out_cnt > 0:
                            fused_body.append(f'        T1 = T0_plus_C + prefix_gp.G;')
                            fused_body.append(f'        T2 = T1 ^ C_word;')
                            fused_body.append(f'        M2 = T2 | M_word;')
                            fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                            fused_body.append("")
                        matchstar_out_cnt += 1
                        matchstar_cnt += 1
                        fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                        fused_body.append(f'        {{')
                        fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                        fused_body.append(f'            d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x] = block_carry_out;')
                        fused_body.append(f'        }}')
                        fused_body.append(f'        __syncthreads();')
                        fused_body.append("")
                        if matchstar_dep_outputs[i] not in declared_vars:
                            fused_body.append(f'        uint32_t {matchstar_dep_outputs[i]} = {matchstar_dep_outputs[i]}_buf[tid];')
                            declared_vars.add(f"{matchstar_dep_outputs[i]}")
                        else:
                            fused_body.append(f'        {matchstar_dep_outputs[i]} = {matchstar_dep_outputs[i]}_buf[tid];')

                        matchstar_dep_outputs_all.append("d_blk_carrys_" + matchstar_dep_outputs[i])

            if _is_matchstar(rhs):
                inputs = _collect_idents(rhs)
                inputs = [name for name in inputs if name not in ('pablo', 'MatchStar', 'Match', 'Advance')]
                def _matchstar_input_expr(name: str) -> str:
                    if name.startswith("CC__"):
                        return f"{name}_tp0"
                    if name in declared_vars:
                        return name
                    return f"{name}_buf[tid]"

                m_word_src = _matchstar_input_expr(inputs[0])
                c_word_src = _matchstar_input_expr(inputs[1])
                fused_body.append(f'        // MatchStar operation for {lhs}')
                if matchstar_cnt == 0:
                    fused_body.append(f'        uint32_t M_word = {m_word_src};')
                    fused_body.append(f'        uint32_t C_word = {c_word_src};')
                    fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                    fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                    fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                    fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                    fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                    fused_body.append(f'        GPState prefix_gp;')
                    fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                    fused_body.append("")

                    fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                    fused_body.append("")

                else:
                    fused_body.append(f'        M_word = {m_word_src};')
                    fused_body.append(f'        C_word = {c_word_src};')
                    fused_body.append(f'        T0 = M_word & C_word;')
                    fused_body.append(f'        T0_plus_C = T0 + C_word;')
                    fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                    fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                    fused_body.append(f'        thread_input = {{G_val, P_val}};')
                    fused_body.append(f'        prefix_gp = GPState();')
                    fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                    fused_body.append("")

                    fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                    fused_body.append("")
                matchstar_cnt += 1
                fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                fused_body.append(f'        {{')
                fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                fused_body.append(f'            d_blk_carrys_{lhs}[blockIdx.x] = block_carry_out;')
                fused_body.append(f'        }}')
                fused_body.append(f'        __syncthreads();')
                fused_body.append("")
            else:
                expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_val', expr)
                for cc_name, cc_var in cc_preload_zero.items():
                    expr_for_c = re.sub(rf'\b{re.escape(cc_name)}\b', cc_var, expr_for_c)
                if not _is_advance(rhs):
                    # print(f"{expr_for_c}")
                    fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
                # if group_idx == 0:
                #     print(f"{expr_for_c=}")
                if needs_global_write:
                    if use_mem_reuse is False:
                        fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                        
                        # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                        if getattr(inst, "is_chain_inst", False):
                            for label in skip_label_set:
                                if lhs in label:
                                    fused_body.append(f'{label}: ')
                    else:
                        fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                    fused_body.append("")
                    store_vars.append(lhs)
                    final_output = lhs
                # m22 = (uint32_t)((m22_adv_base_m_22 & m22_tail_and)); alt = (uint32_t)((m22 | m49));
                if not _is_advance(rhs) and needs_global_write is False:
                    if getattr(inst, "is_chain_inst", False) and use_zero_skip:
                        for label in skip_label_set:
                            if lhs in label:
                                fused_body.append(f'{label}: ')

        fused_body.append("")
        # for line in store_code_lines:
        #     fused_body.append(line)
            
        warm_up = True if group_idx == 0 else False
        fused_body.append('    }')
        fused_body.append('}')
        kernel_code = '\n'.join(fused_body) + '\n'
        meta = {
            'name': fused_kname,
            'inputs' : sorted(other_inputs),
            'outputs': sorted(global_outputs),
            'matchstar_inputs': matchstar_inputs,
            'matchstar_outputs': matchstar_outputs,
            'used_basis': sorted(used_basis_set),
            'idx': group_idx,
            'matchstar_dep_inputs': sorted(dependent_matchstar_inputs),
            'matchstar_dep_outputs' : matchstar_dep_outputs_list,
            'op': 'fused',
            'output_instr_map' : output_instr_map,
            'ordered_outputs' : ordered_outputs,
            'warm_up': warm_up,
            'kernel_groups' : 0,
        }
        return kernel_code, meta
    


    def generate_fused_rewrite_kernels(
                                self, 
                                kernel_groups: List[List[object]], 
                                blocksize: int = 128,
                                use_mem_reuse: bool = False,
                                append_store_kernel_ids: List[int] | None = None,
                                use_zero_skip: bool = False,
                                memory_ctx: Optional[Dict[str, Any]] = None,
                                # store_cc: bool = True,
                            ) -> Dict:
        """
        Generate CUDA code for fused kernels (list of instruction groups). 
        """
        try:
            log_path = Path("logs/codegen_shift_rewrite.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
        except Exception:
            pass
        try:
            log_path = Path("logs/advance958_debug.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
        except Exception:
            pass
        # if store_cc is False:
        #     return generate_fused_rewrite_kernels_with_no_cc_store(
        #         self,
        #         kernel_groups=kernel_groups,
        #         blocksize=blocksize,
        #         use_mem_reuse=use_mem_reuse,
        #         append_store_kernel_ids=append_store_kernel_ids,
        #         use_zero_skip=use_zero_skip,
        #         memory_ctx=memory_ctx,
        #     )
        self.blocksize = blocksize
        parts = []
        parts.append('#if 1')
        # Header
        parts.extend(pybind_includes_block())
        parts.append(header_includes_block(blocksize))
        parts.append(cuda_macro_block())
        parts.append(gpu_timer_struct())

        parts.append('#endif\n')

        parts.append('#if 1\n')
        parts.append('extern "C" {\n')
        kernels_meta = []

        kernel_id_set = set(append_store_kernel_ids) if append_store_kernel_ids is not None else None
        generated_dependent_matchstar = set()
        for group_idx, instrs in enumerate(kernel_groups):
            if kernel_id_set is not None and group_idx in kernel_id_set:
                kernel_code, meta = self._emit_append_store_kernel(
                    group_idx=group_idx,
                    instrs=instrs,
                    generated_dependent_matchstar=generated_dependent_matchstar,
                    use_mem_reuse=use_mem_reuse,
                    use_zero_skip=use_zero_skip,
                )
                meta["kernel_groups"] = len(kernel_groups)
                parts.append(kernel_code)
                kernels_meta.append(meta)
                continue
            self.logger.info(f"kernel {group_idx} is generated...")
            fused_kname = f'fused_rewrite_kernel_{group_idx}'
            fused_kname = f'memory_reuse_fused_kernel_{group_idx}'
            # print(f"{instrs}")
            used_basis_set: Set[int] = set()
            other_inputs: Set[str] = set()
            global_outputs: Set[str] = set()
            ordered_outputs = {}
            # ordered_outputs.setdefault
            matchstar_outputs: List[str] = []
            matchstar_inputs: List[str] = []
            dependent_matchstar_deps: Dict[str, Dict] = {}
            dependent_matchstar_inputs: Set[str] = set()
            for inst in instrs:
                # print(f"[CUDACodeGen] Profiling {inst=}")
                rhs = getattr(inst, "rhs", "")
                io = getattr(inst, "kernel_io", None) or {}
                output_storage = io.get("output", "global")

                if _is_matchstar(rhs):
                    lhs = getattr(inst, "lhs", None)
                    if lhs and lhs not in matchstar_outputs:
                        matchstar_outputs.append(lhs)
                    matchstar_inputs.append(io.get("inputs", []))
                deps = io.get("matchstar_deps", [])
                for dep in deps or []:
                    dep_key = dep.get("output") or dep.get("var")
                    if dep_key:
                        dependent_matchstar_deps[dep_key] = dep
                io = getattr(inst, "kernel_io", None) or {}
                inputs = io.get("inputs", {})
                for name, storage in inputs.items():
                    if storage != "global":
                        continue
                    basis_match = BASIS_RE.match(name)
                    if basis_match:
                        used_basis_set.add(int(basis_match.group(1)))
                        continue
                    other_inputs.add(name)
                output_storage = io.get("output", "global")
                lhs = getattr(inst, "lhs", None)
                if lhs and output_storage == "global":
                    global_outputs.add(lhs)
                    ordered_outputs[lhs] = inst.idx

                if not io:
                    stripped_rhs = _strip_semicolon(rhs)
                    used_basis_set |= set(_collect_basis_indices(stripped_rhs))

                matchstar_deps = io.get("matchstar_deps", []) or []
                if matchstar_deps:
                    matchstar_dep_outputs = [
                        dep.get("output") or dep.get("var")
                        for dep in matchstar_deps
                        if dep.get("output") or dep.get("var")
                    ]
                    matchstar_dep_inputs = [
                        list(dep.get("inputs") or dep.get("args", []))
                        for dep in matchstar_deps
                    ]
                    # print(f"{matchstar_dep_inputs=}")
                    for inputs in matchstar_dep_inputs:
                        # print(inputs[0], inputs[1])
                        dependent_matchstar_inputs.add(inputs[0])
                        dependent_matchstar_inputs.add(inputs[1])
            if group_idx == 0:
                try:
                    log_path = Path("logs/advance958_debug.log")
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    for inst in instrs:
                        lhs = getattr(inst, "lhs", "") or ""
                        rhs_raw = _strip_semicolon(getattr(inst, "rhs", "") or "")
                        if lhs != "advance958":
                            continue
                        m = ADVANCE_RE.search(rhs_raw)
                        lines = [
                            "[codegen_shft_rewrite][kernel0][advance958]",
                            f"rhs={rhs_raw}",
                            f"is_advance={bool(_is_advance(rhs_raw))}",
                            f"advance_re_match={bool(m)}",
                            f"advance_group1={m.group(1) if m else ''}",
                            f"advance_group2={m.group(2) if m else ''}",
                            "",
                        ]
                        with log_path.open("a", encoding="utf-8") as handle:
                            handle.write("\n".join(lines) + "\n")
                except Exception:
                    pass
            # print(f"[CUDACodeGen] global_outputs: {global_outputs}")
            # print(f"[CUDACodeGen] other_inputs: {other_inputs}")
            param_list: List[str] = []
            for b in sorted(used_basis_set):
                param_list.append(f'uint32_t* basis{b}')
            for name in sorted(other_inputs):
                param_list.append(f'uint32_t* {name}_buf')
            for name in sorted(global_outputs):
                if name in other_inputs:
                    continue
                param_list.append(f'uint32_t* {name}_buf')
            for inputs in matchstar_inputs:
                # print(name.keys())
                for name in inputs.keys():
                    if f"uint32_t* {name}_buf" not in param_list:
                        param_list.append(f'uint32_t* {name}_buf')
            for name in sorted(dependent_matchstar_inputs):
            # for name in dependent_matchstar_inputs:
                if f"uint32_t* {name}_buf" not in param_list:
                    param_list.append(f'uint32_t* {name}_buf')
            
            param_list.append('uint32_t n')
            param_list.append('uint32_t kernel_idx')
            param_list.append('uint32_t W')
            # for dep_name in sorted(dependent_matchstar_deps.keys()):
            # for dep_name in dependent_matchstar_deps.keys():
            #     # if dep_name not in other_inputs and dep_name not in global_outputs:
            #         # param_list.append(f'uint32_t* {dep_name}_buf')
            #     param_list.append(f'GPState* d_blk_carrys_{dep_name}')
            matchstar_dep_outputs_list = []
            for dep_name in sorted(dependent_matchstar_deps):
                param_list.append(f'GPState* d_blk_carrys_{dep_name}')
                matchstar_dep_outputs_list.append(f"d_blk_carrys_{dep_name}")
            for ms in matchstar_outputs:
                param_list.append(f'GPState* d_blk_carrys_{ms}')

            fused_body = _emit_fused_kernel_prologue(fused_kname, param_list)
            
            # load all inputs
            declared_vars: Set[str] = set()
            advance_inputs: Set[str] = set()
            non_advance_inputs: Set[str] = set()
            for inst in instrs:
                rhs = _strip_semicolon(getattr(inst, "rhs", ""))
                stripped_rhs = _strip_semicolon(rhs)
                idents = _collect_idents(stripped_rhs)
                for name in idents:
                    if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                        continue
                    if BASIS_RE.match(name):
                        continue
                    if _is_advance(rhs):
                        advance_inputs.add(name)
                    else:
                        non_advance_inputs.add(name)
            for b in sorted(used_basis_set):
                fused_body.append(f'        uint32_t basis{b}_val = basis{b}[tid];')
                declared_vars.add(f'basis{b}_val')
            for name in sorted(other_inputs):
                dep_meta = dependent_matchstar_deps.get(name)
                if dep_meta is None:
                    # if name in advance_inputs and name not in non_advance_inputs:
                    if name not in advance_inputs:
                        fused_body.append(f'        uint32_t {name} = {name}_buf[tid];')
                        declared_vars.add(name)
                    
            for inst in instrs:
                lhs = getattr(inst, "lhs", "")
                rhs = _strip_semicolon(getattr(inst, "rhs", ""))
                stripped_rhs = _strip_semicolon(rhs)
                if _is_advance(rhs):
                    params_in_order = []
                    idents = _collect_idents(stripped_rhs)
                    for name in idents:
                        if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                            continue
                        if BASIS_RE.match(name):
                            continue
                        params_in_order.append(name)
                    adv_match = ADVANCE_RE.search(stripped_rhs)
                    adv_shift = int(adv_match.group(2)) if adv_match else 1
                    word_shift = (adv_shift + 31) // 32
                    bit_shift = adv_shift % 32
                    carry_shift = 32 - bit_shift
                    src = params_in_order[0] if params_in_order else (adv_match.group(1) if adv_match else "")
                    # if not src:
                    #     if lhs == "advance958":
                    #         try:
                    #             log_path = Path("logs/advance958_debug.log")
                    #             log_path.parent.mkdir(parents=True, exist_ok=True)
                    #             with log_path.open("a", encoding="utf-8") as handle:
                    #                 handle.write("[codegen_shft_rewrite][advance_no_params]\n")
                    #                 handle.write(f"rhs={stripped_rhs}\n")
                    #                 handle.write(f"idents={idents}\n")
                    #                 handle.write("\n")
                    #         except Exception:
                    #             pass
                    #     continue
                    base_idx_expr = f'tid - {word_shift}'
                    fused_body.append(f'        // Advance by {adv_shift} bits for {lhs}: combine neighbor words')
                    fused_body.append(f'        int {lhs}_base_idx = {base_idx_expr};')
                    fused_body.append(f'        uint32_t {lhs} = 0;')
                    if src.isdigit():
                        const_val = int(src)
                        const_word = "0xFFFFFFFFu" if const_val == 1 else "0"
                        if bit_shift == 0:  # 整 word 平移
                            fused_body.append(f'        if ({lhs}_base_idx >= 0) {{')
                            fused_body.append(f'            {lhs} = {const_word};')
                            fused_body.append(f'        }}')
                        else:
                            fused_body.append(f'        if ({lhs}_base_idx >= 0) {{')
                            fused_body.append(f'            uint32_t src_low = {const_word};')
                            fused_body.append(f'            {lhs} |= (src_low >> {carry_shift});')
                            fused_body.append(f'        }}')
                            fused_body.append(f'        int {lhs}_next_idx = {lhs}_base_idx + 1;')
                            fused_body.append(f'        if ({lhs}_next_idx >= 0) {{')
                            fused_body.append(f'            uint32_t src_high = {const_word};')
                            fused_body.append(f'            {lhs} |= (src_high << {bit_shift});')
                            fused_body.append(f'        }}')
                        declared_vars.add(lhs)
                        continue
                    if bit_shift == 0: # 不需要拼接，只是整 word 平移
                        fused_body.append(f'        if ({lhs}_base_idx >= 0) {{')
                        fused_body.append(f'            {lhs} = {src}_buf[{lhs}_base_idx];')
                        # fused_body.append(f'        {{')
                        # fused_body.append(f'            {lhs} = {lhs}_base_idx >= 0 ? {src}_buf[{lhs}_base_idx] : 0;')
                        fused_body.append(f'        }}')
                    else:
                        fused_body.append(f'        if ({lhs}_base_idx >= 0) {{')
                        fused_body.append(f'            uint32_t src_low = {src}_buf[{lhs}_base_idx];')
                        # fused_body.append(f'        {{')
                        # fused_body.append(f'            uint32_t src_low = {lhs}_base_idx >= 0 ? {src}_buf[{lhs}_base_idx] : 0;')
                        fused_body.append(f'            {lhs} |= (src_low >> {carry_shift});')
                        fused_body.append(f'        }}')
                        fused_body.append(f'        int {lhs}_next_idx = {lhs}_base_idx + 1;')
                        fused_body.append(f'        if ({lhs}_next_idx >= 0) {{')
                        fused_body.append(f'            uint32_t src_high = {src}_buf[{lhs}_next_idx];')
                        # fused_body.append(f'        {{')
                        # fused_body.append(f'            uint32_t src_high = {lhs}_next_idx >= 0 ? {src}_buf[{lhs}_next_idx] : 0;')
                        fused_body.append(f'            {lhs} |= (src_high << {bit_shift});')
                        fused_body.append(f'        }}')
                    declared_vars.add(lhs)
            
            fused_body.append("")
            matchstar_dep_outputs_all = []
            matchstar_cnt = 0
            matchstar_out_cnt = 0
            output_instr_map = {}
            generated_dependent_matchstar = set()
            store_code_lines = []
            store_vars = []
            final_output = None
            for inst in instrs:
                lhs = getattr(inst, "lhs", "")
                rhs = _strip_semicolon(getattr(inst, "rhs", ""))
                stripped_rhs = _strip_semicolon(rhs)
                expr = _translate_advance_in_expr(stripped_rhs)
                needs_global_write = bool(lhs) and lhs in global_outputs
                io = getattr(inst, "kernel_io", None) or {}
                matchstar_deps = io.get("matchstar_deps", []) or []
                matchstar_dep_outputs = [dep.get("output") or dep.get("var") for dep in matchstar_deps if dep.get("output") or dep.get("var")]
                matchstar_dep_inputs = [list(dep.get("args", [])) for dep in matchstar_deps]
                
                output_instr_map[lhs] = rhs
                matchstar_consumers = io.get("matchstar_consumers", [])
                needs_global_write |= bool(matchstar_consumers)
                # print(f"[CUDACodeGen] insts {inst.idx} lhs={lhs} rhs={rhs}")
                # print(f"[CUDACodeGen] {fused_kname} idx={getattr(inst, 'idx', None):04d} has MatchStar deps: outputs={matchstar_dep_outputs}, inputs={matchstar_dep_inputs}")
                if matchstar_deps:
                    for i in range(len(matchstar_dep_outputs)):
                        if matchstar_dep_outputs[i] not in generated_dependent_matchstar:
                            generated_dependent_matchstar.add(matchstar_dep_outputs[i])
                            inputs = matchstar_dep_inputs[i]
                            # '''
                            fused_body.append(f'        // global MatchStar for {matchstar_dep_outputs[i]}')
                            if matchstar_cnt == 0:
                                fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                                fused_body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                                fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                                fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                                fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                                fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                                fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                                fused_body.append(f'        GPState prefix_gp;')
                                fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                                fused_body.append("")
                                
                                fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                                fused_body.append("")
                                
                            if matchstar_cnt > 0:
                                fused_body.append(f'        M_word = {inputs[0]}_buf[tid];')
                                fused_body.append(f'        C_word = {inputs[1]}_buf[tid];')
                                fused_body.append(f'        T0 = M_word & C_word;')
                                fused_body.append(f'        T0_plus_C = T0 + C_word;')
                                fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                                fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                                fused_body.append(f'        thread_input = {{G_val, P_val}};')
                                fused_body.append(f'        prefix_gp = GPState();')
                                fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                                fused_body.append("")
                                
                                fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                                fused_body.append("")
                            
                            if matchstar_out_cnt == 0:
                                fused_body.append(f'        uint32_t T1 = T0_plus_C + prefix_gp.G;')
                                fused_body.append(f'        uint32_t T2 = T1 ^ C_word;')
                                fused_body.append(f'        uint32_t M2 = T2 | M_word;')
                                fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                                fused_body.append("")
                                # matchstar_out_cnt += 1
                                
                            if matchstar_out_cnt > 0:
                                fused_body.append(f'        T1 = T0_plus_C + prefix_gp.G;')
                                fused_body.append(f'        T2 = T1 ^ C_word;')
                                fused_body.append(f'        M2 = T2 | M_word;')
                                fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                                fused_body.append("")
                                # matchstar_out_cnt += 1
                            matchstar_out_cnt += 1
                            matchstar_cnt += 1
                            fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                            fused_body.append(f'        {{')
                            fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                            fused_body.append(f'            d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x] = block_carry_out;')
                            fused_body.append(f'        }}')
                            fused_body.append(f'        __syncthreads();')
                            fused_body.append("")
                            # '''
                            if matchstar_dep_outputs[i] not in declared_vars:
                                fused_body.append(f'        uint32_t {matchstar_dep_outputs[i]} = {matchstar_dep_outputs[i]}_buf[tid];')
                                declared_vars.add(f"{matchstar_dep_outputs[i]}")
                            else:
                                fused_body.append(f'        {matchstar_dep_outputs[i]} = {matchstar_dep_outputs[i]}_buf[tid];')
                            
                            matchstar_dep_outputs_all.append("d_blk_carrys_" + matchstar_dep_outputs[i])
            
                if _is_matchstar(rhs):
                    # MatchStar handling
                    inputs = _collect_idents(rhs)
                    inputs = [name for name in inputs if name not in ('pablo', 'MatchStar', 'Match', 'Advance')]
                    # '''
                    fused_body.append(f'        // MatchStar operation for {lhs}')
                    if matchstar_cnt == 0:
                        # fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                        # fused_body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                        fused_body.append(f'        uint32_t M_word = {inputs[0]};')
                        fused_body.append(f'        uint32_t C_word = {inputs[1]};')
                        fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                        fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                        fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                        fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                        fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                        fused_body.append(f'        GPState prefix_gp;')
                        fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                        fused_body.append("")
                        
                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append("")
                        
                    else:
                        # fused_body.append(f'        M_word = {inputs[0]}_buf[tid];')
                        # fused_body.append(f'        C_word = {inputs[1]}_buf[tid];')
                        fused_body.append(f'        M_word = {inputs[0]};')
                        fused_body.append(f'        C_word = {inputs[1]};')
                        fused_body.append(f'        T0 = M_word & C_word;')
                        fused_body.append(f'        T0_plus_C = T0 + C_word;')
                        fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                        fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                        fused_body.append(f'        thread_input = {{G_val, P_val}};')
                        fused_body.append(f'        prefix_gp = GPState();')
                        fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                        fused_body.append("")
                        
                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append("")
                    matchstar_cnt += 1
                    fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                    fused_body.append(f'        {{')
                    fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                    fused_body.append(f'            d_blk_carrys_{lhs}[blockIdx.x] = block_carry_out;')
                    fused_body.append(f'        }}')
                    fused_body.append(f'        __syncthreads();')
                    fused_body.append("")
                    # '''
                else:
                    # Normal expression handling
                    expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_val', expr)
                    # print(f"[CUDACodeGen] Processing kernel {group_idx} instruction {inst.idx}: {lhs} = {rhs}")
                    # if _is_advance(rhs):
                    #     if lhs not in declared_vars:
                    #         fused_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                    #         declared_vars.add(lhs)
                    if not _is_advance(rhs):
                        idents = _collect_idents(stripped_rhs)
                        for name in idents:
                            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                                continue
                            if name == lhs:
                                continue
                            if BASIS_RE.match(name):
                                continue
                            if name in declared_vars:
                                continue
                            fused_body.append(f'        uint32_t {name} = {name}_buf[tid];')
                            declared_vars.add(name)
                        if lhs not in declared_vars:
                            fused_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                            declared_vars.add(lhs)
                        else:
                            fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
                    if needs_global_write:
                        if use_mem_reuse is False:
                            store_code_lines.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                            # store_code_lines.append(f'        {lhs}_buf[tid] = {lhs};')
                            # if group_idx <= 1:
                            #     fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                        else:
                            store_code_lines.append(f'        {lhs}_buf[tid] = {lhs};')
                            # if group_idx <= 1:
                            #     fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                        store_vars.append(lhs)
                        final_output = lhs

            fused_body.append("")
            if group_idx >= 0:
                for line in store_code_lines:
                    fused_body.append(line)
            
            warm_up = True if group_idx == 0 else False          
            fused_body.append('    }')
            fused_body.append('}')
            parts.append('\n'.join(fused_body) + '\n')
            kernels_meta.append({
                'name': fused_kname,
                'inputs' : sorted(other_inputs),
                'outputs': sorted(global_outputs),
                'matchstar_inputs': matchstar_inputs,
                'matchstar_outputs': matchstar_outputs,
                'used_basis': sorted(used_basis_set),
                'idx': group_idx,
                'matchstar_dep_inputs': sorted(dependent_matchstar_inputs),
                # 'matchstar_dep_inputs': dependent_matchstar_inputs,
                # 'matchstar_dep_outputs': matchstar_dep_outputs_all,
                'matchstar_dep_outputs' : matchstar_dep_outputs_list, 
                'op': 'fused',
                'output_instr_map' : output_instr_map,
                'ordered_outputs' : ordered_outputs,
                'warm_up': warm_up,
                'kernel_groups' : len(kernel_groups),
            })
        
        
        parts.append('} // extern \"C\"\n')
        parts.append("#endif\n")
        cuda_source = '\n'.join(parts)
        result = {
            'cuda_source': cuda_source,
            'kernels': kernels_meta,
        }
        return result


    def generate_fused_rewrite_kernels_memreuse(
                                self,
                                kernel_groups: List[List[object]],
                                blocksize: int = 128,
                                append_store_kernel_ids: List[int] | None = None,
                                use_zero_skip: bool = False,
                                memory_ctx: Optional[Dict[str, Any]] = None,
                            ) -> Dict:
        return self.generate_fused_rewrite_kernels(
            kernel_groups,
            blocksize=blocksize,
            use_mem_reuse=True,
            append_store_kernel_ids=append_store_kernel_ids,
            use_zero_skip=use_zero_skip,
            memory_ctx=memory_ctx,
        )
        

    def generate_fused_rewrite_host_cpp(
                                    self, kernels_meta: List[Dict], N_parts: int, args: Dict, version: str,
                                    filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
                                    split_first: bool = False, prefix: int = 3200000,
                                    memory_ctx: Optional[Dict[str, Any]] = None,
                                    use_mem_reuse: bool = False,
                                ) -> str:
        """
        Generate the C++ source code for the pybind11 bindings for fused kernels.
        This function generates:
        - the header and kernel declarations
        - a function to launch all fused kernels sequentially
        - a Pybind11 module definition
        """
        cpp_parts = []
        mem_ctx_local = memory_ctx or {}
        slot_map = mem_ctx_local.get("global_var_slots", {}) or {}
        max_concurrent = int(mem_ctx_local.get("max_concurrent_globals", 0) or 0)
        host_func_name = "launch_kernels"
        cpp_parts.append("\n")
        cpp_parts.append(f'py::tuple {host_func_name}(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {{')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        
        cpp_parts.append("""
    uint32_t* basis[8] = {nullptr};
    // Allocate memory for basis0~basis7
    for (int i = 0; i < 8; ++i) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&basis[i], n * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(basis[i], basis_host_ptr + i * n, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
        """)
        
        # Keep the host-provided n so one compiled program can run different
        # input lengths.  The former test-only assignment hard-coded args.n.
        # cpp_parts.append(f'    n = std::min({args.n}, {prefix});  // for testing')
        cpp_parts.append("    N_parts = UP_DIV(n, block_size);")
        cpp_parts.append(f"    std::cout << \"Launching {timestamp} {version} kernels with n=\" << n << \", block_size=\" << block_size << std::endl;")
        
        cpp_parts.append(f"""
    std::cout << "N_parts: " << N_parts << " BLOCK_THREADS: " << BLOCK_THREADS << std::endl;
    uint32_t W = ROUND_UP(UP_DIV(n, N_parts), BLOCK_THREADS);
    uint32_t n_iters1 = UP_DIV(W, block_size);
    uint32_t n_iters = {args.niters};
    std::cout << "N_parts: " << N_parts << ", W: " << W << std::endl;
    std::cout << "Calculated n_iters1: " << n_iters1 << ", using n_iters: " << n_iters << std::endl;
    double memory_needed_GB = 8 * n * sizeof(uint32_t);
    
    GPState* d_blk_carrys;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys, N_parts * sizeof(GPState)));
    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys, 0, N_parts * sizeof(GPState)));
    
    void     *d_temp_storage = nullptr;
    size_t   temp_storage_bytes = 0;
    CarryCombineOp carry_op;
    GPState initial = {{0, 0}};
    cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, d_blk_carrys, d_blk_carrys, carry_op, initial, N_parts);
    std::cout << "Allocated temporary storage of size: " << temp_storage_bytes << " bytes" << std::endl;
    CHECK_CUDA_ERROR(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    CHECK_CUDA_ERROR(cudaMemset(d_temp_storage, 0, temp_storage_bytes));
        """)
        estimated_buffers: Set[str] = set()
        matchstar_carrys: Set[str] = set()
        for meta in kernels_meta:
            for name in meta.get("inputs", []) or []:
                if name and name not in estimated_buffers:
                    estimated_buffers.add(name)
            for name in meta.get("outputs", []) or []:
                if name and name not in estimated_buffers:
                    estimated_buffers.add(name)
            for ms in meta.get("matchstar_outputs", []) or []:
                if ms and ms not in matchstar_carrys:
                    matchstar_carrys.add(ms)
            for inputs in meta.get("matchstar_inputs", []) or []:
                for name in inputs.keys():
                    if name and name not in estimated_buffers:
                        estimated_buffers.add(name)
            for name in meta.get("matchstar_dep_inputs", []) or []:
                if name and name not in estimated_buffers:
                    estimated_buffers.add(name)

        estimated_count = len(estimated_buffers)
        matchstar_count = len(matchstar_carrys)
        estimated_cc_count = 0
        if use_mem_reuse and not bool(mem_ctx_local.get("mem_reuse_include_cc", False)):
            estimated_cc_count = sum(1 for name in estimated_buffers if isinstance(name, str) and name.startswith("CC__"))
        estimated_intermediate_count = (
            estimated_cc_count + max_concurrent
            if use_mem_reuse else estimated_count
        )
    #     cpp_parts.append(f"""
    # size_t estimated_bytes = (8 + {estimated_count}) * n * sizeof(uint32_t);
    # size_t matchstar_bytes = {matchstar_count} * N_parts * sizeof(GPState);
    # std::cout << "Estimated GPU buffer memory: "
    #           << (estimated_bytes / (1024.0 * 1024.0 * 1024.0))
    #           << " GB" << std::endl;
    # std::cout << "Estimated GPU buffer count: " << {estimated_count} << std::endl;
    # std::cout << "Estimated MatchStar carry memory: "
    #           << (matchstar_bytes / (1024.0 * 1024.0 * 1024.0))
    #           << " GB" << std::endl;
    # std::cout << "Estimated MatchStar carry count: " << {matchstar_count} << std::endl;
    #     """)
        estimated_intermediate_count = max_concurrent if use_mem_reuse else estimated_count
        cpp_parts.append(f"""
    size_t estimated_bytes = (8 + {estimated_intermediate_count}) * n * sizeof(uint32_t);
    size_t matchstar_bytes = {matchstar_count} * N_parts * sizeof(GPState);
    std::cout << "Estimated GPU buffer memory: "
              << (estimated_bytes / (1024.0 * 1024.0 * 1024.0))
              << " GB" << std::endl;
    std::cout << "Estimated GPU buffer count: " << {estimated_intermediate_count} << std::endl;
    std::cout << "Estimated MatchStar carry memory: "
              << (matchstar_bytes / (1024.0 * 1024.0 * 1024.0))
              << " GB" << std::endl;
    std::cout << "Estimated MatchStar carry count: " << {matchstar_count} << std::endl;
        """)
        if use_mem_reuse:
            include_cc = bool(mem_ctx_local.get("mem_reuse_include_cc", False))
            cpp_parts.append(
                f'    std::cout << "[MemReuse] max_concurrent_globals={max_concurrent}, '
                f'include_cc={"true" if include_cc else "false"}" << std::endl;'
            )
            cpp_parts.append(
                f'    std::cout << "[MemReuse] estimated_pool_memory_gb=" '
                # f'<< (({max_concurrent}ull * n * sizeof(uint32_t)) / (1024.0 * 1024.0 * 1024.0)) '
                f'<< (({estimated_intermediate_count}ull * n * sizeof(uint32_t)) / (1024.0 * 1024.0 * 1024.0)) '
                f'<< std::endl;'
            )
        # === OLD per-carry malloc path (commented; kept for reference) ===
        # cpp_parts.append("#if 1")
        # for meta in kernels_meta:
        #     for ms in meta.get('matchstar_outputs', []):
        #         cpp_parts.append(f"    GPState* d_blk_carrys_{ms} = nullptr;")
        #         cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys_{ms}, N_parts * sizeof(GPState)));")
        #         cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys_{ms}, 0, N_parts * sizeof(GPState)));")
        # cpp_parts.append("#endif\n")
        # === END OLD per-carry malloc path ===

        cpp_parts.append("#if 1")
        matchstar_names: List[str] = []
        matchstar_index: Dict[str, int] = {}

        def _add_matchstar(name: str) -> None:
            if name in matchstar_index:
                return
            matchstar_index[name] = len(matchstar_names)
            matchstar_names.append(name)

        for meta in kernels_meta:
            for ms in meta.get('matchstar_outputs', []):
                _add_matchstar(ms)

        cpp_parts.append("    GPState* d_blk_carrys_buf = nullptr;")
        if matchstar_names:
            cpp_parts.append("    // Allocate a single contiguous buffer for matchstar carry states")
            cpp_parts.append(f"    size_t total_matchstar = {len(matchstar_names)};")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys_buf, total_matchstar * N_parts * sizeof(GPState)));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys_buf, 0, total_matchstar * N_parts * sizeof(GPState)));")
            cpp_parts.append("    memory_needed_GB += total_matchstar * N_parts * sizeof(GPState);")
            for i, ms in enumerate(matchstar_names):
                cpp_parts.append(f"    GPState* d_blk_carrys_{ms} = d_blk_carrys_buf + {i} * N_parts;")
        cpp_parts.append("#endif\n")

        def _emit_planned_alloc_stats(
            parts: List[str],
            metas: List[Dict[str, Any]],
        ) -> None:
            alloc_buffers = set()
            for meta in metas:
                for inp in meta.get('inputs', []) or []:
                    if inp:
                        alloc_buffers.add(inp)
                for outp in meta.get('outputs', []) or []:
                    if outp:
                        alloc_buffers.add(outp)
                for inputs in meta.get('matchstar_inputs', []) or []:
                    for inp_name in inputs.keys():
                        if inp_name:
                            alloc_buffers.add(inp_name)
                for inp in meta.get('matchstar_dep_inputs', []) or []:
                    if inp:
                        alloc_buffers.add(inp)
            alloc_count = len(alloc_buffers)
            parts.append(f"""
    size_t planned_bytes = {alloc_count} * n * sizeof(uint32_t);
    std::cout << "Planned GPU buffer memory (pre-alloc): "
              << (planned_bytes / (1024.0 * 1024.0 * 1024.0))
              << " GB" << std::endl;
    std::cout << "Planned GPU buffer count (pre-alloc): " << {alloc_count} << std::endl;
            """)
            
        _emit_planned_alloc_stats(cpp_parts, kernels_meta)
        intermediate_buffers = set()
        matchstar_buffers = set()
        last_output = None
        split_count = 0
        # '''
        # === OLD per-buffer malloc path (commented; kept for reference) ===
        # cpp_parts.append("#if 1")
        # for meta in kernels_meta:
        #     kernel_params = []
        #     idx = meta['idx']
        #     op = meta.get('op', '')
        #     # print(f"[kernel launch] Preparing to launch kernel idx={idx}, op={op}")
        #     if op == "split":
        #         split_count += 1
        #     cc_count = 0
        #     if idx == 0:
        #         for outp in meta.get('outputs', []):
        #             if "CC__" in outp:
        #                 cc_count += 1
        #     for b in meta.get('used_basis', []):
        #         kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
        #     for inp in meta.get('inputs', []):
        #         kernel_params.append(f"{inp}_buf")
        #         if inp not in intermediate_buffers:
        #             # Allocate intermediate buffer for this input
        #             cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;//1")
        #             cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
        #             cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
        #             intermediate_buffers.add(inp)
        #             cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
        #
        #     # Allocate output buffer if not already allocated
        #     for outp in meta.get('outputs', []):
        #         outname = f"{outp}_buf"
        #         kernel_params.append(f"{outname}")
        #         if outp not in intermediate_buffers:
        #             cpp_parts.append(f"    uint32_t* {outname} = nullptr;//2")
        #             # if "CC__1_9_b_1f_21_7f" in outp:
        #             #     cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * {cc_count} * sizeof(uint32_t)));")
        #             #     cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * {cc_count} * sizeof(uint32_t)));")
        #             #     intermediate_buffers.add(outp)
        #             #     cpp_parts.append(f"    memory_needed_GB += n * {cc_count} * sizeof(uint32_t);")
        #             #     continue
        #             cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
        #             cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
        #             intermediate_buffers.add(outp)
        #             cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
        #         # if idx > 1:
        #         #     continue
        #         last_output = outname
        #
        #     for inputs in meta.get('matchstar_inputs', []):
        #         for inp_name in inputs.keys():
        #             if f"{inp_name}_buf" not in kernel_params:
        #                 kernel_params.append(f"{inp_name}_buf")
        #                 if inp_name not in intermediate_buffers:
        #                     # Allocate intermediate buffer for this input
        #                     cpp_parts.append(f"    uint32_t* {inp_name}_buf = nullptr;//3")
        #                     cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp_name}_buf, n * sizeof(uint32_t)));")
        #                     cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp_name}_buf, 0, n * sizeof(uint32_t)));")
        #                     intermediate_buffers.add(inp_name)
        #                     cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
        #     for inp in meta.get('matchstar_dep_inputs', []):
        #         if f"{inp}_buf" not in kernel_params:
        #             kernel_params.append(f"{inp}_buf")
        #             if inp not in intermediate_buffers:
        #                 # Allocate intermediate buffer for this input
        #                 cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;//4")
        #                 cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
        #                 cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
        #                 intermediate_buffers.add(inp)
        #                 cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
        # cpp_parts.append("#endif\n")
        # === END OLD per-buffer malloc path ===

        cpp_parts.append("#if 1")
        use_contiguous_buffers = True
        buffer_names: List[str] = []
        buffer_index: Dict[str, int] = {}

        def _add_buffer(buf_name: str) -> None:
            if buf_name in buffer_index:
                return
            buffer_index[buf_name] = len(buffer_names)
            buffer_names.append(buf_name)

        for meta in kernels_meta:
            idx = meta['idx']
            op = meta.get('op', '')
            # print(f"[kernel launch] Preparing to launch kernel idx={idx}, op={op}")
            if op == "split":
                split_count += 1
            if idx == 0:
                for outp in meta.get('outputs', []):
                    if "CC__" in outp:
                        pass
            for inp in meta.get('inputs', []):
                _add_buffer(inp)
            for outp in meta.get('outputs', []):
                _add_buffer(outp)
                last_output = f"{outp}_buf"
            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    _add_buffer(inp_name)
            for inp in meta.get('matchstar_dep_inputs', []):
                _add_buffer(inp)

        cc_buffer_names: List[str] = []
        cc_buffer_index: Dict[str, int] = {}
        if use_mem_reuse and not bool(mem_ctx_local.get("mem_reuse_include_cc", False)):
            for name in buffer_names:
                if isinstance(name, str) and name.startswith("CC__"):
                    cc_buffer_index[name] = len(cc_buffer_names)
                    cc_buffer_names.append(name)


        if use_contiguous_buffers:
            # total_buffers = max_concurrent if use_mem_reuse else len(buffer_names)
            total_buffers = (
                len(cc_buffer_names) + max_concurrent
                if use_mem_reuse else len(buffer_names)
            )
            cpp_parts.append(f"    size_t total_buffers = {total_buffers};")
            cpp_parts.append("    // Allocate a single contiguous buffer for all intermediate/output buffers")
            # cpp_parts.append(f"    size_t total_buffers = {len(buffer_names)};")
            cpp_parts.append("    uint32_t* gpu_buf = nullptr;")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaMalloc((void**)&gpu_buf, total_buffers * n * sizeof(uint32_t)));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaMemset(gpu_buf, 0, total_buffers * n * sizeof(uint32_t)));")
            cpp_parts.append("    memory_needed_GB += total_buffers * n * sizeof(uint32_t);")
            # for i, name in enumerate(buffer_names):
            #     cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {i} * n;")
            #     intermediate_buffers.add(name)
            
            # for i, name in enumerate(buffer_names):
            #     intermediate_buffers.add(name)
            #     if use_mem_reuse:
            #         slot_id = int(slot_map.get(name, i))
            #         cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {slot_id} * n;")
            #     else:
            #         cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {i} * n;")
            
            if use_mem_reuse:
                for name in cc_buffer_names:
                    intermediate_buffers.add(name)
                    slot_id = int(cc_buffer_index[name])
                    cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {slot_id} * n;")

                non_cc_names = [name for name in buffer_names if name not in cc_buffer_index]
                non_cc_names.sort(key=lambda name: int(slot_map.get(name, 10**9)))
                for name in non_cc_names:
                    intermediate_buffers.add(name)
                    slot_id = len(cc_buffer_names) + int(slot_map.get(name, 0))
                    cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {slot_id} * n;")
            else:
                for i, name in enumerate(buffer_names):
                    intermediate_buffers.add(name)
                    cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {i} * n;")
        cpp_parts.append("#endif\n")

        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        # cpp_parts.append("    gpuTimer.start_timer();")
        matchstar_buffers = set()
        cudagraph_declared = False
        split_kernel_consumed = 0
        kernel_finish_generated = False
        kernel_consumed = 1
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            # if idx > 20:
            #     continue
            if split_first:
                if idx == 0 and op == "fused":
                    continue  # skip first fused kernel launch
            else:
                if idx == 0 and op == "split":
                    continue  # skip split kernel launch
            for b in meta.get('used_basis', []):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")

            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                if outname not in kernel_params:
                    kernel_params.append(f"{outname}")

            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    if f"{inp_name}_buf" not in kernel_params:
                        kernel_params.append(f"{inp_name}_buf")

            for inp in meta.get('matchstar_dep_inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")
            kernel_params.append(f"n")
            kernel_params.append(f"{meta['idx']}")
            # if meta.get('matchstar_outputs', []):
            kernel_params.append(f"W")
            for dep_name in meta.get('matchstar_dep_outputs', []):
                if dep_name not in kernel_params:
                    kernel_params.append(f"{dep_name}")
            needs_scan_carrys = []
            if meta.get('matchstar_outputs', []):
                for ms in meta.get('matchstar_outputs', []):
                    kernel_params.append(f"d_blk_carrys_{ms}")
                    if f"d_blk_carrys_{ms}" not in matchstar_buffers:
                        matchstar_buffers.add(f"d_blk_carrys_{ms}")
                        needs_scan_carrys.append(f"d_blk_carrys_{ms}")
            warm_up = meta.get('warm_up', False)

            if warm_up:
                cpp_parts.append(f"    // warm up")
                cpp_parts.append(f"    for (int iter = 0; iter < 50; ++iter) {{")
                cpp_parts.append(f"        {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
                for i in range(0, len(kernel_params), 5):
                    chunk = kernel_params[i:i+5]
                    line = ", ".join(chunk)
                    suffix = "," if i + 5 < len(kernel_params) else ""
                    cpp_parts.append(f"                {line}{suffix}")
                cpp_parts.append(f"        );")
                cpp_parts.append(f"    }}")
                cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
                if not split_first:
                    cpp_parts.append("    gpuTimer.start_timer();")

            if not split_first:
                if idx >= 0:
                    # cpp_parts.append("    gpuTimer.start_timer();")
                    cpp_parts.append(f"    // Launch kernel {meta['name']}")
                    cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
                    # for i, p in enumerate(kernel_params):
                    #     comma = ',' if i < len(kernel_params) - 1 else ''
                    #     cpp_parts.append(f"        {p}{comma}")
                    for i in range(0, len(kernel_params), 5):
                        chunk = kernel_params[i:i+5]
                        line = ", ".join(chunk)
                        # 如果后面还有参数就补个逗号
                        suffix = "," if i + 5 < len(kernel_params) else ""
                        cpp_parts.append(f"        {line}{suffix}")
                    cpp_parts.append(f"    );")
                    
                    for carry_buf in needs_scan_carrys:
                        cpp_parts.append(f"    // Scan carry for {carry_buf}")
                        cpp_parts.append(f"    cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, {carry_buf}, {carry_buf}, carry_op, initial, N_parts);")
                    cpp_parts.append("")
                    # cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
                    # cpp_parts.append("    gpuTimer.stop_timer();")
                    # cpp_parts.append(f"    std::cout << \"Kernel {idx} execution time: \" << gpuTimer.elapsed_time() << \" ms\" << std::endl;")
        # '''
        
        cpp_parts.append("    gpuTimer.stop_timer();")
        cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
        cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time();")
        cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
        cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
        cpp_parts.append("    std::cout << \"Throughput: \" << throughput << \" GB/s\" << std::endl;")
        
        # last_output = "alt22_buf"
        cpp_parts.append("""
    // Copy final output back to host for the last kernel's output to debug
    //std::vector<GPState> h_carrys(N_parts);
    //CHECK_CUDA_ERROR(cudaMemcpy(h_carrys.data(), d_blk_carrys_unbounded17, N_parts * sizeof(GPState), cudaMemcpyDeviceToHost));
    //std::ofstream carrys_out("fused_gpu_carrys.csv");
    //for (size_t i = 0; i < N_parts; ++i) {
    //    carrys_out << h_carrys[i].G << "," << h_carrys[i].P << "\\n";
    //}
    
    std::vector<uint32_t> final_output(n);
    int match_count = 0;
    //CHECK_CUDA_ERROR(cudaMemcpy(final_output.data(), unbounded_buf, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    //match_count = 0;
    //for (int i = 0; i < n; ++i) {
    //    if (final_output[i] != 0) {
    //        match_count += __builtin_popcount(final_output[i]);
    //    }
    //}
    //std::cout << "Match unbounded_buf count: " << match_count << std::endl;
    
    
    CHECK_CUDA_ERROR(cudaMemcpy(final_output.data(), """ + last_output + """, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    match_count = 0;
    std::vector<uint32_t> nonzero_indices;
    for (int i = 0; i < n; ++i) {
        if (final_output[i] != 0) {
            match_count += __builtin_popcount(final_output[i]);
            for (int bit = 0; bit < 32; ++bit) {
                if ((final_output[i] >> (31 - bit)) & 0x1) {
                    nonzero_indices.push_back(static_cast<uint32_t>(i * 32 + (31 - bit)));
                }
            }
        }
    }
    std::cout << "Total matches in final output (fused GPU): " << match_count << std::endl;
    std::cout << "Indices of non-zero bits in final output """ + last_output + """ (fused GPU): ";
    //std::ofstream out("fused_gpu_nonzero_indices.csv");
    for (int i = 0; i < nonzero_indices.size(); ++i) {
        uint32_t idx = nonzero_indices[i];
        if (i < 10) std::cout << idx << " ";
    //    out << idx << "\\n";
    }
    std::cout << std::endl;
    """)
        
        cpp_parts.append(f"\n#if 1")
        # cpp_parts.append("    CHECK_CUDA_ERROR(cudaFree(d_temp_storage));")
        # === OLD per-carry free path (commented; kept for reference) ===
        # for ms in sorted(matchstar_buffers):
        #     cpp_parts.append(f"    if ({ms} != nullptr) {{")
        #     cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({ms}));")
        #     cpp_parts.append("    }")
        # === END OLD per-carry free path ===
        cpp_parts.append("    if (d_blk_carrys_buf != nullptr) {")
        cpp_parts.append("        CHECK_CUDA_ERROR(cudaFree(d_blk_carrys_buf));")
        cpp_parts.append("    }")
        if use_contiguous_buffers:
            cpp_parts.append("    if (gpu_buf != nullptr) {")
            cpp_parts.append("        CHECK_CUDA_ERROR(cudaFree(gpu_buf));")
            cpp_parts.append("    }")
        else:
            for buf in sorted(intermediate_buffers):
                cpp_parts.append(f"    if ({buf}_buf != nullptr) {{")
                cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({buf}_buf));")
                cpp_parts.append("    }")
            
        cpp_parts.append("""
    // Free allocated memory
    for (int i = 0; i < 8; ++i) {
        if (basis[i] != nullptr) {
            CHECK_CUDA_ERROR(cudaFree(basis[i]));
        }
    }
#endif
    memory_needed_GB /= (1024.0 * 1024.0 * 1024.0);
    std::cout << "Total GPU memory used: " << memory_needed_GB << " GB" << std::endl;
    return py::make_tuple(py::array_t<uint32_t>(final_output.size(), final_output.data()), throughput, memory_needed_GB);
}
    """)
        cpp_code = "\n".join(cpp_parts)
        # with open(f"{Path('build') / 'generated_fused_kernels.cu'}", "a") as f:
        with open(filename, "a") as f:
            f.write(cpp_code)
        if self.logger:
            self.logger.info(f"✅ CUDA bindings C++ code generated at build/generated_fused_kernels.cu")
            
        # return "\n".join(cpp_parts)
        return host_func_name


    def generate_fused_rewrite_host_cpp_memreuse(
                                    self, kernels_meta: List[Dict], N_parts: int, args: Dict, version: str,
                                    memory_ctx: Optional[Dict[str, Any]],
                                    filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
                                    split_first: bool = False, prefix: int = 3200000
                                ) -> str:
        return self.generate_fused_rewrite_host_cpp(
            kernels_meta,
            N_parts,
            args,
            version,
            filename=filename,
            split_first=split_first,
            prefix=prefix,
            memory_ctx=memory_ctx,
            use_mem_reuse=True,
        )


    def generate_fused_rewrite_host_cpp_fusion_all(
                                    self, kernels_meta: List[Dict], N_parts: int, args: Dict, version: str,
                                    filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
                                    split_first: bool = False, prefix: int = 3200000
                                ) -> str:
        cpp_parts = []

        host_func_name = "launch_kernels_fusion_all"
        cpp_parts.append("\n")
        cpp_parts.append(f'py::tuple {host_func_name}(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {{')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        
        cpp_parts.append("""
    uint32_t* basis[8] = {nullptr};
    // Allocate memory for basis0~basis7
    for (int i = 0; i < 8; ++i) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&basis[i], n * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(basis[i], basis_host_ptr + i * n, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
        """)
        
        # cpp_parts.append(f'    n = std::min({args.n}, {prefix});  // for testing')
        cpp_parts.append("    N_parts = UP_DIV(n, block_size);")
        cpp_parts.append(f"    std::cout << \"Launching {timestamp} {version} kernels with n=\" << n << \", block_size=\" << block_size << std::endl;")
        
        cpp_parts.append(f"""
    std::cout << "N_parts: " << N_parts << " BLOCK_THREADS: " << BLOCK_THREADS << std::endl;
    uint32_t W = ROUND_UP(UP_DIV(n, N_parts), BLOCK_THREADS);
    uint32_t n_iters1 = UP_DIV(W, block_size);
    uint32_t n_iters = {args.niters};
    std::cout << "N_parts: " << N_parts << ", W: " << W << std::endl;
    std::cout << "Calculated n_iters1: " << n_iters1 << ", using n_iters: " << n_iters << std::endl;
    double memory_needed_GB = 8 * n * sizeof(uint32_t);
        """)
        
        # Device scan generation is disabled for fusion-all (python code commented).
        # cpp_parts.append("""
        # GPState* d_blk_carrys;
        # CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys, N_parts * sizeof(GPState)));
        # CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys, 0, N_parts * sizeof(GPState)));
        # 
        # void     *d_temp_storage = nullptr;
        # size_t   temp_storage_bytes = 0;
        # CarryCombineOp carry_op;
        # GPState initial = {0, 0};
        # cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, d_blk_carrys, d_blk_carrys, carry_op, initial, N_parts);
        # std::cout << "Allocated temporary storage of size: " << temp_storage_bytes << " bytes" << std::endl;
        # CHECK_CUDA_ERROR(cudaMalloc(&d_temp_storage, temp_storage_bytes));
        # CHECK_CUDA_ERROR(cudaMemset(d_temp_storage, 0, temp_storage_bytes));
        # """)

        estimated_buffers: Set[str] = set()
        matchstar_carrys: Set[str] = set()
        for meta in kernels_meta:
            for name in meta.get("inputs", []) or []:
                if name and name not in estimated_buffers:
                    estimated_buffers.add(name)
            for name in meta.get("outputs", []) or []:
                if name and name not in estimated_buffers:
                    estimated_buffers.add(name)
            for ms in meta.get("matchstar_outputs", []) or []:
                if ms and ms not in matchstar_carrys:
                    matchstar_carrys.add(ms)
            for inputs in meta.get("matchstar_inputs", []) or []:
                for name in inputs.keys():
                    if name and name not in estimated_buffers:
                        estimated_buffers.add(name)
            for name in meta.get("matchstar_dep_inputs", []) or []:
                if name and name not in estimated_buffers:
                    estimated_buffers.add(name)

        estimated_count = len(estimated_buffers)
        matchstar_count = len(matchstar_carrys)
        cpp_parts.append(f"""
    size_t estimated_bytes = (8 + {estimated_count}) * n * sizeof(uint32_t);
    size_t matchstar_bytes = {matchstar_count} * N_parts * sizeof(GPState);
    std::cout << "Estimated GPU buffer memory: "
              << (estimated_bytes / (1024.0 * 1024.0 * 1024.0))
              << " GB" << std::endl;
    std::cout << "Estimated GPU buffer count: " << {estimated_count} << std::endl;
    std::cout << "Estimated MatchStar carry memory: "
              << (matchstar_bytes / (1024.0 * 1024.0 * 1024.0))
              << " GB" << std::endl;
    std::cout << "Estimated MatchStar carry count: " << {matchstar_count} << std::endl;
        """)
        cpp_parts.append("#if 1")
        for meta in kernels_meta:
            for ms in meta.get('matchstar_outputs', []):
                cpp_parts.append(f"    GPState* d_blk_carrys_{ms} = nullptr;")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys_{ms}, N_parts * sizeof(GPState)));")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys_{ms}, 0, N_parts * sizeof(GPState)));")
        cpp_parts.append("#endif\n")
        
        def _emit_planned_alloc_stats(
            parts: List[str],
            metas: List[Dict[str, Any]],
        ) -> None:
            alloc_buffers = set()
            for meta in metas:
                for inp in meta.get('inputs', []) or []:
                    if inp:
                        alloc_buffers.add(inp)
                for outp in meta.get('outputs', []) or []:
                    if outp:
                        alloc_buffers.add(outp)
                for inputs in meta.get('matchstar_inputs', []) or []:
                    for inp_name in inputs.keys():
                        if inp_name:
                            alloc_buffers.add(inp_name)
                for inp in meta.get('matchstar_dep_inputs', []) or []:
                    if inp:
                        alloc_buffers.add(inp)
            alloc_count = len(alloc_buffers)
            parts.append(f"""
    size_t planned_bytes = {alloc_count} * n * sizeof(uint32_t);
    std::cout << "Planned GPU buffer memory (pre-alloc): "
              << (planned_bytes / (1024.0 * 1024.0 * 1024.0))
              << " GB" << std::endl;
    std::cout << "Planned GPU buffer count (pre-alloc): " << {alloc_count} << std::endl;
            """)
            
        _emit_planned_alloc_stats(cpp_parts, kernels_meta)
        intermediate_buffers = set()
        matchstar_buffers = set()
        last_output = None
        split_count = 0
        cpp_parts.append("#if 1")
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            if op == "split":
                split_count += 1
            cc_count = 0
            if idx == 0:
                for outp in meta.get('outputs', []):
                    if "CC__" in outp:
                        cc_count += 1
            for b in meta.get('used_basis', []):
                kernel_params.append(f"basis[{b}]")
            for inp in meta.get('inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")
                if inp not in intermediate_buffers:
                    cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(inp)
                    cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
            
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                if outname not in kernel_params:
                    kernel_params.append(f"{outname}")
                if outp not in intermediate_buffers:
                    cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(outp)
                    cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
                last_output = outname
            
            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    if f"{inp_name}_buf" not in kernel_params:
                        kernel_params.append(f"{inp_name}_buf")
                        if inp_name not in intermediate_buffers:
                            cpp_parts.append(f"    uint32_t* {inp_name}_buf = nullptr;")
                            cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp_name}_buf, n * sizeof(uint32_t)));")
                            cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp_name}_buf, 0, n * sizeof(uint32_t)));")
                            intermediate_buffers.add(inp_name)
                            cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
            for inp in meta.get('matchstar_dep_inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")
                    if inp not in intermediate_buffers:
                        cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                        intermediate_buffers.add(inp)
                        cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
        cpp_parts.append("#endif\n")

        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        # cpp_parts.append("    gpuTimer.start_timer();")
        matchstar_buffers = set()
        cudagraph_declared = False
        split_kernel_consumed = 0
        kernel_finish_generated = False
        kernel_consumed = 1
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            if op == "split":
                split_count += 1
            for b in meta.get('used_basis', []):
                kernel_params.append(f"basis[{b}]")
            for inp in meta.get('inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")

            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                if outname not in kernel_params:
                    kernel_params.append(f"{outname}")
                last_output = outname
            
            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    if f"{inp_name}_buf" not in kernel_params:
                        kernel_params.append(f"{inp_name}_buf")
            for inp in meta.get('matchstar_dep_inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")
            kernel_params.append(f"n")
            kernel_params.append(f"{meta['idx']}")
            kernel_params.append(f"W")
            for dep_name in meta.get('matchstar_dep_outputs', []):
                if dep_name not in kernel_params:
                    kernel_params.append(f"{dep_name}")
            needs_scan_carrys = []
            if meta.get('matchstar_outputs', []):
                for ms in meta.get('matchstar_outputs', []):
                    kernel_params.append(f"d_blk_carrys_{ms}")
                    if f"d_blk_carrys_{ms}" not in matchstar_buffers:
                        matchstar_buffers.add(f"d_blk_carrys_{ms}")
                        needs_scan_carrys.append(f"d_blk_carrys_{ms}")
            warm_up = meta.get('warm_up', False)

            if warm_up:
                cpp_parts.append(f"    // warm up")
                cpp_parts.append(f"    for (int iter = 0; iter < 10; ++iter) {{")
                cpp_parts.append(f"        {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
                for i in range(0, len(kernel_params), 5):
                    chunk = kernel_params[i:i+5]
                    line = ", ".join(chunk)
                    suffix = "," if i + 5 < len(kernel_params) else ""
                    cpp_parts.append(f"                {line}{suffix}")
                cpp_parts.append(f"        );")
                cpp_parts.append(f"    }}")
                cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
                if not split_first:
                    cpp_parts.append("    gpuTimer.start_timer();")

            if not split_first:
                if idx >= 0:
                    cpp_parts.append(f"    // Launch kernel {meta['name']}")
                    cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
                    for i in range(0, len(kernel_params), 5):
                        chunk = kernel_params[i:i+5]
                        line = ", ".join(chunk)
                        suffix = "," if i + 5 < len(kernel_params) else ""
                        cpp_parts.append(f"        {line}{suffix}")
                    cpp_parts.append(f"    );")
                    
                    for carry_buf in needs_scan_carrys:
                        cpp_parts.append(f"    // Scan carry for {carry_buf}")
                        # cub::DeviceScan::ExclusiveScan(...) is disabled in fusion-all.
                        cpp_parts.append(f"    // cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, {carry_buf}, {carry_buf}, carry_op, initial, N_parts);")
                    cpp_parts.append("")
        cpp_parts.append("    gpuTimer.stop_timer();")
        cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
        cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time();")
        cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
        cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
        cpp_parts.append("    std::cout << \"Throughput: \" << throughput << \" GB/s\" << std::endl;")

        cpp_parts.append("""
    // Copy final output back to host for the last kernel's output to debug
    //std::vector<GPState> h_carrys(N_parts);
    //CHECK_CUDA_ERROR(cudaMemcpy(h_carrys.data(), d_blk_carrys_unbounded17, N_parts * sizeof(GPState), cudaMemcpyDeviceToHost));
    //std::ofstream carrys_out("fused_gpu_carrys.csv");
    //for (size_t i = 0; i < N_parts; ++i) {
    //    carrys_out << h_carrys[i].G << "," << h_carrys[i].P << "\\n";
    //}
    
    std::vector<uint32_t> final_output(n);
    int match_count = 0;
    //CHECK_CUDA_ERROR(cudaMemcpy(final_output.data(), unbounded_buf, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    //match_count = 0;
    //for (int i = 0; i < n; ++i) {
    //    if (final_output[i] != 0) {
    //        match_count += __builtin_popcount(final_output[i]);
    //    }
    //}
    //std::cout << "Match unbounded_buf count: " << match_count << std::endl;
    
    
    CHECK_CUDA_ERROR(cudaMemcpy(final_output.data(), """ + last_output + """, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    match_count = 0;
    std::vector<uint32_t> nonzero_indices;
    for (int i = 0; i < n; ++i) {
        if (final_output[i] != 0) {
            match_count += __builtin_popcount(final_output[i]);
            for (int bit = 0; bit < 32; ++bit) {
                if ((final_output[i] >> (31 - bit)) & 0x1) {
                    nonzero_indices.push_back(static_cast<uint32_t>(i * 32 + (31 - bit)));
                }
            }
        }
    }
    std::cout << "Total matches in final output (fused GPU): " << match_count << std::endl;
    std::cout << "Indices of non-zero bits in final output """ + last_output + """ (fused GPU): ";
    //std::ofstream out("fused_gpu_nonzero_indices.csv");
    for (int i = 0; i < nonzero_indices.size(); ++i) {
        uint32_t idx = nonzero_indices[i];
        if (i < 10) std::cout << idx << " ";
    //    out << idx << "\\n";
    }
    std::cout << std::endl;
    """)
        
        cpp_parts.append(f"\n#if 1")
        # cpp_parts.append("    CHECK_CUDA_ERROR(cudaFree(d_temp_storage));")
        for ms in sorted(matchstar_buffers):
            cpp_parts.append(f"    if ({ms} != nullptr) {{")
            cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({ms}));")
            cpp_parts.append("    }")
        for buf in sorted(intermediate_buffers):
            cpp_parts.append(f"    if ({buf}_buf != nullptr) {{")
            cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({buf}_buf));")
            cpp_parts.append("    }")
            
        cpp_parts.append("""
    // Free allocated memory
    for (int i = 0; i < 8; ++i) {
        if (basis[i] != nullptr) {
            CHECK_CUDA_ERROR(cudaFree(basis[i]));
        }
    }
#endif
    memory_needed_GB /= (1024.0 * 1024.0 * 1024.0);
    std::cout << "Total GPU memory used: " << memory_needed_GB << " GB" << std::endl;
    return py::make_tuple(py::array_t<uint32_t>(final_output.size(), final_output.data()), throughput, memory_needed_GB);
}
        """)
        cpp_code = "\n".join(cpp_parts)
        with open(filename, "a") as f:
            f.write(cpp_code)
        return host_func_name
