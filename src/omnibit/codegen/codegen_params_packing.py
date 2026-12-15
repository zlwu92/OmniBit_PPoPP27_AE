from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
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
timestamp = datetime.now().strftime("%Y%m%d")

class CodegenParamsPacking:

    def __init__(self, *args, **kwargs) -> None:
        self._mem_reuse_summary: Dict[str, Any] = {}
        super().__init__(*args, **kwargs)

    def generate_fused_packing_kernels(self, 
                                       kernel_groups: List[List[object]], 
                                       blocksize: int = 128,
                                       filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
                                       memory_ctx: Optional[Dict[str, Any]] = None,
                                    ) -> Dict:
        """
        Generate CUDA code for fused kernels (list of instruction groups). 
        """
        self.blocksize = blocksize
        parts = []
        parts.append('')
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

        all_globals: Set[str] = set()
        for instrs in kernel_groups:
            for name in getattr(instrs, "global_vars", None) or []:
                if BASIS_RE.match(name):
                    all_globals.add(name)
                else:
                    all_globals.add(f"{name}_buf")

        order_index: Dict[str, int] = {}
        order_counter = 0

        def _note_order(name: str | None) -> None:
            nonlocal order_counter
            if not name:
                return
            base = name[:-4] if name.endswith("_buf") else name
            if base.startswith("basis") or base.startswith("CC__"):
                return
            if base not in order_index:
                order_index[base] = order_counter
                order_index[f"{base}_buf"] = order_counter
                order_counter += 1

        for instrs in kernel_groups:
            for inst in instrs:
                _note_order(getattr(inst, "lhs", None))
                for var in getattr(inst, "uses", None) or []:
                    _note_order(var)
                io = getattr(inst, "kernel_io", None) or {}
                for var in (io.get("inputs") or {}).keys():
                    _note_order(var)

        def _order_for_name(name: str) -> int:
            base = name[:-4] if name.endswith("_buf") else name
            return order_index.get(base, order_index.get(name, 1 << 30))

        def _global_sort_key(var_name: str) -> tuple:
            if var_name.startswith("basis") and var_name[5:].isdigit():
                return (0, int(var_name[5:]), var_name)
            if var_name.startswith("CC__"):
                return (1, 0, var_name)
            return (2, _order_for_name(var_name), var_name)

        def _is_cc_buf(name: str) -> bool:
            return name.startswith("CC__") or name.startswith("basis")

        if memory_ctx:
            # 只保留 CC 的全局输出/输入缓冲
            all_globals_list = sorted(
                (x for x in all_globals if _is_cc_buf(x)),
                key=_global_sort_key
            )
            prefix_len = len(all_globals_list)
        else:
            all_globals_list = sorted(all_globals, key=_global_sort_key)
        # print(f"[CodegenParamsPacking] all_globals_list: {all_globals_list}")
        def _global_index(var_name: str) -> int:
            try:
                return all_globals_list.index(var_name)
            except ValueError:
                return -1
            
        if memory_ctx:
            max_concurrent = memory_ctx.get("max_concurrent_globals", 0)
            print(f"[CodegenParamsPacking] max_concurrent_globals: {max_concurrent} with register resuse.")
            # print(memory_ctx['global_var_slots'])
        
        for group_idx, instrs in enumerate(kernel_groups):
            fused_kname = f'fused_kernel_packing_{group_idx}'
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

                if self._is_matchstar(rhs):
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
                    stripped_rhs = self._strip_semicolon(rhs)
                    used_basis_set |= set(self._collect_basis_indices(stripped_rhs))

                matchstar_deps = io.get("matchstar_deps", []) or []
                if matchstar_deps:
                    matchstar_deps = sorted(
                        matchstar_deps,
                        key=lambda dep: dep.get("output") or dep.get("var") or "",
                    )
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

            param_list: List[str] = []
            param_list.append('uint32_t* input_buf')

            param_list.append('uint32_t n')
            param_list.append('uint32_t kernel_idx')
            param_list.append('uint32_t W')
            matchstar_dep_outputs_list = []
            for dep_name in sorted(dependent_matchstar_deps):
                param_list.append(f'GPState* d_blk_carrys_{dep_name}')
                matchstar_dep_outputs_list.append(f"d_blk_carrys_{dep_name}")
            for ms in matchstar_outputs:
                param_list.append(f'GPState* d_blk_carrys_{ms}')
            # param_list.append('GPState* d_blk_carrys')

            fused_body = _emit_fused_kernel_prologue(fused_kname, param_list)

            # load all inputs
            declared_vars: Set[str] = set()
            for b in sorted(used_basis_set):
                # fused_body.append(f'        uint32_t basis{b}_val = basis{b}[tid];')
                index = _global_index(f'basis{b}')
                fused_body.append(f'        uint32_t basis{b}_val = input_buf[n * {index} + tid];')
                declared_vars.add(f'basis{b}_val')
            for name in sorted(other_inputs):
                dep_meta = dependent_matchstar_deps.get(name)
                if dep_meta is None:
                    # fused_body.append(f'        uint32_t {name} = {name}_buf[tid];')
                    if memory_ctx is None:
                        index = _global_index(f'{name}_buf')
                        fused_body.append(f'        uint32_t {name} = input_buf[n * {index} + tid];')
                    else:
                        if "CC__" in name:
                            index = _global_index(f'{name}_buf')
                            fused_body.append(f'        uint32_t {name} = input_buf[n * {index} + tid];')
                        else:
                            slot_id = memory_ctx['global_var_slots'][name]
                            fused_body.append(f'        uint32_t {name} = input_buf[n * {prefix_len + slot_id} + tid]; // Reused global buffer slot {slot_id}')
                    declared_vars.add(name)

            for inst in instrs:
                lhs = getattr(inst, "lhs", "")
                rhs = self._strip_semicolon(getattr(inst, "rhs", ""))
                stripped_rhs = self._strip_semicolon(rhs)
                if self._is_advance(rhs):
                    params_in_order = []
                    idents = self._collect_idents(stripped_rhs)
                    for name in idents:
                        if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                            continue
                        if BASIS_RE.match(name):
                            continue
                        params_in_order.append(name)
                    # fused_body.append(f'        uint32_t {lhs}_t = tid ? {params_in_order[0]}_buf[tid - 1] : 0;')
                    if memory_ctx is None:
                        index = _global_index(f'{params_in_order[0]}_buf')
                        fused_body.append(f'        uint32_t {lhs}_t = tid ? input_buf[n * {index} + tid - 1] : 0;')
                    else:
                        if "CC__" in name:
                            index = _global_index(f'{params_in_order[0]}_buf')
                            fused_body.append(f'        uint32_t {lhs}_t = tid ? input_buf[n * {index} + tid - 1] : 0;')
                        else:
                            slot_id = memory_ctx['global_var_slots'][params_in_order[0]]
                            fused_body.append(f'        uint32_t {lhs}_t = tid ? input_buf[n * {prefix_len + slot_id} + tid - 1] : 0; // Reused global buffer slot {slot_id}')
                    declared_vars.add(f'{lhs}_t')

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
                rhs = self._strip_semicolon(getattr(inst, "rhs", ""))
                stripped_rhs = self._strip_semicolon(rhs)
                expr = self._translate_advance_in_expr(stripped_rhs)
                needs_global_write = bool(lhs) and lhs in global_outputs
                io = getattr(inst, "kernel_io", None) or {}
                matchstar_deps = io.get("matchstar_deps", []) or []
                if matchstar_deps:
                    matchstar_deps = sorted(
                        matchstar_deps,
                        key=lambda dep: dep.get("output") or dep.get("var") or "",
                    )
                matchstar_dep_outputs = [
                    dep.get("output") or dep.get("var")
                    for dep in matchstar_deps
                    if dep.get("output") or dep.get("var")
                ]
                matchstar_dep_inputs = [list(dep.get("args", [])) for dep in matchstar_deps]
                
                output_instr_map[lhs] = rhs
                matchstar_consumers = io.get("matchstar_consumers", [])
                needs_global_write |= bool(matchstar_consumers)
                if matchstar_deps:
                    for i in range(len(matchstar_dep_outputs)):
                        if matchstar_dep_outputs[i] not in generated_dependent_matchstar:
                            generated_dependent_matchstar.add(matchstar_dep_outputs[i])
                            inputs = matchstar_dep_inputs[i]
                            # '''
                            fused_body.append(f'        // global MatchStar for {matchstar_dep_outputs[i]}')
                            if matchstar_cnt == 0:
                                # fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                                # fused_body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                                if memory_ctx is None:
                                    index = _global_index(f'{inputs[0]}_buf')
                                    fused_body.append(f'        uint32_t M_word = input_buf[n * {index} + tid];')
                                    index = _global_index(f'{inputs[1]}_buf')
                                    fused_body.append(f'        uint32_t C_word = input_buf[n * {index} + tid];')
                                else:
                                    if "CC__" in inputs[0]:
                                        index = _global_index(f'{inputs[0]}_buf')
                                        fused_body.append(f'        uint32_t M_word = input_buf[n * {index} + tid];')
                                    else:
                                        slot_id = memory_ctx['global_var_slots'][inputs[0]]
                                        fused_body.append(f'        uint32_t M_word = input_buf[n * {prefix_len + slot_id} + tid]; // Reused global buffer slot {slot_id}')
                                    if "CC__" in inputs[1]:
                                        index = _global_index(f'{inputs[1]}_buf')
                                        fused_body.append(f'        uint32_t C_word = input_buf[n * {index} + tid];')
                                    else:
                                        slot_id = memory_ctx['global_var_slots'][inputs[1]]
                                        fused_body.append(f'        uint32_t C_word = input_buf[n * {prefix_len + slot_id} + tid]; // Reused global buffer slot {slot_id}')
                                fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                                fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                                fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                                fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                                fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                                fused_body.append(f'        GPState prefix_gp;')
                                fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                                # fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys[blockIdx.x].G, 0}};')
                                fused_body.append("")
                                
                                fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                                fused_body.append("")
                                
                            if matchstar_cnt > 0:
                                # fused_body.append(f'        M_word = {inputs[0]}_buf[tid];')
                                # fused_body.append(f'        C_word = {inputs[1]}_buf[tid];')
                                if memory_ctx is None:
                                    index = _global_index(f'{inputs[0]}_buf')
                                    fused_body.append(f'        M_word = input_buf[n * {index} + tid];')
                                    index = _global_index(f'{inputs[1]}_buf')
                                    fused_body.append(f'        C_word = input_buf[n * {index} + tid];')
                                else:
                                    if "CC__" in inputs[0]:
                                        index = _global_index(f'{inputs[0]}_buf')
                                        fused_body.append(f'        M_word = input_buf[n * {index} + tid];')
                                    else:
                                        slot_id = memory_ctx['global_var_slots'][inputs[0]]
                                        fused_body.append(f'        M_word = input_buf[n * {prefix_len + slot_id} + tid]; // Reused global buffer slot {slot_id}')
                                    if "CC__" in inputs[1]:
                                        index = _global_index(f'{inputs[1]}_buf')
                                        fused_body.append(f'        C_word = input_buf[n * {index} + tid];')
                                    else:
                                        slot_id = memory_ctx['global_var_slots'][inputs[1]]
                                        fused_body.append(f'        C_word = input_buf[n * {prefix_len + slot_id} + tid]; // Reused global buffer slot {slot_id}')
                                fused_body.append(f'        T0 = M_word & C_word;')
                                fused_body.append(f'        T0_plus_C = T0 + C_word;')
                                fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                                fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                                fused_body.append(f'        thread_input = {{G_val, P_val}};')
                                fused_body.append(f'        prefix_gp = GPState();')
                                fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                                # fused_body.append(f'        initial_carry_state = {{d_blk_carrys[blockIdx.x].G, 0}};')
                                fused_body.append("")
                                
                                fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                                fused_body.append("")
                            
                            if matchstar_out_cnt == 0:
                                fused_body.append(f'        uint32_t T1 = T0_plus_C + prefix_gp.G;')
                                fused_body.append(f'        uint32_t T2 = T1 ^ C_word;')
                                fused_body.append(f'        uint32_t M2 = T2 | M_word;')
                                if memory_ctx is None:
                                    index = _global_index(f'{matchstar_dep_outputs[i]}_buf')
                                    fused_body.append(f'        uint32_t* {matchstar_dep_outputs[i]}_buf = input_buf + n * {index};')
                                else:
                                    if "CC__" in matchstar_dep_outputs[i]:
                                        index = _global_index(f'{matchstar_dep_outputs[i]}_buf')
                                        fused_body.append(f'        uint32_t* {matchstar_dep_outputs[i]}_buf = input_buf + n * {index};')
                                    else:
                                        slot_id = memory_ctx['global_var_slots'][matchstar_dep_outputs[i]]
                                        fused_body.append(f'        uint32_t* {matchstar_dep_outputs[i]}_buf = input_buf + n * {prefix_len + slot_id}; // Reused global buffer slot {slot_id}')
                                fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                                fused_body.append("")
                                # matchstar_out_cnt += 1
                                
                            if matchstar_out_cnt > 0:
                                fused_body.append(f'        T1 = T0_plus_C + prefix_gp.G;')
                                fused_body.append(f'        T2 = T1 ^ C_word;')
                                fused_body.append(f'        M2 = T2 | M_word;')
                                if memory_ctx is None:
                                    index = _global_index(f'{matchstar_dep_outputs[i]}_buf')
                                    fused_body.append(f'        uint32_t* {matchstar_dep_outputs[i]}_buf = input_buf + n * {index};')
                                else:
                                    if "CC__" in matchstar_dep_outputs[i]:
                                        index = _global_index(f'{matchstar_dep_outputs[i]}_buf')
                                        fused_body.append(f'        uint32_t* {matchstar_dep_outputs[i]}_buf = input_buf + n * {index};')
                                    else:
                                        slot_id = memory_ctx['global_var_slots'][matchstar_dep_outputs[i]]
                                        fused_body.append(f'        uint32_t* {matchstar_dep_outputs[i]}_buf = input_buf + n * {prefix_len + slot_id}; // Reused global buffer slot {slot_id}')
                                fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                                fused_body.append("")
                                # matchstar_out_cnt += 1
                            matchstar_out_cnt += 1
                            matchstar_cnt += 1
                            fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                            fused_body.append(f'        {{')
                            fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                            fused_body.append(f'            d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x] = block_carry_out;')
                            # fused_body.append(f'            d_blk_carrys[blockIdx.x] = block_carry_out;')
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
            
                if self._is_matchstar(rhs):
                    inputs = self._collect_idents(rhs)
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
                        # fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys[blockIdx.x].G, 0}};')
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
                        # fused_body.append(f'        initial_carry_state = {{d_blk_carrys[blockIdx.x].G, 0}};')
                        fused_body.append("")
                        
                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append("")
                    matchstar_cnt += 1
                    fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                    fused_body.append(f'        {{')
                    fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                    fused_body.append(f'            d_blk_carrys_{lhs}[blockIdx.x] = block_carry_out;')
                    # fused_body.append(f'            d_blk_carrys[blockIdx.x] = block_carry_out;')
                    fused_body.append(f'        }}')
                    fused_body.append(f'        __syncthreads();')
                    fused_body.append("")
                    # '''
                else:
                    # Normal expression handling
                    expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_val', expr)
                    if lhs not in declared_vars:
                        fused_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                        declared_vars.add(lhs)
                    else:
                        fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
                    if self._is_advance(rhs):
                        params_in_order = []
                        idents = self._collect_idents(stripped_rhs)
                        for name in idents:
                            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                                continue
                            if BASIS_RE.match(name):
                                continue
                            params_in_order.append(name)
                        # fused_body.append(f'        if (tid > 0)  {lhs} |= (({params_in_order[0]}_buf[tid - 1] >> 31));  // Advance special handling')
                        fused_body.append(f'        if ({lhs}_t > 0)  {lhs}_t = ({lhs}_t >> 31);')
                        fused_body.append(f'        {lhs} |= {lhs}_t;  // Advance special handling')
                    if needs_global_write:
                        if memory_ctx is None:
                            store_code_lines.append(f'        uint32_t* {lhs}_buf = input_buf + n * {_global_index(f"{lhs}_buf")};')
                            store_code_lines.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                        else:
                            if "CC__" in lhs:
                                store_code_lines.append(f'        uint32_t* {lhs}_buf = input_buf + n * {_global_index(f"{lhs}_buf")};')
                            else:
                                slot_id = memory_ctx['global_var_slots'][lhs]
                                store_code_lines.append(f'        uint32_t* {lhs}_buf = input_buf + n * {prefix_len + slot_id};')
                            store_code_lines.append(f'        {lhs}_buf[tid] = {lhs};')
                        store_vars.append(lhs)
                        final_output = lhs

            fused_body.append("")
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
                # 'matchstar_dep_inputs': sorted(dependent_matchstar_inputs),
                'matchstar_dep_inputs': dependent_matchstar_inputs,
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
        with open(filename, "a") as f:
            f.write(cuda_source)

        return result


    def generate_fused_packing_host_cpp(
            self, kernels_meta: List[Dict], 
            kernel_groups: List[List[object]], 
            N_parts: int, args: Dict, version: str,
            filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
            split_first: bool = False, prefix: int = 3200000,
            memory_ctx: Optional[Dict[str, Any]] = None,
        ) -> str:
    
        cpp_parts = []

        host_func_name = "launch_packing_kernels"
        cpp_parts.append("\n")
        cpp_parts.append(f'py::tuple {host_func_name}(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {{')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        
        # Preserve the host-provided n for reusable compiled modules.
        # cpp_parts.append(f'    n = std::min({args.n}, {prefix});  // for testing')
        cpp_parts.append("    N_parts = UP_DIV(n, block_size);")
        cpp_parts.append(f"    std::cout << \"Launching {timestamp} {version} kernels with n=\" << n << \", block_size=\" << block_size << std::endl;")

        cpp_parts.append(scan_setup_block(str(args.niters)))

        cpp_parts.append("#if 1")
        for meta in kernels_meta:
            for ms in meta.get('matchstar_outputs', []):
                cpp_parts.append(f"    GPState* d_blk_carrys_{ms} = nullptr;")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys_{ms}, N_parts * sizeof(GPState)));")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys_{ms}, 0, N_parts * sizeof(GPState)));")
        
        all_globals: Set[str] = set()

        for instrs in kernel_groups:
            for name in getattr(instrs, "global_vars", None) or []:
                if BASIS_RE.match(name):
                    all_globals.add(name)
                else:
                    all_globals.add(f"{name}_buf")
                    

        order_index: Dict[str, int] = {}
        order_counter = 0

        def _note_order(name: str | None) -> None:
            nonlocal order_counter
            if not name:
                return
            base = name[:-4] if name.endswith("_buf") else name
            if base.startswith("basis") or base.startswith("CC__"):
                return
            if base not in order_index:
                order_index[base] = order_counter
                order_index[f"{base}_buf"] = order_counter
                order_counter += 1

        for instrs in kernel_groups:
            for inst in instrs:
                _note_order(getattr(inst, "lhs", None))
                for var in getattr(inst, "uses", None) or []:
                    _note_order(var)
                io = getattr(inst, "kernel_io", None) or {}
                for var in (io.get("inputs") or {}).keys():
                    _note_order(var)

        def _order_for_name(name: str) -> int:
            base = name[:-4] if name.endswith("_buf") else name
            return order_index.get(base, order_index.get(name, 1 << 30))

        def _global_sort_key(var_name: str) -> tuple:
            if var_name.startswith("basis") and var_name[5:].isdigit():
                return (0, int(var_name[5:]), var_name)
            if var_name.startswith("CC__"):
                return (1, 0, var_name)
            return (2, _order_for_name(var_name), var_name)

        def _is_cc_buf(name: str) -> bool:
            return name.startswith("CC__") or name.startswith("basis")

        if memory_ctx:
            # 只保留 CC 的全局输出/输入缓冲
            all_globals_list = sorted(
                (x for x in all_globals if _is_cc_buf(x)),
                key=_global_sort_key
            )
        else:
            all_globals_list = sorted(all_globals, key=_global_sort_key)

        # print(f"[CodegenParamsPacking] all_globals_list: {all_globals_list}")
        def _global_index(var_name: str) -> int:
            try:
                return all_globals_list.index(var_name)
            except ValueError:
                return -1
            
        cpp_parts.append("    // Allocate GPU memory pool for intermediate buffers")
        max_concurrent = len(all_globals_list)
        if memory_ctx:
            max_concurrent = memory_ctx.get("max_concurrent_globals", 0) + len(all_globals_list)
            prefix_len = len(all_globals_list)
        cpp_parts.append(f"    size_t pool_size = {max_concurrent} * n * sizeof(uint32_t);")
        cpp_parts.append("    memory_needed_GB += pool_size;")
        cpp_parts.append("    std::cout << \"Allocated GPU memory pool of size: \" << (pool_size / (1024.0 * 1024.0 * 1024.0)) << \" GB\" << std::endl;")
        cpp_parts.append("    uint32_t* input_buf = nullptr;")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaMalloc((void**)&input_buf, pool_size));")
        
        intermediate_buffers = set()
        matchstar_buffers = set()
        last_output = None
        split_count = 0
        # '''
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            # print(f"[kernel launch] Preparing to launch kernel idx={idx}, op={op}")
            for b in meta.get('used_basis', []):
                # kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
                cpp_parts.append(f"    uint32_t* basis{b} = input_buf + n * {_global_index(f'basis{b}')};")
            for inp in meta.get('inputs', []):
                kernel_params.append(f"{inp}_buf")
                if inp not in intermediate_buffers:
                    # Allocate intermediate buffer for this input
                    # cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                    # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                    # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(inp)
                    if memory_ctx is None:
                        cpp_parts.append(f"    uint32_t* {inp}_buf = input_buf + n * {_global_index(f'{inp}_buf')};")
                    else:
                        if "CC__" in inp:
                            cpp_parts.append(f"    uint32_t* {inp}_buf = input_buf + n * {_global_index(f'{inp}_buf')};")
                        else:
                            slot_id = memory_ctx['global_var_slots'][inp]
                            cpp_parts.append(f"    uint32_t* {inp}_buf = input_buf + n * {prefix_len + slot_id}; // Reused global buffer slot {slot_id}")
            
            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                kernel_params.append(f"{outname}")
                last_output = outname
                if outp not in intermediate_buffers:
                    # cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                    # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                    # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(outp)
                    if memory_ctx is None:
                        cpp_parts.append(f"    uint32_t* {outname} = input_buf + n * {_global_index(outname)};")
                    else:
                        if "CC__" in outp:
                            cpp_parts.append(f"    uint32_t* {outname} = input_buf + n * {_global_index(outname)};")
                        else:
                            slot_id = memory_ctx['global_var_slots'][outp]
                            cpp_parts.append(f"    uint32_t* {outname} = input_buf + n * {prefix_len + slot_id};")
            
            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    if f"{inp_name}_buf" not in kernel_params:
                        kernel_params.append(f"{inp_name}_buf")
                        if inp_name not in intermediate_buffers:
                            # Allocate intermediate buffer for this input
                            # cpp_parts.append(f"    uint32_t* {inp_name}_buf = nullptr;")
                            # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp_name}_buf, n * sizeof(uint32_t)));")
                            # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp_name}_buf, 0, n * sizeof(uint32_t)));")
                            intermediate_buffers.add(inp_name)
                            if memory_ctx is None:
                                cpp_parts.append(f"    uint32_t* {inp_name}_buf = input_buf + n * {_global_index(f'{inp_name}_buf')};")
                            else:
                                if "CC__" in inp_name:
                                    cpp_parts.append(f"    uint32_t* {inp_name}_buf = input_buf + n * {_global_index(f'{inp_name}_buf')};")
                                else:
                                    slot_id = memory_ctx['global_var_slots'][inp_name]
                                    cpp_parts.append(f"    uint32_t* {inp_name}_buf = input_buf + n * {prefix_len + slot_id};")
            for inp in meta.get('matchstar_dep_inputs', []):
                if f"{inp}_buf" not in kernel_params:
                    kernel_params.append(f"{inp}_buf")
                    if inp not in intermediate_buffers:
                        # Allocate intermediate buffer for this input
                        # cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                        # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                        # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                        intermediate_buffers.add(inp)
                        if memory_ctx is None:
                            cpp_parts.append(f"    uint32_t* {inp}_buf = input_buf + n * {_global_index(f'{inp}_buf')};")
                        else:
                            if "CC__" in inp:
                                cpp_parts.append(f"    uint32_t* {inp}_buf = input_buf + n * {_global_index(f'{inp}_buf')};")
                            else:
                                slot_id = memory_ctx['global_var_slots'][inp]
                                cpp_parts.append(f"    uint32_t* {inp}_buf = input_buf + n * {prefix_len + slot_id};")
        cpp_parts.append("    // Allocate memory for basis0~basis7")
        # cpp_parts.append("    for (int i = 0; i < 8; ++i) {")
        for i in range(8):
            cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemcpy(basis{i}, basis_host_ptr + {i} * n, n * sizeof(uint32_t), cudaMemcpyHostToDevice));")
        # cpp_parts.append("    }")
        cpp_parts.append("#endif\n")

        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        cpp_parts.append("#if 1")

        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            kernel_params.append(f"input_buf")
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
            # kernel_params.append(f"d_blk_carrys")
            # if f"d_blk_carrys" not in matchstar_buffers:
            #     matchstar_buffers.add(f"d_blk_carrys")
            #     needs_scan_carrys.append(f"d_blk_carrys")

            if idx == 0:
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
                cpp_parts.append("    gpuTimer.start_timer();")

            if idx >= 0:
                cpp_parts.append(f"    // Launch kernel {meta['name']}")
                cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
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

        cpp_parts.append("#endif\n")
        cpp_parts.append("    gpuTimer.stop_timer();")
        cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
        cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time();")
        cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
        cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
        cpp_parts.append("    std::cout << \"Throughput: \" << throughput << \" GB/s\" << std::endl;")
        
        cpp_parts.append(final_output_debug_block(last_output))

        cpp_parts.append("    CHECK_CUDA_ERROR(cudaFree(input_buf));")
        cpp_parts.append("    memory_needed_GB /= (1024.0 * 1024.0 * 1024.0);")
        cpp_parts.append("    std::cout << \"Total GPU memory used (GB): \" << memory_needed_GB << std::endl;")
        cpp_parts.append("    return py::make_tuple(py::array_t<uint32_t>(final_output.size(), final_output.data()), throughput, memory_needed_GB);")
        cpp_parts.append("}\n")

        cpp_code = "\n".join(cpp_parts)
        with open(filename, "a") as f:
            f.write(cpp_code)
        if self.logger:
            self.logger.info(f"✅ CUDA bindings C++ code generated at build/generated_fused_kernels.cu")
            
        return host_func_name
