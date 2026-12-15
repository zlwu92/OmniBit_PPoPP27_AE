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
timestamp = datetime.now().strftime("%Y%m%d_")

class CodeGenMemReuse:
    """
    Lightweight mixin that tracks memory-reuse metadata during code generation.

    The CUDA generator can store arbitrary summaries (e.g., slot counts,
    variable groups) via this mixin without polluting the main codegen class.
    """

    def __init__(self, *args, **kwargs) -> None:
        self._mem_reuse_summary: Dict[str, Any] = {}
        super().__init__(*args, **kwargs)

    def _ensure_mem_summary(self) -> None:
        if not hasattr(self, "_mem_reuse_summary"):
            self._mem_reuse_summary = {}

    def _emit_regreuse_kernel_prologue(self, name: str, params: List[str]) -> List[str]:
        basis_params = [p for p in params if p.startswith('uint32_t* basis')]
        other_params: List[str] = []
        for p in params:
            if p.startswith('uint32_t* basis'):
                continue
            other_params.append(p)

        sig = f'__global__ void {name}('
        appended = False
        if basis_params:
            sig += '\n    ' + ', '.join(basis_params)
            appended = True
        for i in range(0, len(other_params), 5):
            chunk = ', '.join(other_params[i:i+5])
            if appended:
                sig += ',\n    ' + chunk
            else:
                sig += '\n    ' + chunk
                appended = True
        sig += '\n) {'

        prologue = [
            sig,
            '    int blk_beg = W * blockIdx.x;',
            '    int blk_end = W * (blockIdx.x + 1);',
            '',
            '    using BlockScan = cub::BlockScan<GPState, BLOCK_THREADS>;',
            '    __shared__ typename BlockScan::TempStorage temp_storage;',
            '    for (int tid = blk_beg + threadIdx.x; tid < min(n, blk_end); tid += blockDim.x) ',
            '    {',
        ]
        return prologue
 

    def generate_fused_regreuse_kernels(self, 
                            kernel_groups: List[List[object]], 
                            blocksize: int = 128,
                        ) -> Dict:
        """
        Generate CUDA code for fused kernels (list of instruction groups). 
        """
        self.blocksize = blocksize
        parts = []
        parts.extend(pybind_includes_block())
        parts.append(header_includes_block(blocksize))
        parts.append(cuda_macro_block())
        parts.append(gpu_timer_struct())
        
        kernel_args_defs: List[str] = []
        all_globals: Set[str] = set()
        for instrs in kernel_groups:
            all_globals.update(getattr(instrs, "global_vars", None) or [])
 
        parts.append('#if 1\n')
        parts.append('extern "C" {\n')
        kernels_meta = []
        
        for group_idx, instrs in enumerate(kernel_groups):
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
            # if matchstar_outputs:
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

            fused_body = self._emit_fused_kernel_prologue(fused_kname, param_list)
            
            # load all inputs
            declared_vars: Set[str] = set()
            for b in sorted(used_basis_set):
                fused_body.append(f'        uint32_t basis{b}_val = basis{b}[tid];')
                declared_vars.add(f'basis{b}_val')
            for name in sorted(other_inputs):
                dep_meta = dependent_matchstar_deps.get(name)
                if dep_meta is None:
                    fused_body.append(f'        uint32_t {name} = {name}_buf[tid];')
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
                    fused_body.append(f'        uint32_t {lhs}_t = tid ? {params_in_order[0]}_buf[tid - 1] : 0;')
                    # fused_body.append(f'        if ({lhs}_t > 0)  {lhs}_t = ({lhs}_t >> 31);')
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
            
                if self._is_matchstar(rhs):
                    # MatchStar handling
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
                        # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                        # fused_body.append(f'        if ({lhs} > 0)  {lhs}_buf[tid] = {lhs};')
                        # fused_body.append(f'        if ({lhs} > 0 && kernel_idx == 23) {{')
                        # fused_body.append(f'            printf("Debug: fused_kernel_{group_idx} tid=%u, {lhs}=%08X\\n", tid, {lhs});')
                        # fused_body.append(f'        }}')
                        # if self._is_advance(rhs) is False:
                        '''
                        store_code_lines.append(f'        if ({lhs} > 0) {{')
                        if group_idx >= 0:
                            store_code_lines.append(f'            {lhs}_buf[tid] = {lhs};')
                        # else:
                        #     store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid] = {lhs};')
                            # store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid + n * {len(store_vars)}] = {lhs};')
                            # store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid + {len(store_vars)}] = {lhs};')
                            # store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid*35 + {len(store_vars)}] = {lhs};')
                        store_code_lines.append(f'        }}')
                        '''
                        # store_code_lines.append(f'        guarded_scatter_store({lhs}, {lhs}_buf, tid);')
                        # store_code_lines.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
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
            # print(f"[CUDACodeGen] {output_instr_map.keys()=}")
            # print(matchstar_dep_outputs)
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
  

    def generate_kernels_with_regreuse_cc_recomputing(
        self,
        kernel_groups: Optional[List[List[object]]] = None,
        memory_ctx: Optional[Dict[str, Any]] = None,
        blocksize: int = 128,
        filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
    ) -> Dict[str, Any]:
        
        code_parts = []
        # code_parts.extend(pybind_includes_block())
        # code_parts.append(header_includes_block(blocksize))
        # code_parts.append(cuda_macro_block())
        # code_parts.append(gpu_timer_struct())
        code_parts.append("""
template <typename T>
__device__ __forceinline__
void warp_guarded_store1(T v, T* out, int tid, int n, unsigned full_mask = 0xffffffffu) {
    unsigned m = __ballot_sync(full_mask, v != T(0));
    if (m == 0) return;           // 整 warp 全 0 完全跳过 store 发射
    if (tid < n) out[tid] = v;  // lane 级谓词写
}
        """)
        code_parts.append("\n\n// CC recompute functions")
        cc_dependency_chains = memory_ctx.get("cc_dependency_chains", {})
        plan_lookup = memory_ctx.get("cc_recompute_plan", {}) or {}
        if not cc_dependency_chains:
            logger = getattr(self, "logger", default_logger)
            logger.info("[codegen_regreuse] No CC dependency chains available.")
            return {}
        code_parts.append('extern "C" {\n')
        print(f"[codegen_regreuse] Generating CC recompute functions for {len(cc_dependency_chains)} variables.")
        cc_summary: Dict[str, Dict[str, Any]] = {}
        # 遍历 cc_dependency_chains
        for var_name, chain_exprs in cc_dependency_chains.items():
            code_parts.append(f"__device__ __forceinline__ uint32_t recompute_{var_name}(")
            basis_ids: set[int] = set()
            for entry in chain_exprs:
                lhs = entry.get("lhs")
                rhs = entry.get("rhs", "")
                # 在 rhs 里找所有 basisN
                for idx in re.findall(r"basis(\d+)", rhs):
                    basis_ids.add(int(idx))
            for i, b_id in enumerate(sorted(basis_ids)):
                comma = ',' if i < len(basis_ids) - 1 else ''
                code_parts.append(f"    uint32_t basis{b_id}{comma}")
            code_parts.append(") {")
            for entry in chain_exprs:
                lhs = entry.get("lhs")
                rhs = entry.get("rhs")
                idx = entry.get("idx")
                comment = f" // [{idx}]" if idx is not None else ""
                code_parts.append(f"    uint32_t {lhs} = {rhs};{comment}")
            code_parts.append(f"    return {var_name};")
            code_parts.append("}\n")

            meta = plan_lookup.get(var_name, {})
            cc_summary[var_name] = {
                "basis_inputs": meta.get("basis_inputs", []),
                "chain_exprs": chain_exprs,
            }
        code_parts.append('}\n')  # end extern "C"
        self._mem_reuse_summary["cc_recompute"] = cc_summary

        kernels_meta = []
        main_kernels = []
        main_kernels.append(f"#if 1\n")
        for group_idx, instrs in enumerate(kernel_groups):
            if group_idx == 0:
                continue  # skip
            fused_kname = f'memory_reuse_fused_kernel_{group_idx}'
            # print(f"[CUDACodeGen] Generating fused kernel {fused_kname} with {len(instrs)} instructions.")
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

            param_entries: List[str] = []
            cc_basis_needed: Set[int] = set()

            def add_param(name: str) -> None:
                if name.startswith("CC__"):
                    info = cc_summary.get(name) or {}
                    cc_basis_needed.update(info.get("basis_inputs", []))
                    return
                entry = f'uint32_t* {name}_buf'
                if entry not in param_entries:
                    param_entries.append(entry)

            for name in sorted(other_inputs):
                add_param(name)
            for name in sorted(global_outputs):
                if name in other_inputs:
                    continue
                add_param(name)
            for inputs in matchstar_inputs:
                for name in inputs.keys():
                    add_param(name)
            for name in dependent_matchstar_inputs:
                add_param(name)

            basis_args = sorted(set(used_basis_set) | cc_basis_needed)
            param_list: List[str] = [f'uint32_t* basis{b}' for b in basis_args]
            param_list.extend(param_entries)

            param_list.append('uint32_t n')
            param_list.append('uint32_t kernel_idx')
            param_list.append('uint32_t W')
            for dep_name in dependent_matchstar_deps.keys():
                param_list.append(f'GPState* d_blk_carrys_{dep_name}')
            for ms in matchstar_outputs:
                param_list.append(f'GPState* d_blk_carrys_{ms}')

            fused_body = self._emit_regreuse_kernel_prologue(fused_kname, param_list)
            
            # load all inputs
            declared_vars: Set[str] = set()
            for b in sorted(basis_args):
                fused_body.append(f'        uint32_t basis{b}_val = basis{b}[tid];')
                declared_vars.add(f'basis{b}_val')
            for name in sorted(other_inputs):
                dep_meta = dependent_matchstar_deps.get(name)
                if dep_meta is None:
                    if name.startswith("CC__"):
                        info = cc_summary.get(name) or {}
                        basis_inputs = info.get("basis_inputs", [])
                        basis_args = ", ".join([f"basis{b}_val" for b in basis_inputs])
                        fused_body.append(
                            f'        uint32_t {name} = recompute_{name}({basis_args});'
                        )
                    else:
                        fused_body.append(f'        uint32_t {name} = {name}_buf[tid];')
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
                    source = params_in_order[0]
                    if source.startswith("CC__"):
                        info = cc_summary.get(source) or {}
                        basis_inputs = info.get("basis_inputs", [])
                        args = ", ".join([f"basis{b}[tid-1]" for b in basis_inputs])
                        fused_body.append(
                            f'        uint32_t {lhs}_t = tid ? recompute_{source}({args}) : 0;'
                        )
                    else:
                        fused_body.append(
                            f'        uint32_t {lhs}_t = tid ? {source}_buf[tid - 1] : 0;'
                        )
                    # fused_body.append(f'        if ({lhs}_t > 0)  {lhs}_t = ({lhs}_t >> 31);')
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
                matchstar_dep_outputs = [dep.get("output") or dep.get("var") for dep in matchstar_deps if dep.get("output") or dep.get("var")]
                matchstar_dep_inputs = [list(dep.get("args", [])) for dep in matchstar_deps]
                
                output_instr_map[lhs] = rhs
                matchstar_consumers = io.get("matchstar_consumers", [])
                needs_global_write |= bool(matchstar_consumers)
                def _cc_value_expr(var_name: str) -> str:
                    if var_name.startswith("CC__"):
                        info = cc_summary.get(var_name) or {}
                        basis_inputs = info.get("basis_inputs", [])
                        args = ", ".join([f"basis{b}_val" for b in basis_inputs])
                        return f"recompute_{var_name}({args})"
                    return f"{var_name}_buf[tid]"
                if matchstar_deps:
                    for i in range(len(matchstar_dep_outputs)):
                        if matchstar_dep_outputs[i] not in generated_dependent_matchstar:
                            generated_dependent_matchstar.add(matchstar_dep_outputs[i])
                            inputs = matchstar_dep_inputs[i]
                            # '''
                            fused_body.append(f'        // global MatchStar for {matchstar_dep_outputs[i]}')
                            if matchstar_cnt == 0:
                                fused_body.append(f'        uint32_t M_word = {_cc_value_expr(inputs[0])};')
                                fused_body.append(f'        uint32_t C_word = {_cc_value_expr(inputs[1])};')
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
                                fused_body.append(f'        M_word = {_cc_value_expr(inputs[0])};')
                                fused_body.append(f'        C_word = {_cc_value_expr(inputs[1])};')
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
                                # store_code_lines.append(f'        warp_guarded_store(M2, {matchstar_dep_outputs[i]}_buf, tid);')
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
            
                if self._is_matchstar(rhs):
                    # MatchStar handling
                    inputs = self._collect_idents(rhs)
                    inputs = [name for name in inputs if name not in ('pablo', 'MatchStar', 'Match', 'Advance')]
                    # '''
                    fused_body.append(f'        // MatchStar operation for {lhs}')
                    if matchstar_cnt == 0:
                        # fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                        # fused_body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                        def _cc_match_expr(var_name: str) -> str:
                            if var_name.startswith("CC__"):
                                info = cc_summary.get(var_name) or {}
                                basis_inputs = info.get("basis_inputs", [])
                                args = ", ".join([f"basis{b}[tid]" for b in basis_inputs])
                                return f"recompute_{var_name}({args})"
                            return var_name

                        fused_body.append(f'        uint32_t M_word = {_cc_match_expr(inputs[0])};')
                        fused_body.append(f'        uint32_t C_word = {_cc_match_expr(inputs[1])};')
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
                        # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                        # fused_body.append(f'        if ({lhs} > 0)  {lhs}_buf[tid] = {lhs};')
                        # fused_body.append(f'        if ({lhs} > 0 && kernel_idx == 23) {{')
                        # fused_body.append(f'            printf("Debug: fused_kernel_{group_idx} tid=%u, {lhs}=%08X\\n", tid, {lhs});')
                        # fused_body.append(f'        }}')
                        # if self._is_advance(rhs) is False:
                        '''
                        store_code_lines.append(f'        if ({lhs} > 0) {{')
                        if group_idx >= 0:
                            store_code_lines.append(f'            {lhs}_buf[tid] = {lhs};')
                        # else:
                        #     store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid] = {lhs};')
                            # store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid + n * {len(store_vars)}] = {lhs};')
                            # store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid + {len(store_vars)}] = {lhs};')
                            # store_code_lines.append(f'            CC__1_9_b_1f_21_7f_buf[tid*35 + {len(store_vars)}] = {lhs};')
                        store_code_lines.append(f'        }}')
                        '''
                        # store_code_lines.append(f'        guarded_scatter_store({lhs}, {lhs}_buf, tid);')
                        # store_code_lines.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                        store_code_lines.append(f'        {lhs}_buf[tid] = {lhs};')
                        store_vars.append(lhs)
                        final_output = lhs

            fused_body.append("")
            if group_idx < 0:
                code = "        uint32_t product = "
                for i, var in enumerate(store_vars):
                    if i == 0:
                        code += f"{var}"
                    else:
                        code += f" * {var}"
                code += ";"
                fused_body.append(code)
                fused_body.append(f'        if (product)  {final_output}_buf[tid] = product; // dummy to prevent optimization')
            else:
                count = 0
                for line in store_code_lines:
                    fused_body.append(line)
            
            warm_up = True if group_idx == 0 else False          
            fused_body.append('    }')
            fused_body.append('}')
            main_kernels.append('\n'.join(fused_body) + '\n')
            # print(f"[CUDACodeGen] {output_instr_map.keys()=}")
            # print(matchstar_dep_outputs)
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
                'matchstar_dep_outputs': matchstar_dep_outputs_all,
                'op': 'fused',
                'output_instr_map' : output_instr_map,
                'ordered_outputs' : ordered_outputs,
                'warm_up': warm_up,
                'kernel_groups' : len(kernel_groups),
            })

        cpp_code = "\n".join(code_parts) + "\n" + "\n".join(main_kernels) + "\n" + "#endif\n"
        with open(filename, "a") as f:
            f.write(cpp_code)


        self._mem_reuse_summary["cc_recompute"] = {
            name: {
                "chain": chain,
                "basis_inputs": memory_ctx.get("cc_recompute_plan", {}).get(name, {}).get("basis_inputs", []),
            }
            for name, chain in cc_dependency_chains.items()
        }
        return self._mem_reuse_summary["cc_recompute"]


    def generate_host_code_for_fusion_regreuse(self, 
                    kernels_meta: List[Dict], N_parts: int, args: Dict, version: str,
                    memory_ctx: Optional[Dict[str, Any]],
                    filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
                ) -> str:
        """
        Generate the C++ source code for the pybind11 bindings for fused kernels.
        This function generates:
        - the header and kernel declarations
        - a function to launch all fused kernels sequentially
        - a Pybind11 module definition
        """
        mem_ctx_local = memory_ctx or {}
        cc_summary = self._mem_reuse_summary.get("cc_recompute", {}) or {}
        if not cc_summary:
            if self.logger:
                self.logger.warn(
                    "[RegReuse] CC recompute summary missing; run generate_kernels_with_regreuse_cc_recomputing first."
                )
        kernel_cc_refs = mem_ctx_local.get("kernel_cc_refs") or []
        kernel_groups_ctx = mem_ctx_local.get("kernel_groups") or []
        kernel_slot_usage = mem_ctx_local.get("kernel_slot_usage") or {}
        basis_pattern = re.compile(r"basis(?:\[(\d+)\]|(\d+))")

        cpp_parts = []
        def _direct_basis(idx: int) -> Set[int]:
            basis: Set[int] = set()
            if not (isinstance(idx, int) and 0 <= idx < len(kernel_groups_ctx)):
                return basis
            for ins in kernel_groups_ctx[idx] or []:
                rhs = getattr(ins, "rhs", "") or ""
                for match in basis_pattern.finditer(rhs):
                    val = match.group(1) or match.group(2)
                    if val is not None:
                        basis.add(int(val))
            return basis

        def _augmented_basis(meta_dict: Dict[str, Any]) -> List[int]:
            idx = meta_dict.get("idx", -1)
            base: Set[int] = set()
            if isinstance(idx, int):
                base |= _direct_basis(idx)
                if 0 <= idx < len(kernel_cc_refs):
                    for cc_name in kernel_cc_refs[idx]:
                        info = cc_summary.get(cc_name)
                        if info:
                            base.update(info.get("basis_inputs", []))
            return sorted(base)
        
        # cpp_parts.append(cuda_macro_block())
        # cpp_parts.append(gpu_timer_struct())

        host_func_name = "launch_kernels_regreuse"
        cpp_parts.append("\n")
        cpp_parts.append(f'py::tuple {host_func_name}(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {{')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        
        cpp_parts.append(allocate_basis_block())
        
        # Preserve the host-provided n for reusable compiled modules.
        # cpp_parts.append(f'    n = {args.n};  // for testing')
        cpp_parts.append("    N_parts = UP_DIV(n, block_size);")
        cpp_parts.append(f"    std::cout << \"Launching {timestamp} {version} kernels with n=\" << n << \", block_size=\" << block_size << std::endl;")
        
        cpp_parts.append(scan_setup_block(str(args.niters)))

        matchstar_buffers = set()
        cc_buffers = set()
        cpp_parts.append("    // Allocate GPU memory pool for intermediate buffers")
        max_concurrent = memory_ctx.get("max_concurrent_globals", 0)
        cpp_parts.append(f"    size_t pool_size = {max_concurrent} * n * sizeof(uint32_t);")
        cpp_parts.append("    memory_needed_GB += pool_size;")
        for meta in kernels_meta:
            for ms in meta.get("matchstar_outputs", []) or []:
                if ms and ms not in matchstar_buffers:
                    matchstar_buffers.add(ms)
            for outp in meta.get('outputs', []):
                if "CC__" in outp:
                    cc_buffers.add(outp)
        matchstar_count = len(matchstar_buffers)
        cpp_parts.append(f"""
    size_t estimated_intermediate_bytes = {max_concurrent} * n * sizeof(uint32_t);
    size_t estimated_cc_bytes = {len(cc_buffers)} * n * sizeof(uint32_t);
    size_t matchstar_bytes = {matchstar_count} * N_parts * sizeof(GPState);
    std::cout << "Estimated intermediate buffer memory: "
              << (estimated_intermediate_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB" << std::endl;
    std::cout << "Estimated intermediate buffer count: " << {max_concurrent} << std::endl;
    std::cout << "Estimated CC buffer memory: " 
              << (estimated_cc_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB" << std::endl;
    std::cout << "Estimated CC count: " <<  {len(cc_buffers)} << std::endl;
    std::cout << "Estimated MatchStar carry memory: "
              << (matchstar_bytes / (1024.0 * 1024.0 * 1024.0)) << " GB" << std::endl;
    std::cout << "Estimated MatchStar carry count: " << {matchstar_count} << std::endl;
        """)

        cpp_parts.append("#if 1")
        for meta in kernels_meta:
            for ms in meta.get('matchstar_outputs', []):
                cpp_parts.append(f"    GPState* d_blk_carrys_{ms} = nullptr;")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys_{ms}, N_parts * sizeof(GPState)));")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys_{ms}, 0, N_parts * sizeof(GPState)));")
        cpp_parts.append("#endif\n")
        
        cpp_parts.append("#if 1")
        intermediate_buffers = set()
        matchstar_buffers = set()
        last_output = None
        '''
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            if idx == 0:
                continue
            for b in _augmented_basis(meta):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                if "CC__" not in inp:
                    kernel_params.append(f"{inp}_buf")
                    if inp not in intermediate_buffers:
                        # Allocate intermediate buffer for this input
                        cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                        intermediate_buffers.add(inp)
                        cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
    
            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                if "CC__" not in outp:
                    kernel_params.append(f"{outname}")
                    last_output = outname
                    if outp not in intermediate_buffers:
                        cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                        intermediate_buffers.add(outp)
                        cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")

            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    if f"{inp_name}_buf" not in kernel_params and "CC__" not in inp_name:
                        kernel_params.append(f"{inp_name}_buf")
                        if inp_name not in intermediate_buffers:
                            # Allocate intermediate buffer for this input
                            cpp_parts.append(f"    uint32_t* {inp_name}_buf = nullptr;")
                            cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp_name}_buf, n * sizeof(uint32_t)));")
                            cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp_name}_buf, 0, n * sizeof(uint32_t)));")
                            intermediate_buffers.add(inp_name)
                            cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
            
            for inp in meta.get('matchstar_dep_inputs', []):
                if f"{inp}_buf" not in kernel_params and "CC__" not in inp:
                    kernel_params.append(f"{inp}_buf")
                    if inp not in intermediate_buffers:
                        # Allocate intermediate buffer for this input
                        cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                        intermediate_buffers.add(inp)
        '''
        intermediate_buffers = set()
        matchstar_buffers = set()
        cc_buffers = set()
        for meta in kernels_meta:
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                if "CC__" in outp:
                    cc_buffers.add(outp)
                    cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                    cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
        cpp_parts.append("#endif\n")
        
        cpp_parts.append("    std::cout << \"Total memory needed: \" << (memory_needed_GB / (1024.0 * 1024.0 * 1024.0)) << \" GB\" << std::endl;")
        cpp_parts.append("    // Pointer to track current offset in the memory pool\n")
        cpp_parts.append("    uint32_t* d_memory_pool = nullptr;")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_memory_pool, pool_size));")
        cpp_parts.append("#if 1")
        last_output = None
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            if idx == 0:
                continue
            for b in _augmented_basis(meta):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                if "CC__" not in inp:
                    kernel_params.append(f"{inp}_buf")
                    if inp not in intermediate_buffers:
                        intermediate_buffers.add(inp)
                        if inp in memory_ctx.get('global_var_slots', {}):
                            slot_id = memory_ctx['global_var_slots'][inp]
                            cpp_parts.append(f"    uint32_t* {inp}_buf = d_memory_pool + {slot_id} * n;  // Reused global buffer slot {slot_id}")
            
            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                if "CC__" not in outp:
                    kernel_params.append(f"{outname}")
                    last_output = outname
                    if outp not in intermediate_buffers:
                        intermediate_buffers.add(outp)
                        if outp in memory_ctx.get('global_var_slots', {}):
                            slot_id = memory_ctx['global_var_slots'][outp]
                            cpp_parts.append(f"    uint32_t* {outname} = d_memory_pool + {slot_id} * n;  // Reused global buffer slot {slot_id}")
            
            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    if f"{inp_name}_buf" not in kernel_params and "CC__" not in inp_name:
                        kernel_params.append(f"{inp_name}_buf")
                        if inp_name not in intermediate_buffers:
                            intermediate_buffers.add(inp_name)
                            if inp_name in memory_ctx.get('global_var_slots', {}):
                                slot_id = memory_ctx['global_var_slots'][inp_name]
                                cpp_parts.append(f"    uint32_t* {inp_name}_buf = d_memory_pool + {slot_id} * n;  // Reused global buffer slot {slot_id}")
            
            for inp in meta.get('matchstar_dep_inputs', []):
                if f"{inp}_buf" not in kernel_params and "CC__" not in inp:
                    kernel_params.append(f"{inp}_buf")
                    if inp not in intermediate_buffers:
                        intermediate_buffers.add(inp)
                        if inp in memory_ctx.get('global_var_slots', {}):
                            slot_id = memory_ctx['global_var_slots'][inp]
                            cpp_parts.append(f"    uint32_t* {inp}_buf = d_memory_pool + {slot_id} * n;  // Reused global buffer slot {slot_id}")
        # '''
        cpp_parts.append("#endif\n")

        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        matchstar_buffers = set()
        cpp_parts.append("#if 1")
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            # if idx == 0:
            #     continue
            op = meta.get('op', '')
            cc_basis_needed: Set[int] = set()
            param_entries: List[str] = []

            def add_kernel_param(name: str) -> None:
                if name.startswith("CC__"):
                    info = cc_summary.get(name) or {}
                    cc_basis_needed.update(info.get("basis_inputs", []))
                    return
                entry = f"{name}_buf"
                if entry not in param_entries:
                    param_entries.append(entry)

            for inp in meta.get('inputs', []):
                add_kernel_param(inp)

            for outp in meta.get('outputs', []):
                if not outp.startswith("CC__"):
                    add_kernel_param(outp)

            for inputs in meta.get('matchstar_inputs', []):
                for inp_name in inputs.keys():
                    add_kernel_param(inp_name)

            for inp in meta.get('matchstar_dep_inputs', []):
                add_kernel_param(inp)

            # basis_args = sorted(set(_augmented_basis(meta)) | cc_basis_needed)
            # kernel_params = [f"basis[{b}]" for b in basis_args]
            # kernel_params.extend(param_entries)

            for b in meta.get('used_basis', []):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                kernel_params.append(f"{inp}_buf")

            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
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
                if dep_name not in kernel_params and "CC__" not in dep_name:
                    kernel_params.append(f"{dep_name}")
            needs_scan_carrys = []
            if meta.get('matchstar_outputs', []):
                for ms in meta.get('matchstar_outputs', []):
                    kernel_params.append(f"d_blk_carrys_{ms}")
                    if f"d_blk_carrys_{ms}" not in matchstar_buffers:
                        matchstar_buffers.add(f"d_blk_carrys_{ms}")
                        needs_scan_carrys.append(f"d_blk_carrys_{ms}")
            
            if idx == 0:
                cpp_parts.append(f"    // warm up")
                cpp_parts.append(f"    for (int iter = 0; iter < 10; ++iter) {{")
                cpp_parts.append(f"        {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
                basis_args = [p for p in kernel_params if p.startswith("basis[")]
                other_args = [p for p in kernel_params if not p.startswith("basis[")]
                # if basis_args:
                #     first_line = "                " + ", ".join(basis_args)
                #     if other_args:
                #         first_line += ","
                #     cpp_parts.append(first_line)
                # for chunk_i in range(0, len(other_args), 5):
                #     chunk = ", ".join(other_args[chunk_i:chunk_i+5])
                #     suffix = "," if chunk_i + 5 < len(other_args) else ""
                #     cpp_parts.append(f"                {chunk}{suffix}")
                
                for i in range(0, len(kernel_params), 5):
                    chunk = kernel_params[i:i+5]
                    line = ", ".join(chunk)
                    suffix = "," if i + 5 < len(kernel_params) else ""
                    cpp_parts.append(f"                {line}{suffix}")
                cpp_parts.append(f"        );")
                cpp_parts.append(f"    }}")
                cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
                cpp_parts.append("    gpuTimer.start_timer();")

            # if meta['idx'] <= 34:
            if idx >= 0:
                reuse_meta = kernel_slot_usage.get(meta['idx'], [])
                if reuse_meta:
                    cpp_parts.append(f"    // Reset reused slots for kernel {meta['idx']}")
                for reuse_entry in reuse_meta:
                    slot_id = reuse_entry.get("slot")
                    reused = reuse_entry.get("reused")
                    prev_var = reuse_entry.get("from")
                    var_name = reuse_entry.get("var")
                    if not reused or slot_id is None:
                        continue
                    buf_ptr = f"{var_name}_buf"
                    comment_prev = prev_var or "previous var"
                    # cpp_parts.append(
                    #     f"    // Slot {slot_id} reused from {comment_prev} -> {var_name}"
                    # )
                    # cpp_parts.append(
                    #     f"    CHECK_CUDA_ERROR(cudaMemset({buf_ptr}, 0, n * sizeof(uint32_t)));"
                    # )

                cpp_parts.append(f"    // Launch kernel {meta['name']}")
                cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
                basis_args = [p for p in kernel_params if p.startswith("basis[")]
                other_args = [p for p in kernel_params if not p.startswith("basis[")]
                # if basis_args:
                #     first_line = "        " + ", ".join(basis_args)
                #     if other_args:
                #         first_line += ","
                #     cpp_parts.append(first_line)
                # for chunk_i in range(0, len(other_args), 5):
                #     chunk = ", ".join(other_args[chunk_i:chunk_i+5])
                #     suffix = "," if chunk_i + 5 < len(other_args) else ""
                #     cpp_parts.append(f"        {chunk}{suffix}")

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
            
        # '''
        cpp_parts.append("#endif\n")
        cpp_parts.append("    gpuTimer.stop_timer();")
        cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
        cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time();")
        cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
        cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
        cpp_parts.append("    std::cout << \"Throughput: \" << throughput << \" GB/s\" << std::endl;")
        
        cpp_parts.append(final_output_debug_block(last_output))
        # cpp_parts.append(final_output_debug_block("unbounded44_buf"))
        
        cpp_parts.append(f"\n#if 1")
        # cpp_parts.append("    CHECK_CUDA_ERROR(cudaFree(d_temp_storage));")
        # for ms in matchstar_buffers:
        #     cpp_parts.append(f"    if ({ms} != nullptr) {{")
        #     cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({ms}));")
        #     cpp_parts.append("    }")
        # for buf in intermediate_buffers:
        #     cpp_parts.append(f"    if ({buf}_buf != nullptr) {{")
        #     cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({buf}_buf));")
        #     cpp_parts.append("    }")
            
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
            
        return host_func_name

