from typing import Any, List, Dict, Set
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
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

BASIS_RE = re.compile(r'\bbasis([0-7])\b')
IDENT_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\b')
ADVANCE_RE = re.compile(r'\bpablo\.Advance\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([0-9]+)\s*\)')
MATCHSTAR_RE = re.compile(r'\bpablo\.MatchStar\s*\(')  # detect presence


def rebuild_kernel_io_old_style(instrs: List[object], overwrite_inputs: bool = False) -> None:
    """Rebuild kernel_io using RHS/LHS like the legacy path; optionally overwrite existing inputs."""
    lhs_set = {getattr(inst, "lhs", "") for inst in instrs if getattr(inst, "lhs", "")}
    for inst in instrs:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        rhs_inputs: Dict[str, str] = {}
        for name in _collect_idents(rhs):
            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                continue
            if name in lhs_set:
                continue
            rhs_inputs[name] = "global"
        io = getattr(inst, "kernel_io", None) or {}
        io = dict(io)
        # Disabled advance958_debug.log logging.
        # try:
        #     lhs = getattr(inst, "lhs", "") or ""
        #     rhs_raw = getattr(inst, "rhs", "") or ""
        #     is_target = (
        #         lhs == "advance958"
        #         or "pablo.Advance(1, 1)" in rhs_raw
        #         or "pablo.Advance(1,1)" in rhs_raw
        #     )
        #     if is_target:
        #         log_path = Path("logs/advance958_debug.log")
        #         log_path.parent.mkdir(parents=True, exist_ok=True)
        #         lines = [
        #             "[rebuild_kernel_io_old_style]",
        #             f"lhs={lhs}",
        #             f"rhs={rhs_raw}",
        #             f"rhs_inputs={sorted(rhs_inputs.keys())}",
        #             f"overwrite_inputs={overwrite_inputs}",
        #             f"prev_inputs={sorted((io.get('inputs') or {}).keys())}",
        #             "",
        #         ]
        #         with log_path.open("a", encoding="utf-8") as handle:
        #             handle.write("\n".join(lines) + "\n")
        # except Exception:
        #     pass
        if overwrite_inputs:
            io["inputs"] = rhs_inputs
        else:
            existing_inputs = io.get("inputs", {}) or {}
            merged_inputs = dict(existing_inputs)
            merged_inputs.update(rhs_inputs)
            io["inputs"] = merged_inputs
        io["output"] = io.get("output", "global")
        setattr(inst, "kernel_io", io)

class CodeGenHelper:
    def generate_pybind_fused_cpu(
        self, kernels_meta: List[Dict], kernels_meta_fused: List[Dict], kernel_groups: List[List[object]], file_name: str
    ) -> str:
        cpp_parts = []
        cpp_parts.append("\n")
        cpp_parts.append('#include <pybind11/pybind11.h>')
        cpp_parts.append('#include <pybind11/numpy.h>')
        cpp_parts.append('#include <stdint.h>')
        cpp_parts.append('#include <iostream>')
        cpp_parts.append('namespace py = pybind11;\n\n')
        
        cpp_parts.append(
            "py::array_t<uint32_t> run_fused_cpu_bitstreams("
            "py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, int n) {"
        )
        cpp_parts.append("    py::buffer_info buf_info = basis_host.request();")
        cpp_parts.append("    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);")
        cpp_parts.append(
            """
    uint32_t* basis0 = basis_host_ptr;
    uint32_t* basis1 = basis_host_ptr + n;
    uint32_t* basis2 = basis_host_ptr + 2 * n;
    uint32_t* basis3 = basis_host_ptr + 3 * n;
    uint32_t* basis4 = basis_host_ptr + 4 * n;
    uint32_t* basis5 = basis_host_ptr + 5 * n;
    uint32_t* basis6 = basis_host_ptr + 6 * n;
    uint32_t* basis7 = basis_host_ptr + 7 * n;
    """
        )

        intermediate_var = set()
        for meta in kernels_meta:
            name = meta["name"]
            if "global_MatchStar" in name:
                continue
            inputs = meta.get("inputs", [])
            for inp in inputs:
                if inp in intermediate_var:
                    continue
                cpp_parts.append(f"    uint32_t* {inp} = new uint32_t[n];")
                cpp_parts.append(f"    memset({inp}, 0x0, n * sizeof(uint32_t));")
                intermediate_var.add(inp)

            output = meta["output"]
            if output in intermediate_var:
                continue
            cpp_parts.append(f"    uint32_t* {output} = new uint32_t[n];")
            cpp_parts.append(f"    memset({output}, 0x0, n * sizeof(uint32_t));")
            intermediate_var.add(output)

        # cpp_parts.append("    n = 91 * 128 * 272;")  # for testing

        cpp_parts.append("    uint32_t M_word;")
        cpp_parts.append("    uint32_t C_word;")
        cpp_parts.append("    uint32_t T0;")
        cpp_parts.append("    uint32_t T0_plus_C;")
        cpp_parts.append("    uint32_t carry_mid;")
        cpp_parts.append("    uint32_t T1;")
        cpp_parts.append("    uint32_t T2;")
        cpp_parts.append("    uint32_t M2;\n")

        for group_idx, instrs in enumerate(kernel_groups):
            cpp_parts.append(f"    // Kernel Group {group_idx}")
            for instr in instrs:
                if 'Advance' in getattr(instr, "rhs", ""):
                    lhs = getattr(instr, "lhs", None)
                    cpp_parts.append(f"    uint32_t advance_carry_{lhs} = 0;")
                if 'MatchStar' in getattr(instr, "rhs", ""):
                    lhs = getattr(instr, "lhs", None)
                    cpp_parts.append(f"    uint32_t matchstar_carry_{lhs} = 0;")
            curr_output = None
            cpp_parts.append("    for (int i = 0; i < n; i++) {")
            for instr in instrs:
                # print(f"{instr}")
                rhs = getattr(instr, "rhs", "")
                lhs = getattr(instr, "lhs", None)
                op = getattr(instr, "op_type", "")
                curr_output = lhs
                inputs = getattr(instr, "inputs", [])
                if op == OpType.UNARY:
                    cpp_parts.append(f"        {lhs}[i] = ~{inputs[0]}[i];")
                elif '|' in rhs:
                    cpp_parts.append(f"        {lhs}[i] = {inputs[0]}[i] | {inputs[1]}[i];")
                elif '&' in rhs:
                    cpp_parts.append(f"        {lhs}[i] = {inputs[0]}[i] & {inputs[1]}[i];")
                elif op == OpType.TERNARY_SEL:
                    cpp_parts.append(f"        {lhs}[i] = ({inputs[0]}[i] ? {inputs[1]}[i] : {inputs[2]}[i]);")
                elif op == OpType.ADVANCE:
                    # cpp_parts.append(f"        uint32_t temp_advance = {inputs[0]}[i];")
                    cpp_parts.append(f"        {lhs}[i] = ({inputs[0]}[i] << 1) | advance_carry_{lhs};")
                    cpp_parts.append(f"        advance_carry_{lhs} = ({inputs[0]}[i] >> 31) & 0x1;")
                    cpp_parts.append("")
                elif op == OpType.MATCH_STAR:
                    cpp_parts.append(f'        M_word = {inputs[0]}[i];')
                    cpp_parts.append(f'        C_word = {inputs[1]}[i];')
                    cpp_parts.append(f'        T0 = M_word & C_word;')
                    cpp_parts.append(f'        T0_plus_C = T0 + C_word;')
                    cpp_parts.append(f'        carry_mid = (T0_plus_C < T0) ? 1 : 0;')
                    cpp_parts.append(f'        T1 = T0_plus_C + matchstar_carry_{lhs};')
                    cpp_parts.append(f'        matchstar_carry_{lhs} = carry_mid | (T1 < T0_plus_C);')
                    cpp_parts.append(f'        T2 = T1 ^ C_word;')
                    cpp_parts.append(f'        M2 = T2 | M_word;')
                    cpp_parts.append(f'        {lhs}[i] = M2;')
                    cpp_parts.append("")

            cpp_parts.append("    }")
            cpp_parts.append("")
            curr_output = "unbounded2" # For debugging, set to a known output 
            # if group_idx == 33:
            #     cpp_parts.append("    {")
            #     cpp_parts.append(f"        int match_count = 0;")
            #     cpp_parts.append(f"        std::vector<int> nonzero_bit_indices;")
            #     cpp_parts.append(f'        for (int i = 0; i < n; ++i) {{')
            #     cpp_parts.append(f'            if ({curr_output}[i] != 0) {{')
            #     cpp_parts.append(f'                match_count += __builtin_popcount({curr_output}[i]);')
            #     cpp_parts.append('                for (int bit = 0; bit < 32; ++bit) {')
            #     cpp_parts.append(f'                    if (({curr_output}[i] >> (31 - bit)) & 0x1) {{')
            #     cpp_parts.append(f'                        nonzero_bit_indices.push_back(i * 32 + (31 - bit));')
            #     cpp_parts.append('                    }')
            #     cpp_parts.append('                }')
            #     cpp_parts.append('            }')
            #     cpp_parts.append('        }')
            #     cpp_parts.append(f'        std::cout << "Total matches in (group {group_idx}) {curr_output}: " << match_count << std::endl;')
            #     cpp_parts.append('        std::cout << "Indices of non-zero bits in output (fused CPU): ";')
            #     cpp_parts.append('        for (int i = 0; i < nonzero_bit_indices.size(); ++i) {')
            #     cpp_parts.append('            int index = nonzero_bit_indices[i];')
            #     cpp_parts.append('            if (i < 10) std::cout << index << " ";')
            #     cpp_parts.append('        }')
            #     cpp_parts.append('        std::cout << std::endl;')
            #     cpp_parts.append("    }")

        last_output = kernels_meta[-1]['output']
        cpp_parts.append(f"    int match_count = 0;")
        cpp_parts.append(f"    std::vector<int> nonzero_bit_indices;")
        cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
        cpp_parts.append(f'        if ({last_output}[i] != 0) {{')
        cpp_parts.append(f'            match_count += __builtin_popcount({last_output}[i]);')
        cpp_parts.append('            for (int bit = 0; bit < 32; ++bit) {')
        cpp_parts.append(f'                if (({last_output}[i] >> (31 - bit)) & 0x1) {{')
        cpp_parts.append(f'                    nonzero_bit_indices.push_back(i * 32 + (31 - bit));')
        cpp_parts.append('                }')
        cpp_parts.append('            }')
        cpp_parts.append('        }')
        cpp_parts.append('    }')
        cpp_parts.append('    std::cout << "Total matches in final output (CPU): " << match_count << std::endl;')
        cpp_parts.append('    std::cout << "Indices of non-zero bits in final output (fused CPU): ";')
        cpp_parts.append('    for (int i = 0; i < nonzero_bit_indices.size(); ++i) {')
        cpp_parts.append('        int index = nonzero_bit_indices[i];')
        cpp_parts.append('        if (i < 10) std::cout << index << " ";')
        cpp_parts.append('    }')
        cpp_parts.append('    std::cout << std::endl;')
        cpp_parts.append(f'    return py::array_t<uint32_t>(n, {last_output});')
        cpp_parts.append('}\n')
        
        cpp_code = "\n".join(cpp_parts)
        # with open(f"{Path('build') / 'generated_kernels.cu'}", "a") as f:
        with open(file_name, "a") as f:
            f.write(cpp_code)


    def generate_cg_fused_all_kernels(self, kernel_groups: List[List[object]], blocksize: int = 128,
                                        file_name: str = "build/generated_fused_kernels.cu") -> Dict:

        parts = []
        # parts.append('#if 1')
        # # Header
        # parts.extend(pybind_includes_block())
        # parts.append(header_includes_block(blocksize))
        # parts.append(cuda_macro_block())
        # parts.append(gpu_timer_struct())

        # parts.append('#endif\n')
        parts.append("#include <cooperative_groups.h>")
        parts.append("using namespace cooperative_groups;")
        parts.append("namespace cg = cooperative_groups;\n")
        
        parts.append('extern "C" {\n')
        kernels_meta = []
        
        fused_kname = f'cg_fused_all_kernels'
        def _emit_fused_cg_kernel_prologue(name: str, params: List[tuple[str, int]]) -> List[str]:
            grouped_params: List[List[str]] = [[] for _ in range(6)]
            for p, category in params:
                grouped_params[category].append(p)
            grouped_params = [grp for grp in grouped_params if grp]
            sig = '__global__ void ' + name + '(\n'
            for g_idx, group in enumerate(grouped_params):
                for i in range(0, len(group), 5):
                    chunk = group[i:i+5]
                    sig += '        ' + ', '.join(chunk)
                    if not (g_idx == len(grouped_params) - 1 and i + 5 >= len(group)):
                        sig += ','
                    sig += '\n'
                if g_idx != len(grouped_params) - 1:
                    sig += '\n'
            sig += '    ) '
            prologue = [
                sig,
                '{',
                '    int blk_beg = W * blockIdx.x;',
                '    int blk_end = W * (blockIdx.x + 1);',
                '    using BlockScan = cub::BlockScan<GPState, BLOCK_THREADS>;',
                '    __shared__ typename BlockScan::TempStorage temp_storage;',
                # '    grid_group g = this_grid();'
                '',
                # '    for (int tid = blk_beg + threadIdx.x; tid < blk_end; tid += blockDim.x) ',
                # '    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < n; tid += blockDim.x * gridDim.x) ',
                '    for (uint32_t offset = 0; offset < n; offset += blockDim.x * gridDim.x) ',
                '    {',
            ]
            return prologue
        
        PARAM_BASIS = 0
        PARAM_CC = 1
        PARAM_ADVANCE = 2
        PARAM_CARRY = 3
        PARAM_MATCHSTAR = 4
        PARAM_TAIL = 5
        param_list: List[tuple[str, int]] = []
        seen = set()

        def add_param(p: str, category: int):
            if p not in seen:
                seen.add(p)
                param_list.append((p, category))
        final_output = None
        ms_inputs_all: List[str] = []
        advance_inputs: Set[str] = set()
        for group_idx, instrs in enumerate(kernel_groups):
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

                if self._is_advance(rhs):
                    lhs = getattr(inst, "lhs", None)
                    global_outputs.add(lhs) # Advance outputs needs to be global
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
                    if self._is_advance(rhs):
                        advance_inputs.add(name)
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
                final_output = lhs
            for b in sorted(used_basis_set):
                add_param(f'uint32_t* basis{b}', PARAM_BASIS)
            for name in sorted(other_inputs):
                if "CC__" in name:
                    add_param(f'uint32_t* {name}_buf', PARAM_CC)
            for name in sorted(global_outputs):
                # print(f"[CodeGenHelper] Fused kernel {fused_kname} adding global output param: {name}")
                if name in other_inputs:
                    continue
                if "CC__" in name:
                    add_param(f'uint32_t* {name}_buf', PARAM_CC)
            # for name in advance_inputs:
            #     add_param(f'uint32_t* {name}_buf')
            for dep_name in dependent_matchstar_deps.keys():
                # param_list.append(f'GPState* d_blk_carrys_{dep_name}')
                # add_param(f'GPState* d_blk_carrys_{dep_name}')
                ms_inputs_all.append(dep_name)
            for ms in matchstar_outputs:
                # param_list.append(f'GPState* d_blk_carrys_{ms}')
                # add_param(f'GPState* d_blk_carrys_{ms}')
                ms_inputs_all.append(ms)
                add_param(f"uint32_t* {ms}_buf", PARAM_MATCHSTAR)
                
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
                'op': 'fused',
                # 'output_instr_map' : output_instr_map,
                'ordered_outputs' : ordered_outputs,
                # 'warm_up': warm_up,
                'kernel_groups' : len(kernel_groups),
                'advance_inputs': advance_inputs,
            })
        
        for name in advance_inputs:
            add_param(f'uint32_t* {name}_buf', PARAM_ADVANCE)
        for ms_input in ms_inputs_all:
            add_param(f'GPState* d_blk_carrys_{ms_input}', PARAM_CARRY)
        add_param(f"uint32_t* {final_output}_buf", PARAM_TAIL)
        add_param('uint32_t n', PARAM_TAIL)
        add_param('uint32_t kernel_idx', PARAM_TAIL)
        add_param('uint32_t W', PARAM_TAIL)
        add_param('uint32_t offset', PARAM_TAIL)
            
        fused_body = _emit_fused_cg_kernel_prologue(fused_kname, param_list)
        fused_body.append('        uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x + offset;')
        # fused_body.append('    if (tid >= n)    return;')
        for group_idx, instrs in enumerate(kernel_groups):
            used_basis_set: Set[int] = set()
            other_inputs: Set[str] = set()
            global_outputs: Set[str] = set()
            ordered_outputs = {}
            # ordered_outputs.setdefault
            matchstar_outputs: List[str] = []
            matchstar_inputs: List[str] = []
            dependent_matchstar_deps: Dict[str, Dict] = {}
            dependent_matchstar_inputs: Set[str] = set()
            if group_idx < len(kernel_groups):
            # if group_idx < 15:
                declared_vars: Set[str] = set()
                fused_body.append(f'    // Kernel Group {group_idx}')
                if group_idx == 0:
                    for b in range(8):
                        fused_body.append(f'        uint32_t basis{b}_val = tid < n ? basis{b}[tid] : 0;')
                        declared_vars.add(f'basis{b}_val')
    
                for inst in instrs:
                    lhs = getattr(inst, "lhs", "")
                    rhs = self._strip_semicolon(getattr(inst, "rhs", ""))
                    stripped_rhs = self._strip_semicolon(rhs)
                    io = getattr(inst, "kernel_io", None) or {}
                    output_storage = io.get("output", "global")
                    inputs = io.get("inputs", {})
                    if "CC__" in lhs and output_storage == "global":
                        global_outputs.add(lhs)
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
                        # print(inputs)
                        # if output_storage == "global":
                        # print(f"[CodeGenHelper] Fused kernel {fused_kname} adding global output param for Advance: {params_in_order[0]}")
                        # global_outputs.add(inputs.get(params_in_order[0], ""))
                    advance_consumers = io.get("advance_consumers", [])
                    if advance_consumers:
                        # idx_meta = getattr(inst, "idx", None)
                        # for consumer in advance_consumers:
                        #     cons_idx = consumer.get("consumer_idx")
                        #     cons_var = consumer.get("input_var")
                        #     cons_pos = consumer.get("position")
                        #     print(
                        #         f"[CodeGenHelper] advance consumer: producer idx={idx_meta} lhs={lhs} used by advance idx={cons_idx} "
                        #         f"input={cons_var} position={cons_pos}"
                        #     )
                        global_outputs.add(lhs)
                    if final_output == lhs and output_storage == "global":
                        global_outputs.add(lhs)
                
                store_code_lines = []
                for inst in instrs:
                    lhs = getattr(inst, "lhs", "")
                    rhs = self._strip_semicolon(getattr(inst, "rhs", ""))
                    stripped_rhs = self._strip_semicolon(rhs)
                    expr = self._translate_advance_in_expr(stripped_rhs)
                    needs_global_write = bool(lhs) and lhs in global_outputs
                    # print(f"kernel group {group_idx} processing instruction: {lhs} = {rhs}; global write: {needs_global_write}")
                    io = getattr(inst, "kernel_io", None) or {}
                    matchstar_deps = io.get("matchstar_deps", []) or []
                    matchstar_dep_outputs = [dep.get("output") or dep.get("var") for dep in matchstar_deps if dep.get("output") or dep.get("var")]
                    matchstar_dep_inputs = [list(dep.get("args", [])) for dep in matchstar_deps]

                    matchstar_consumers = io.get("matchstar_consumers", [])
                    # needs_global_write |= bool(matchstar_consumers)
                    if not self._is_matchstar(rhs):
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
                            store_code_lines.append(f'        if (tid < n)  warp_guarded_store({lhs}, {lhs}_buf, tid);')
                    else:
                        inputs = self._collect_idents(rhs)
                        inputs = [name for name in inputs if name not in ('pablo', 'MatchStar', 'Match', 'Advance')]
                        fused_body.append(f'        // MatchStar operation for {lhs}')
                        fused_body.append(f'        M_word = {inputs[0]};')
                        fused_body.append(f'        C_word = {inputs[1]};')
                        fused_body.append(f'        T0 = M_word & C_word;')
                        fused_body.append(f'        T0_plus_C = T0 + C_word;')
                        fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                        fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                        fused_body.append(f'        thread_input = {{G_val, P_val}};')
                        fused_body.append(f'        prefix_gp = GPState();')
                        fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{lhs}[offset / blockDim.x + blockIdx.x].G, 0}};')
                        
                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                        fused_body.append(f'        {{')
                        fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                        fused_body.append(f'            d_blk_carrys_{lhs}[offset / blockDim.x + blockIdx.x] = block_carry_out;')
                        fused_body.append(f'        }}')
                        # fused_body.append(f'        __syncthreads();')
                        fused_body.append(f'        cg::sync(grid_group(this_grid()));')
                        # '''
                        fused_body.append(f'        // perform global scan')
                        fused_body.append(f'        if (blockIdx.x == 0) {{')
                        fused_body.append(f'            __shared__ GPState tile_base;')
                        # fused_body.append(f'            if (threadIdx.x == 0)  tile_base = GPState::Identity();')
                        # fused_body.append(f'            if (threadIdx.x == 0)  tile_base = {{0, 0}};')
                        fused_body.append(f'            if (threadIdx.x == 0)  tile_base = offset == 0 ? GPState{{0, 0}} : d_blk_carrys_{lhs}[offset / blockDim.x - 1];')
                        fused_body.append(f'            __syncthreads();')
                        fused_body.append(f'            for (int b = 0; b < gridDim.x; b += blockDim.x) {{')
                        fused_body.append(f'                prefix_gp = GPState();')
                        # fused_body.append(f'                initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                        fused_body.append(f'                initial_carry_state = tile_base;')
                        # fused_body.append(f'                thread_input = (b + threadIdx.x < gridDim.x) ? d_blk_carrys_{lhs}[offset / blockDim.x + b + threadIdx.x] : GPState::Identity();')
                        fused_body.append(f'                thread_input = (b + threadIdx.x < gridDim.x) ? d_blk_carrys_{lhs}[offset / blockDim.x + b + threadIdx.x] : GPState{{0, 0}};')
                        fused_body.append(f'                BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append(f'                if (b + threadIdx.x < gridDim.x) {{')
                        # fused_body.append(f'                    d_blk_carrys_{lhs}[b + threadIdx.x] = CarryCombineOp()(prefix_gp, thread_input);')
                        fused_body.append(f'                    d_blk_carrys_{lhs}[offset / blockDim.x + b + threadIdx.x] = prefix_gp;')
                        fused_body.append(f'                }}')
                        fused_body.append(f'                // 更新 tile_base = 本 tile 结束后的 acc')
                        fused_body.append(f'                if (threadIdx.x == blockDim.x - 1) {{')
                        fused_body.append(f'                    tile_base = CarryCombineOp()(prefix_gp, thread_input);')
                        fused_body.append(f'                }}')
                        fused_body.append(f'                __syncthreads();')
                        fused_body.append(f'            }}')
                        fused_body.append(f'        }}')
                    
                        fused_body.append(f'        cg::sync(grid_group(this_grid()));')
                        fused_body.append(f'        // recompute with global carry-in')
                        fused_body.append(f'        thread_input = {{G_val, P_val}};')
                        fused_body.append(f'        prefix_gp = GPState();')
                        fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{lhs}[offset / blockDim.x + blockIdx.x].G, 0}};')
                        
                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append(f'        T1 = T0_plus_C + prefix_gp.G;')
                        fused_body.append(f'        T2 = T1 ^ C_word;')
                        fused_body.append(f'        M2 = T2 | M_word;')
                        fused_body.append(f'        uint32_t {lhs} = M2;')
                        fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                        fused_body.append(f'        {{')
                        fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                        fused_body.append(f'            d_blk_carrys_{lhs}[offset / blockDim.x + blockIdx.x] = block_carry_out;')
                        fused_body.append(f'        }}')
                        # fused_body.append(f'        __syncthreads();')
                        # fused_body.append(f'        cg::sync(grid_group(this_grid()));')
                        store_code_lines.append(f'        if (tid < n)  warp_guarded_store({lhs}, {lhs}_buf, tid);')
                        # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                        # '''
                   
                for line in store_code_lines:
                    fused_body.append(line)
                
                if group_idx == 0:
                    fused_body.append('        uint32_t T0, T0_plus_C, T1, T2, M_word, C_word, G_val, P_val, M2;')
                    fused_body.append('        GPState thread_input, initial_carry_state, prefix_gp;')
            
            # if group_idx != len(kernel_groups) - 1:
            fused_body.append(f'        cg::sync(grid_group(this_grid()));')
            fused_body.append("")
                     
        fused_body.append('    }')
        fused_body.append('}')
        parts.append('\n'.join(fused_body) + '\n')
        parts.append('} // extern \"C\"\n')
        
        cuda_source = '\n'.join(parts)
        with open(file_name, "a") as f:
            f.write(cuda_source)
        return {'cuda_source': cuda_source, 'kernels': kernels_meta}

        
    def generate_cg_fused_pybind_cpp(
                                    self, kernels_meta: List[Dict], n: int, args, version: str = "Fuse-All-cg", 
                                    filename: str = "build/generated_pybind.cpp", prefix: int = 3200000
                                ) -> str:
        cpp_parts = []
        host_func_name = "launch_fused_cg_kernel"
        cpp_parts.append("\n")
        cpp_parts.append("#include <chrono>")
        cpp_parts.append(f'py::tuple {host_func_name}(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {{')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        # cpp_parts.append(f"    std::cout << \"Launching {version} kernel with n=\" << n << \", block_size=\" << block_size << std::endl;")
        
        cpp_parts.append("""
    uint32_t* basis[8] = {nullptr};
    // Allocate memory for basis0~basis7
    for (int i = 0; i < 8; ++i) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&basis[i], n * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(basis[i], basis_host_ptr + i * n, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
        """)
        
        # Preserve the host-provided n for reusable compiled modules.
        # cpp_parts.append(f'    n = {prefix};  // for testing')
        cpp_parts.append("    N_parts = UP_DIV(n, block_size);")
        cpp_parts.append("    auto now = std::chrono::system_clock::now();")
        cpp_parts.append("    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();")
        cpp_parts.append(f"    std::cout << \"[\" << ms << \"] Launching updated {version} kernels with n=\" << n << \", block_size=\" << block_size << std::endl;")
        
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
        cpp_parts.append("#if 1")
        for meta in kernels_meta:
            for ms in meta.get('matchstar_outputs', []):
                cpp_parts.append(f"    GPState* d_blk_carrys_{ms} = nullptr;")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_blk_carrys_{ms}, N_parts * sizeof(GPState)));")
                cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset(d_blk_carrys_{ms}, 0, N_parts * sizeof(GPState)));")
                
        intermediate_buffers = set()
        matchstar_buffers = set()
        last_output = None
        split_count = 0
        # kernel_params = []
        # '''
        PARAM_BASIS = 0
        PARAM_CC = 1
        PARAM_ADVANCE = 2
        PARAM_CARRY = 3
        PARAM_MATCHSTAR = 4
        PARAM_TAIL = 5
        param_list: List[tuple[str, int]] = []
        seen = set()

        def add_param(p: str, category: int):
            if p not in seen:
                seen.add(p)
                param_list.append((p, category))

        for meta in kernels_meta:
            
            idx = meta['idx']
            op = meta.get('op', '')
            for b in meta.get('used_basis', []):
                add_param(f"basis[{b}]", PARAM_BASIS)
            for inp in meta.get('inputs', []):
                if "CC__" in inp:
                    add_param(f"{inp}_buf", PARAM_CC)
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
                # kernel_params.append(f"{outname}")
                if "CC__" in outp:
                    add_param(f"{outname}", PARAM_CC)
                last_output = outname
                if outp not in intermediate_buffers:
                    cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(outp)
                    cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
            
            # for inputs in meta.get('matchstar_inputs', []):
            #     for inp_name in inputs.keys():
            #         if f"{inp_name}_buf" not in kernel_params:
            #             kernel_params.append(f"{inp_name}_buf")
            #             if inp_name not in intermediate_buffers:
            #                 # Allocate intermediate buffer for this input
            #                 cpp_parts.append(f"    uint32_t* {inp_name}_buf = nullptr;")
            #                 cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp_name}_buf, n * sizeof(uint32_t)));")
            #                 cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp_name}_buf, 0, n * sizeof(uint32_t)));")
            #                 intermediate_buffers.add(inp_name)
            #                 cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
            # for inp in meta.get('matchstar_dep_inputs', []):
            #     if f"{inp}_buf" not in kernel_params:
            #         # kernel_params.append(f"{inp}_buf")
            #         if inp not in intermediate_buffers:
            #             # Allocate intermediate buffer for this input
            #             cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
            #             cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
            #             cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
            #             intermediate_buffers.add(inp)
            #             cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
            if meta.get('matchstar_outputs', []):
                for ms in meta.get('matchstar_outputs', []):
                    # kernel_params.append(f"d_blk_carrys_{ms}")
                    add_param(f"d_blk_carrys_{ms}", PARAM_CARRY)
                    if f"d_blk_carrys_{ms}" not in matchstar_buffers:
                        matchstar_buffers.add(f"d_blk_carrys_{ms}")
                    add_param(f"{ms}_buf", PARAM_MATCHSTAR)
        for outp in kernels_meta[len(kernels_meta)-1].get('advance_inputs', []):
            add_param(f"{outp}_buf", PARAM_ADVANCE)
                
        add_param(f"{last_output}", PARAM_TAIL)
        add_param("n", PARAM_TAIL)
        add_param("kernel_idx", PARAM_TAIL)
        add_param("W", PARAM_TAIL)
        add_param("offset", PARAM_TAIL)
        cpp_parts.append("#endif\n")

        cpp_parts.append("    cudaFuncAttributes funcAttr;")
        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaFuncGetAttributes(&funcAttr, {meta['name']}));")
        cpp_parts.append("    std::cout << \"numRegs: \" << funcAttr.numRegs << std::endl;")
        cpp_parts.append("    cudaDeviceProp coopProp;")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaGetDeviceProperties(&coopProp, 0));")
        cpp_parts.append("    int coopBlocksPerSM = 0;")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(")
        cpp_parts.append(f"        &coopBlocksPerSM, {meta['name']}, block_size, 0));")
        cpp_parts.append("    int maxCoopBlocks = coopBlocksPerSM * coopProp.multiProcessorCount;")
        cpp_parts.append(f"    int launchBlocks = (n + block_size * {args.niters} - 1) / (block_size * {args.niters});")
        cpp_parts.append("    if (launchBlocks > maxCoopBlocks) {")
        cpp_parts.append("        std::cerr << \"Warning: Launching \" << launchBlocks << \" blocks, which exceeds the max cooperative blocks \""
                        " << maxCoopBlocks << \". Performance may be degraded.\" << std::endl;")
        cpp_parts.append("    } else {")
        cpp_parts.append("        // safe to launch cooperatively")
        cpp_parts.append("    }")
        
        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        
        cpp_parts.append(f"    // Launching fused kernel: {meta['name']}")
        cpp_parts.append(f"    uint32_t kernel_idx = 0;")
        cpp_parts.append(f"    int gridBlocks = std::min(launchBlocks, maxCoopBlocks);")
        cpp_parts.append(f"    dim3 grid(gridBlocks);")
        cpp_parts.append(f"    dim3 block(block_size);")
        cpp_parts.append(f"    uint32_t i = 0;")
        cpp_parts.append(f"    uint32_t num_iters = n / (gridBlocks * block_size);")
        cpp_parts.append(f"    std::cout << \"num_iters: \" << num_iters << std::endl;")
        cpp_parts.append(f"    uint32_t offset = 0;")
        # Preserve the runtime input length; do not overwrite n in generated host code.
        # cpp_parts.append(f"    n = gridBlocks * block_size * num_iters;")
        cpp_parts.append(f"    gpuTimer.start_timer();")
        def _call_expr(param: str, category: int) -> str:
            name = param.strip().split()[-1]
            return f"&{name}"
        if args.use_ncu:
            cpp_parts.append(f"    for (offset = 0; offset < 1 * gridBlocks * block_size; offset += gridBlocks * block_size) {{")
        else:
            # cpp_parts.append(f"    for (offset = 0; offset < n; offset += gridBlocks * block_size * {args.niters}) ")
            cpp_parts.append(f"    {{")
        
        call_groups: List[List[str]] = [[] for _ in range(6)]
        for p, category in param_list:
            call_groups[category].append(_call_expr(p, category))
        call_groups = [grp for grp in call_groups if grp]
        cpp_parts.append(f"        void* kernel_params[] = {{")
        
        for g_idx, group in enumerate(call_groups):
            for j in range(0, len(group), 5):
                chunk = group[j:j+5]
                line = "            " + ", ".join(chunk)
                if not (g_idx == len(call_groups) - 1 and j + 5 >= len(group)):
                    line += ","
                cpp_parts.append(line)
            if g_idx != len(call_groups) - 1:
                cpp_parts.append("")
        cpp_parts.append(f"        }};")
        cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaLaunchCooperativeKernel(")
        cpp_parts.append(f"            (void*){meta['name']},")
        cpp_parts.append(f"            grid,")
        cpp_parts.append(f"            block,")
        cpp_parts.append(f"            kernel_params,")
        cpp_parts.append(f"            0,")
        cpp_parts.append(f"            nullptr")
        cpp_parts.append(f"        ));")
        cpp_parts.append(f"    }}")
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
    //std::ofstream carrys_out("fused_gpu_cg_carrys.csv");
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
    //std::ofstream out("fused_gpu_cg_nonzero_indices.csv");
    for (int i = 0; i < nonzero_indices.size(); ++i) {
        uint32_t idx = nonzero_indices[i];
        if (i < 10) std::cout << idx << " ";
    //    out << idx << "\\n";
    }
    std::cout << std::endl;
    """)
        
        cpp_parts.append(f"\n#if 1")
        # cpp_parts.append("    CHECK_CUDA_ERROR(cudaFree(d_temp_storage));")
        for ms in matchstar_buffers:
            cpp_parts.append(f"    if ({ms} != nullptr) {{")
            cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({ms}));")
            cpp_parts.append("    }")
        for buf in intermediate_buffers:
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
        # cpp_parts.append("}\n")
        cpp_code = "\n".join(cpp_parts)
        with open(filename, "a") as f:
            f.write(cpp_code)
            
        return host_func_name


def _emit_kernel_fusion_all_common(
    *,
    group_idx: int,
    instrs_to_emit: List[object],
    kernel_groups_len: int,
    warm_up_idx: int,
    mem_ctx_local: Dict,
    use_mem_reuse: bool,
    use_zero_skip: bool,
) -> tuple[str, Dict[str, Any]]:
    ordered_instrs = instrs_to_emit
    lhs_to_inst: Dict[str, object] = {}
    for inst in ordered_instrs:
        lhs = getattr(inst, "lhs", "") or ""
        if lhs:
            lhs_to_inst[lhs] = inst

    idx_map = {id(inst): i for i, inst in enumerate(ordered_instrs)}
    indeg: Dict[object, int] = {inst: 0 for inst in ordered_instrs}
    succs: Dict[object, Set[object]] = {inst: set() for inst in ordered_instrs}
    for inst in ordered_instrs:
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

    if len(ordered) != len(ordered_instrs):
        ordered = ordered_instrs

    fused_kname = f'memory_reuse_fused_kernel_{group_idx}'
    used_basis_set: Set[int] = set()
    other_inputs: Set[str] = set()
    global_outputs: Set[str] = set()
    ordered_outputs = {}
    matchstar_outputs: List[str] = []
    matchstar_inputs: List[str] = []
    dependent_matchstar_deps: Dict[str, Dict] = {}
    dependent_matchstar_inputs: Set[str] = set()

    for inst in ordered:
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
            if name.startswith("CC__"):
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
            ordered_outputs[lhs] = getattr(inst, "idx", None)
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
    final_output_name = None
    for inst in ordered:
        lhs = getattr(inst, "lhs", None)
        io = getattr(inst, "kernel_io", None) or {}
        if lhs and io.get("output", "global") == "global":
            final_output_name = lhs

    cc_chain_map: Dict[str, List[Dict[str, Any]]] = mem_ctx_local.get("cc_dependency_chains", {}) or {}
    cc_plan_map: Dict[str, Dict[str, Any]] = mem_ctx_local.get("cc_recompute_plan", {}) or {}
    cc_names_used: Set[str] = set()
    for inst in ordered:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        idents = _collect_idents(rhs)
        for name in idents:
            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                continue
            if BASIS_RE.match(name):
                continue
            if name.startswith("CC__"):
                cc_names_used.add(name)
    for entry in matchstar_inputs:
        if isinstance(entry, dict):
            for name in entry.keys():
                if isinstance(name, str) and name.startswith("CC__"):
                    cc_names_used.add(name)
    for name in dependent_matchstar_inputs:
        if isinstance(name, str) and name.startswith("CC__"):
            cc_names_used.add(name)

    cc_basis_inputs: Dict[str, List[int]] = {}
    cc_chain_exprs: Dict[str, str] = {}
    for cc_name in sorted(cc_names_used):
        basis_inputs = cc_plan_map.get(cc_name, {}).get("basis_inputs", []) or []
        chain_exprs = cc_chain_map.get(cc_name, []) or []
        if chain_exprs:
            lhs_map: Dict[str, str] = {}
            for entry in chain_exprs:
                lhs = entry.get("lhs") or ""
                rhs = entry.get("rhs") or ""
                if lhs and rhs:
                    lhs_map[lhs] = rhs
            expr = lhs_map.get(cc_name, cc_name)
            prev = None
            while expr != prev:
                prev = expr
                for name, rhs in lhs_map.items():
                    expr = re.sub(rf"\b{re.escape(name)}\b", f"({rhs})", expr)
            cc_chain_exprs[cc_name] = expr
            if not basis_inputs:
                basis_inputs = sorted(set(_collect_basis_indices(expr)))
        if basis_inputs:
            cc_basis_inputs[cc_name] = sorted(set(basis_inputs))
            used_basis_set.update(cc_basis_inputs[cc_name])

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
            if name.startswith("CC__"):
                continue
            if f"uint32_t* {name}_buf" not in param_list:
                param_list.append(f'uint32_t* {name}_buf')
    for name in sorted(dependent_matchstar_inputs):
        if name.startswith("CC__"):
            continue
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
    for inst in ordered:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        idents = _collect_idents(rhs)
        for name in idents:
            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                continue
            if BASIS_RE.match(name):
                continue
            if _is_advance(rhs):
                advance_inputs.add(name)

    basis_preload_lines: List[str] = []
    cc_preload_lines: List[str] = []
    other_preload_lines: List[str] = []
    advance_init_lines: List[str] = []
    advance_src_exprs: Dict[str, tuple[str, str]] = {}
    all_lhs: Set[str] = {getattr(inst, "lhs", "") for inst in ordered if getattr(inst, "lhs", "")}
    for b in sorted(used_basis_set):
        basis_preload_lines.append(f'        uint32_t basis{b}_tp0 = basis{b}[tid];')
        declared_vars.add(f'basis{b}_tp0')

    matchstar_input_names: Set[str] = set()
    for ms_inputs in matchstar_inputs:
        if isinstance(ms_inputs, dict):
            matchstar_input_names.update(ms_inputs.keys())
    for name in sorted(other_inputs):
        dep_meta = dependent_matchstar_deps.get(name)
        if dep_meta is None:
            if name not in advance_inputs:
                other_preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 1')
                declared_vars.add(name)
            if name in matchstar_input_names and name not in declared_vars:
                other_preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 2')
                declared_vars.add(name)

    extra_preload: Set[str] = set()
    for inst in ordered:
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
        other_preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 3')
        declared_vars.add(name)

    for inst in ordered:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        if _is_advance(rhs) or _is_matchstar(rhs):
            continue
        lhs = getattr(inst, "lhs", "")
        if not lhs or lhs in declared_vars:
            continue
        other_preload_lines.append(f'        uint32_t {lhs} = 0;')
        declared_vars.add(lhs)

    def _cc_preload_var(src: str, offset: int) -> str:
        suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
        return f"{src}_t{suffix}"

    def _cc_idx_expr(offset: int) -> str:
        return f"tid - {offset}" if offset >= 0 else f"tid + {abs(offset)}"

    cc_offsets: Dict[str, Set[int]] = defaultdict(set)
    for inst in ordered:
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
    for inst in ordered:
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
    for entry in matchstar_inputs:
        if isinstance(entry, dict):
            for name in entry.keys():
                if isinstance(name, str) and name.startswith("CC__"):
                    cc_offsets[name].add(0)
    for name in dependent_matchstar_inputs:
        if isinstance(name, str) and name.startswith("CC__"):
            cc_offsets[name].add(0)

    basis_preload_vars: Dict[tuple[int, int], str] = {}
    for src, offsets in sorted(cc_offsets.items()):
        basis_list = cc_basis_inputs.get(src, [])
        if not basis_list:
            continue
            for b in basis_list:
                for offset in offsets:
                    if basis_preload_vars.get((b, offset)):
                        continue
                    suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
                    var = f"basis{b}_t{suffix}"
                    if offset == 0:
                        basis_preload_vars[(b, offset)] = f"basis{b}_tp0"
                        continue
                if var in declared_vars:
                    basis_preload_vars[(b, offset)] = var
                    continue
                idx_expr = _cc_idx_expr(offset)
                basis_preload_lines.append(
                    f'        uint32_t {var} = {idx_expr} >= 0 ? basis{b}[{idx_expr}] : 0;'
                )
                declared_vars.add(var)
                basis_preload_vars[(b, offset)] = var

    cc_preload_zero: Dict[str, str] = {}
    for src, offsets in sorted(cc_offsets.items()):
        chain_expr = cc_chain_exprs.get(src, "")
        if not chain_expr:
            continue
        for offset in sorted(offsets):
            suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
            basis_list = cc_basis_inputs.get(src, [])
            rhs_expr = chain_expr
            for b in basis_list:
                basis_var = basis_preload_vars.get((b, offset), f"basis{b}_tp0")
                rhs_expr = re.sub(rf'\bbasis{b}\b', basis_var, rhs_expr)
            lhs_var = f"{src}_t{suffix}"
            if lhs_var in declared_vars:
                cc_preload_lines.append(f'        {lhs_var} = {rhs_expr};')
            else:
                cc_preload_lines.append(f'        uint32_t {lhs_var} = {rhs_expr};')
                declared_vars.add(lhs_var)
            if offset == 0:
                cc_preload_zero[src] = lhs_var

    matchstar_dep_outputs_all = []
    matchstar_cnt = 0
    matchstar_out_cnt = 0
    output_instr_map = {}
    generated_dependent_matchstar = set()
    store_vars = []
    store_code_lines = []
    final_output = None
    for inst in ordered:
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
        if not params_in_order:
            continue
        src = params_in_order[0]
        base_idx = f"{lhs}_base_idx"
        next_idx = f"{lhs}_next_idx"
        src_low = f"src_low__{lhs}_base_idx"
        src_high = f"src_high__{lhs}_next_idx"
        advance_init_lines.append(f'        uint32_t {lhs} = 0;')
        if src.startswith("CC__"):
            src_low_var = _cc_preload_var(src, word_shift)
            src_high_var = _cc_preload_var(src, word_shift - 1)
            if src_low_var in declared_vars:
                low_expr = src_low_var
            else:
                idx_expr = _cc_idx_expr(word_shift)
                low_expr = f'({idx_expr} >= 0 ? {src} : 0)'
            if src_high_var in declared_vars:
                high_expr = src_high_var
            else:
                idx_expr = _cc_idx_expr(word_shift - 1)
                high_expr = f'({idx_expr} >= 0 ? {src} : 0)'
            advance_src_exprs[lhs] = (low_expr, high_expr)
        else:
            advance_init_lines.append(f'        int {base_idx} = tid - {word_shift};')
            advance_init_lines.append(
                f'        uint32_t {src_low} = {base_idx} >= 0 ? {src} : 0;'
            )
            advance_init_lines.append(f'        int {next_idx} = {base_idx} + 1;')
            advance_init_lines.append(
                f'        uint32_t {src_high} = {next_idx} >= 0 ? {src} : 0;'
            )
            advance_src_exprs[lhs] = (src_low, src_high)
        declared_vars.add(lhs)

    preload_lines: List[str] = []
    if basis_preload_lines:
        preload_lines.extend(basis_preload_lines)
        preload_lines.append("")
    if cc_preload_lines:
        preload_lines.extend(cc_preload_lines)
        preload_lines.append("")
    if other_preload_lines:
        preload_lines.extend(other_preload_lines)
    fused_body.extend(preload_lines)
    if preload_lines:
        fused_body.append("")
    fused_body.extend(advance_init_lines)
    if advance_init_lines:
        fused_body.append("")

    skip_label_set = set()
    for inst in ordered:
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
            fused_body.append(f'        // Advance by {adv_shift} bits for {lhs}')
            if bit_shift == 0:
                fused_body.append(f'        {lhs} = {low_expr};')
            else:
                fused_body.append(f'        {lhs} |= ({low_expr} >> {carry_shift});')
                fused_body.append(f'        {lhs} |= ({high_expr} << {bit_shift});')
                skip_prefix = lhs.split("_", 1)[0] if "_" in lhs else lhs
                if getattr(inst, "is_chain_inst", False) and use_zero_skip:
                    fused_body.append(f'        if (warp_all_zeros({lhs})   ) {{ goto SKIP_{skip_prefix}; }}')
                    skip_label_set.add(f'SKIP_{skip_prefix}')
            if needs_global_write and lhs == final_output_name:
                if use_mem_reuse is False:
                    fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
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
                    fused_body.append(f'        // global MatchStar for {matchstar_dep_outputs[i]}')
                    if matchstar_cnt == 0:
                        if inputs[0].startswith("CC__"):
                            fused_body.append(f'        uint32_t M_word = {inputs[0]}_tp0;')
                        else:
                            fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                        if inputs[1].startswith("CC__"):
                            fused_body.append(f'        uint32_t C_word = {inputs[1]}_tp0;')
                        else:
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
                        if inputs[0].startswith("CC__"):
                            fused_body.append(f'        M_word = {inputs[0]}_tp0;')
                        else:
                            fused_body.append(f'        M_word = {inputs[0]}_buf[tid];')
                        if inputs[1].startswith("CC__"):
                            fused_body.append(f'        C_word = {inputs[1]}_tp0;')
                        else:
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
            m_word_src = f"{inputs[0]}_tp0" if inputs[0] in advance_inputs else inputs[0]
            c_word_src = f"{inputs[1]}_tp0" if inputs[1] in advance_inputs else inputs[1]
            fused_body.append(f'        // MatchStar operation for {lhs}')
            if matchstar_cnt == 0:
                if inputs[0].startswith("CC__"):
                    fused_body.append(f'        uint32_t M_word = {inputs[0]}_tp0;')
                else:
                    fused_body.append(f'        uint32_t M_word = {inputs[0]};')
                if inputs[1].startswith("CC__"):
                    fused_body.append(f'        uint32_t C_word = {inputs[1]}_tp0;')
                else:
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
                if inputs[0].startswith("CC__"):
                    fused_body.append(f'        M_word = {inputs[0]}_tp0;')
                else:
                    fused_body.append(f'        M_word = {inputs[0]};')
                if inputs[1].startswith("CC__"):
                    fused_body.append(f'        C_word = {inputs[1]}_tp0;')
                else:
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
            if lhs and lhs not in declared_vars:
                # fused_body.append(f'        uint32_t {lhs} = {lhs}_buf[tid];')
                declared_vars.add(lhs)
            # elif lhs:
            #     fused_body.append(f'        {lhs} = {lhs}_buf[tid];')
        else:
            expr_for_c = expr
            expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_tp0', expr_for_c)
            for cc_name, cc_var in cc_preload_zero.items():
                expr_for_c = re.sub(rf'\b{re.escape(cc_name)}\b', cc_var, expr_for_c)
            if not _is_advance(rhs):
                fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
            if needs_global_write and lhs == final_output_name:
                if use_mem_reuse is False:
                    fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                    if getattr(inst, "is_chain_inst", False):
                        for label in skip_label_set:
                            if lhs in label:
                                fused_body.append(f'{label}: ')
                else:
                    fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                fused_body.append("")
                store_vars.append(lhs)
                final_output = lhs
            if not _is_advance(rhs) and needs_global_write is False:
                if getattr(inst, "is_chain_inst", False) and use_zero_skip:
                    for label in skip_label_set:
                        if lhs in label:
                            fused_body.append(f'{label}: ')

    fused_body.append("")
    warm_up = True if group_idx == warm_up_idx else False
    fused_body.append('    }')
    fused_body.append('}')
    kernel_code = '\n'.join(fused_body) + '\n'
    meta = {
        'name': fused_kname,
        'inputs': sorted(other_inputs),
        'outputs': sorted(global_outputs),
        'matchstar_inputs': matchstar_inputs,
        'matchstar_outputs': matchstar_outputs,
        'used_basis': sorted(used_basis_set),
        'idx': group_idx,
        'matchstar_dep_inputs': sorted(dependent_matchstar_inputs),
        'matchstar_dep_outputs': matchstar_dep_outputs_list,
        'op': 'fused',
        'output_instr_map': output_instr_map,
        'ordered_outputs': ordered_outputs,
        'warm_up': warm_up,
        'kernel_groups': kernel_groups_len,
    }
    return kernel_code, meta


def generate_fused_rewrite_kernels_fusion_all(
    *,
    codegen_obj: object,
    kernel_groups: List[List[object]],
    blocksize: int,
    use_mem_reuse: bool,
    use_zero_skip: bool,
    memory_ctx: Dict,
) -> Dict:
    parts: List[str] = []
    parts.append('#if 1')
    parts.extend(pybind_includes_block())
    parts.append(header_includes_block(blocksize))
    parts.append(cuda_macro_block())
    parts.append(gpu_timer_struct())
    parts.append('#endif\n')
    parts.append('#if 1\n')
    parts.append('extern "C" {\n')

    default_logger.info(f"[CodeGenHelper] Generating fused rewrite kernels for {len(kernel_groups)} kernel groups.")
    kernels_meta: List[Dict] = []
    mem_ctx_local = memory_ctx or {}
    for group_idx, instrs in enumerate(kernel_groups):
        rebuild_kernel_io_old_style(instrs, overwrite_inputs=True)
        kernel_code, meta = _emit_kernel_fusion_all_common(
            group_idx=group_idx,
            instrs_to_emit=instrs,
            kernel_groups_len=len(kernel_groups),
            warm_up_idx=0,
            mem_ctx_local=mem_ctx_local,
            use_mem_reuse=use_mem_reuse,
            use_zero_skip=use_zero_skip,
        )
        parts.append(kernel_code)
        kernels_meta.append(meta)

    parts.append('} // extern "C"\n')
    parts.append("#endif\n")
    cuda_source = '\n'.join(parts)
    return {
        'cuda_source': cuda_source,
        'kernels': kernels_meta,
    }
