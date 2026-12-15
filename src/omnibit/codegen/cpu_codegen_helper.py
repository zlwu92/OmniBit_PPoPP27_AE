from typing import List, Dict
from utils.ir_types import OpType
from pathlib import Path

class CUDACodeGenCPUHelper:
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
            curr_output = "unbounded2"  # For debugging, set to a known output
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
