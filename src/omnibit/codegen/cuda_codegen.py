# codegen/cuda_codegen.py
# -*- coding: utf-8 -*-
"""
CUDA code generator for gParBit (CUDACodeGen).

Responsibilities:
- Convert Pablo IR instructions into CUDA kernels (one instruction -> one kernel)
- Special-case complex operators (e.g. MatchStar) to produce a separate kernel skeleton (TODO body)
- Translate Advance(v, k) -> ( (v) >> k )
- Only emit kernel parameters that are actually referenced by the instruction
- Do NOT add 'const' to parameters
- Avoid generating unused local loads to reduce warnings
- Return {'cuda_source': <str>, 'kernels': [<kernel_meta>, ...]}
  where kernel_meta = {
      'name': str,
      'inputs': [str],    # input operand names
      'output': str,      # output operand name
      'idx': int,
      'op': str           # operation type, e.g. 'Advance', 'MatchStar', or 'expr'
  }
"""

import re
import csv
import json
import math
import re
from collections import Counter, deque, defaultdict
import os
from typing import List, Dict, Set, Tuple, Optional, Any
from codegen.codegen_helper import CodeGenHelper
from codegen.codegen_regreuse import CodeGenMemReuse
from codegen.codegen_shft_rewrite import CodeGenShiftRewrite
from codegen.codegen_params_packing import CodegenParamsPacking
from utils.logger import default_logger
from pathlib import Path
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
    # BASIS_RE,
    # IDENT_RE,
    # ADVANCE_RE,
    # MATCHSTAR_RE,
)
from datetime import datetime

# Regular expressions to detect operands
BASIS_RE = re.compile(r'\bbasis([0-7])\b')
IDENT_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\b')
ADVANCE_RE = re.compile(
    r'\bpablo\.Advance\s*\(\s*([A-Za-z_][A-Za-z0-9_]*|\d+)\s*,\s*([0-9]+)\s*\)'
)
MATCHSTAR_RE = re.compile(r'\bpablo\.MatchStar\s*\(')  # detect presence

timestamp = datetime.now().strftime("%Y%m%d_")

class CUDACodeGen(CodeGenHelper, CodeGenMemReuse, CodeGenShiftRewrite, CodegenParamsPacking):
    '''
    BASIS_RE = re.compile(r'\bbasis([0-7])\b')
    IDENT_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\b')

    def __init__(self, logger=None):
        self.logger = logger or default_logger

    def _expr_to_cuda(self, expr: str) -> str:
        # pablo.Advance(x,k) -> ((x) >> k)
        expr = re.sub(r'\bpablo\.Advance\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*(\d+)\s*\)',
                      lambda m: f'(({m.group(1)}) >> {m.group(2)})', expr)
        # logical tokens: 'and'/'or'/'not' -> bitwise ops
        expr = expr.replace(' and ', ' & ').replace(' or ', ' | ').replace(' not ', ' ~ ')
        # basisN -> basisN[tid]
        expr = CUDACodeGen.BASIS_RE.sub(r'basis\1[tid]', expr)
        return expr

    def collect_idents(self, expr: str, exclude: str = None):
        toks = CUDACodeGen.IDENT_RE.findall(expr)
        if exclude:
            toks = [t for t in toks if t != exclude]
        seen = set(); out = []
        for t in toks:
            if t in seen: continue
            seen.add(t); out.append(t)
        return out

    def generate_all_kernels(self, instrs) -> Dict:
        """
        Return dict with:
         - 'cuda_source': single .cu file string
         - 'kernels': list of kernel meta dicts {name, inputs, output, idx}
        """
        parts = ['#include <stdint.h>\n#include <stddef.h>\nextern "C" {\n']
        kernels = []
        for inst in instrs:
            name = f'kernel_{inst.idx}'
            lhs = inst.lhs; rhs = inst.rhs
            idents = self.collect_idents(rhs, exclude=lhs)
            inputs = [t for t in idents if not CUDACodeGen.BASIS_RE.match(t)]
            params = []
            for i in range(8):
                params.append(f'const uint32_t* basis{i}')
            for inp in inputs:
                params.append(f'const uint32_t* {inp}_buf')
            params.append(f'uint32_t* {lhs}_buf')
            params.append('size_t n')
            sig = f'extern "C" __global__ void {name}(' + ', '.join(params) + ')'
            body = ['{', '    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;', '    if (tid >= n) return;']
            for inp in inputs:
                body.append(f'    uint32_t {inp} = {inp}_buf[tid];')
            cexpr = self._expr_to_cuda(rhs)
            body.append(f'    uint32_t {lhs} = (uint32_t)({cexpr});')
            body.append(f'    {lhs}_buf[tid] = {lhs};')
            body.append('}')
            parts.append(sig + '\n' + '\n'.join(body) + '\n')
            kernels.append({'name': name, 'inputs': inputs, 'output': lhs, 'idx': inst.idx})
        parts.append('} // extern C\n')
        self.logger.info(f"Codegen produced {len(kernels)} kernel(s)")
        return {'cuda_source': '\n'.join(parts), 'kernels': kernels}
    '''
    
    """
    CUDACodeGen: generate minimal CUDA kernels for Pablo IR instructions.

    Usage:
        cg = CUDACodeGen()
        got = cg.generate_all_kernels(instrs)
        src = got['cuda_source']
        kernels = got['kernels']
    """
    def __init__(self, n, gpu_memory_bytes: Optional[int] = None, logger=None):
        # logger optional, but we avoid depending on it in this module; if provided, call logger.info/debug
        self.logger = logger or default_logger
        self._pybind_module_state: Dict[Tuple[str, str], Dict[str, bool]] = {}
        self.pybind_module_name = "pybinded_kernels"
        self.blocksize = 128  # default block size for kernel launches
        self._last_cc_summary: Optional[Tuple[List[object], Dict[Tuple[str, int], Dict[str, object]], List[Tuple[str, int]]]] = None
        self._last_simple2_partitions: Optional[List[Dict[str, object]]] = None
        self.total_gpu_memory_bytes: Optional[int] = gpu_memory_bytes
        self.n = n
        self._mem_reuse_summary: Dict[str, Any] = {}
    # ---------------------------
    # Helpers: parse and transform
    # ---------------------------
    def _collect_idents(self, expr: str) -> List[str]:
        """
        Find identifier tokens in expr (in source order, unique).
        Returns list like ['pablo', 'CC__20', ...]
        """
        toks = IDENT_RE.findall(expr)
        seen = []
        out = []
        for t in toks:
            if t in seen:
                continue
            seen.append(t)
            out.append(t)
        return out

    def _collect_basis_indices(self, expr: str) -> List[int]:
        """
        Return list of basis indices used in expr (0..7), unique and in order of first appearance.
        """
        matches = BASIS_RE.findall(expr)
        seen = []
        out = []
        for m in matches:
            idx = int(m)
            if idx not in seen:
                seen.append(idx)
                out.append(idx)
        return out

    def _translate_advance_in_expr(self, expr: str) -> str:
        """
        Replace pablo.Advance(var, k) occurrences with '( (var) >> k )'.
        Multiple occurrences are handled.
        """
        def _repl(m):
            var = m.group(1)
            k = m.group(2)
            # return f'(({var}) >> {k})'
            return f'(({var}) << {k})'
        return ADVANCE_RE.sub(_repl, expr)

    def _is_matchstar(self, expr: str) -> bool:
        """
        Detect whether expression uses MatchStar (we treat as special op)
        """
        return MATCHSTAR_RE.search(expr) is not None

    def _is_advance(self, expr: str) -> bool:
        """
        Detect whether expression uses Advance (we treat as special op)
        """
        return ADVANCE_RE.search(expr) is not None

    def _strip_semicolon(self, s: str) -> str:
        return s.rstrip().rstrip(';')

    def _log_kernel_io_summary(self, group_idx: int, instrs: List[object]) -> None:
        if not instrs:
            return
        self.logger.info(
            f"[FusedCodeGen] Kernel {group_idx} ({len(instrs)} instructions)"
        )
        for inst in instrs:
            idx = getattr(inst, "idx", -1)
            lhs = getattr(inst, "lhs", "") or ""
            op = getattr(getattr(inst, "op_type", None), "name", "UNKNOWN")
            io = getattr(inst, "kernel_io", None) or {}
            inputs = dict(io.get("inputs", {}) or {})
            if not inputs:
                uses = getattr(inst, "uses", []) or []
                inputs = {name: "unknown" for name in uses}
            input_desc = ", ".join(
                f"{name}:{'GLOBAL' if storage == 'global' else storage}"
                for name, storage in inputs.items()
            ) or "-"
            output_storage = io.get("output", "global")
            output_desc = (
                f"{lhs}:{'GLOBAL' if output_storage == 'global' else output_storage}"
                if lhs
                else output_storage
            )
            self.logger.info(
                f"  [idx={idx:04d}] op={op} | inputs={input_desc} | output={output_desc}"
            )

    # ---------------------------
    # Kernel text generation
    # ---------------------------
    def _kernel_param_list(self, used_basis: List[int], other_inputs: List[str], output: str) -> List[str]:
        """
        Build kernel parameter declarations (no 'const', per your requirement).
        used_basis: [0,2,...] -> produce 'uint32_t* basis0', ...
        other_inputs: ['pablo', 'CC__20'] -> produce 'uint32_t* pablo_buf', 'uint32_t* CC__20_buf'
        output: 'adv' -> produce 'uint32_t* adv_buf'
        Order: basis0..basis7 (only those used), then other_inputs in order, then output_buf, then size_t n
        """
        params = []
        for i in used_basis:
            params.append(f'uint32_t* basis{i}')
        for inp in other_inputs:
            params.append(f'uint32_t* {inp}_buf')
        params.append(f'uint32_t* {output}_buf')
        # params.append('size_t n')
        params.append('uint32_t n')
        params.append('uint32_t kernel_idx')  # for debug
        return params

    def _emit_kernel_prologue(self, name: str, params: List[str]) -> List[str]:
        """
        Emission lines for kernel signature and common prologue.
        No 'const' qualifiers per requirement.
        """
        # sig = 'extern "C" __global__ void ' + name + '(' + ', '.join(params) + ')'
        sig = '__global__ void ' + name + '(' + ', '.join(params) + ')'
        prologue = [
            sig,
            '{',
            # '    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;',
            # '    if (tid >= n) return;'
            '    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < n; tid += blockDim.x * gridDim.x) {',
        ]
        return prologue

    def _emit_matchstar_kernel_prologue(self, name: str, params: List[str]) -> List[str]:
        """
        Emission lines for kernel signature and common prologue.
        No 'const' qualifiers per requirement.
        """
        params.append('uint32_t W')
        params.append('GPState* d_blk_carrys')
        sig = '__global__ void ' + name + '(' + ', '.join(params) + ')'
        prologue = [
            sig,
            '{',
            '    int blk_beg = W * blockIdx.x;',
            '    int blk_end = W * (blockIdx.x + 1);',
            '',
            '    using BlockScan = cub::BlockScan<GPState, BLOCK_THREADS>;',
            '    __shared__ typename BlockScan::TempStorage temp_storage;',
            '    for (int tid = blk_beg + threadIdx.x; tid < blk_end; tid += blockDim.x) ',
            '    {',
        ]
        return prologue
    
    def _emit_matchstar_kernel_epilogue(self) -> List[str]:
        lines = []
        lines.append('    }')
        lines.append('}')
        return lines
                
    def _emit_kernel_epilogue(self) -> List[str]:
        # return ['}']
        lines = []
        lines.append('    }')
        lines.append('}')
        return lines


    def _emit_input_loads(self, other_inputs: List[str], used_inputs: List[str]) -> List[str]:
        """
        Generate lines like 'uint32_t CC__20 = CC__20_buf[tid];' only for inputs that are used.
        other_inputs: all candidate input names
        used_inputs: subset that are actually used in the expression (non-basis)
        Return list of lines.
        """
        lines = []
        for inp in other_inputs:
            if inp in used_inputs:
                lines.append(f'        uint32_t {inp} = {inp}_buf[tid];')
        return lines

    # ---------------------------
    # Public API
    # ---------------------------
    def generate_all_kernels(self, instrs: List[object], blocksize: int = 128) -> Dict:
        """
        Generate CUDA source and kernels metadata for a sequence of IR instructions.
        Input: instrs is a list of objects with properties:
            - lhs: string (output name)
            - rhs: string (expression)
            - idx: integer (instruction index)
        Returns:
            {'cuda_source': <str>, 'kernels': [ meta, ... ]}
        """
        self.blocksize = blocksize
        parts = []
        # we avoid including <stdint.h> to keep NVRTC simple; backend will inject typedefs if needed
        # parts.append('// Generated by gParBit CUDACodeGen\nextern \"C\" {\n')
        parts.append('// Generated by gParBit CUDACodeGen\n')
        parts.append('#include <cuda_runtime.h>\n#include <stdint.h>\n')
        parts.append('#include <cuda_runtime_api.h>')
        parts.append('#include <cub/cub.cuh>')
        parts.append('#include <cub/block/block_shuffle.cuh>')
        parts.append('#include <cub/block/block_scan.cuh>\n')
        parts.append('#define BLOCK_THREADS ' + str(blocksize) + '\n')
        parts.append("""
struct GPState {
    unsigned int G; // Generate (1-bit)
    unsigned int P; // Propagate (1-bit)

    // Identity (Neutral) 元素: G=0, P=1 (不生成，但传播)
    __host__ __device__
    static GPState Identity() { return {0, 1}; }
};

struct CarryCombineOp {
    __host__ __device__
    GPState operator()(const GPState A, const GPState B) const {
        // A 是左侧 Word/Block 的状态, B 是右侧 Word/Block 的状态
        
        // New Generate (G): Carry generated by A OR (Carry propagated through A AND carry generated by B)
        // unsigned int newG = A.G | (A.P & B.G);
        unsigned int newG = B.G | (B.P & A.G);
        
        // New Propagate (P): Carry propagated through A AND propagated through B
        unsigned int newP = A.P & B.P;
        
        // GPState result = {newG, newP};
        return {newG, newP};
    }
};
        """)
        parts.append('extern "C" {\n')
        kernels_meta = []

        for inst in instrs:
            lhs = inst.lhs
            rhs = self._strip_semicolon(inst.rhs)
            idx = inst.idx

            # detect special operator types
            if self._is_matchstar(rhs):
                # produce a dedicated MatchStar kernel skeleton; no inlined C expression
                # Determine operands referenced: collect idents and basis indices
                used_basis = self._collect_basis_indices(rhs)
                idents = self._collect_idents(rhs)
                # remove function token names like 'pablo' if not actually a buffer input; we keep all idents except 'pablo' if absent
                # In our IR, typical call is 'pablo.MatchStar(adv3, CC__1...)' -> idents includes ['pablo','MatchStar','adv3','CC__1_9_b_1f_21_7f']
                # We filter function name tokens 'MatchStar' and 'pablo'
                inputs = []
                for name in idents:
                    if name in ('pablo', 'MatchStar', 'Match', 'MatchStar'):  # conservative
                        continue
                    # exclude the lhs itself if accidentally found
                    if name == lhs:
                        continue
                    # basis handled separately
                    if BASIS_RE.match(name):
                        continue
                    # keep candidate input
                    inputs.append(name)

                # Kernel name for MatchStar
                kname = f'kernel_{idx}_block_MatchStar'
                params = self._kernel_param_list(used_basis, inputs, lhs)
                # print(f"{params=}")
                # body = self._emit_matchstar_kernel_prologue(kname, params)
                # body.append('    // TODO: implement MatchStar semantics for this kernel')
                # # typically need to read inputs inside TODO; leave as TODO with minimal safe variable read to avoid unused param warnings:
                # # For inputs that are actually present, we don't load them unless used within TODO.
                # body.append('    // Example (replace with real impl):')
                # for b in used_basis:
                #     body.append(f'    // uint32_t basis{b}_val = basis{b}[tid];')
                # for inp in inputs:
                #     body.append(f'    // uint32_t {inp} = {inp}_buf[tid];')
                # body.append('    // uint32_t ' + lhs + ' = 0; // placeholder')
                # body.append(f'   // {lhs}_buf[tid] = 0;')
                # body += self._emit_matchstar_kernel_epilogue()
                
                body = self._emit_matchstar_kernel_prologue(kname, params)
                body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                body.append(f'        uint32_t T0 = M_word & C_word;')
                body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                body.append(f'        GPState thread_input = {{G_val, P_val}};')
                body.append(f'        GPState prefix_gp;')
                body.append(f'        GPState initial_carry_state = {{d_blk_carrys[blockIdx.x].G, 0}};')
                body.append("")
                
                body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                body.append("")

                body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                body.append(f'        {{')
                body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                body.append(f'            d_blk_carrys[blockIdx.x] = block_carry_out;')
                body.append(f'        }}')
                body.append(f'        __syncthreads();')
                body += self._emit_matchstar_kernel_epilogue()
                
                parts.append('\n'.join(body) + '\n')
                # kernels_meta.append({'name': kname, 'inputs': inputs, 'output': lhs, 'idx': idx, 'op': 'MatchStar'})
                kernels_meta.append({'name': kname, 'inputs': inputs, 'output': lhs, 'others': ['W', 'd_blk_carrys'], 'idx': idx, 'op': 'MatchStar'})
                # kernels_meta.append({'name': kname, 'inputs': inputs, 'output': lhs, 'others': ['W'], 'idx': idx, 'op': 'MatchStar'})
                
                kname = f'kernel_{idx}_global_MatchStar'
                params = self._kernel_param_list(used_basis, inputs, lhs)
                
                # body = self._emit_matchstar_kernel_prologue(kname, params)
                # body.append('    // TODO: implement MatchStar semantics for this kernel')
                # # typically need to read inputs inside TODO; leave as TODO with minimal safe variable read to avoid unused param warnings:
                # # For inputs that are actually present, we don't load them unless used within TODO.
                # body.append('    // Example (replace with real impl):')
                # for b in used_basis:
                #     body.append(f'    // uint32_t basis{b}_val = basis{b}[tid];')
                # for inp in inputs:
                #     body.append(f'    // uint32_t {inp} = {inp}_buf[tid];')
                # body.append('    // uint32_t ' + lhs + ' = 0; // placeholder')
                # body.append(f'    // {lhs}_buf[tid] = 0;')
                # body += self._emit_matchstar_kernel_epilogue()
                
                body = self._emit_matchstar_kernel_prologue(kname, params)
                body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                body.append(f'        uint32_t T0 = M_word & C_word;')
                body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                body.append(f'        GPState thread_input = {{G_val, P_val}};')
                body.append(f'        GPState prefix_gp;')
                body.append(f'        GPState initial_carry_state = {{d_blk_carrys[blockIdx.x].G, 0}};')
                body.append("")
                
                body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                body.append("")
                body.append(f'        uint32_t T1 = T0_plus_C + prefix_gp.G;')
                body.append(f'        uint32_t T2 = T1 ^ C_word;')
                body.append(f'        uint32_t M2 = T2 | M_word;')
                body.append(f'        {lhs}_buf[tid] = M2;')
                body.append("")

                body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                body.append(f'        {{')
                body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                body.append(f'            d_blk_carrys[blockIdx.x] = block_carry_out;')
                body.append(f'        }}')
                body.append(f'        __syncthreads();')
                body += self._emit_matchstar_kernel_epilogue()
                
                parts.append('\n'.join(body) + '\n')
                # kernels_meta.append({'name': kname, 'inputs': inputs, 'output': lhs, 'idx': idx, 'op': 'MatchStar'})
                kernels_meta.append({'name': kname, 'inputs': inputs, 'output': lhs, 'others': ['W', 'd_blk_carrys'], 'idx': idx, 'op': 'MatchStar'})
                # kernels_meta.append({'name': kname, 'inputs': inputs, 'output': lhs, 'others': ['W'], 'idx': idx, 'op': 'MatchStar'})
                if self.logger:
                    # self.logger.debug(f'Generated MatchStar kernel {kname} (idx={idx}) with basis {used_basis} inputs {inputs}')
                    pass
                continue  # next instruction

            # Not a MatchStar: treat as normal expression
            # Translate Advance inside expression
            expr = self._translate_advance_in_expr(rhs)
            # Collect basis indices and identifiers used
            used_basis = self._collect_basis_indices(expr)
            idents = self._collect_idents(expr)
            # Determine other input operands (non-basis, excluding the lhs itself)
            other_inputs = []
            for name in idents:
                # skip function names and numeric tokens
                if name == lhs:
                    continue
                if BASIS_RE.match(name):
                    continue
                # If name is a known operator token like 'and' or 'or' might be matched by IDENT_RE, but skip common pablo tokens
                if name in ('and', 'or', 'not',):
                    continue
                # We might accidentally capture 'MatchStar' or 'Advance'; skip those if present
                if name in ('MatchStar','Advance','pablo'):
                    continue
                # Add as input
                other_inputs.append(name)

            # unique-ify while preserving order
            seen = set(); clean_other_inputs = []
            for a in other_inputs:
                if a in seen: continue
                seen.add(a); clean_other_inputs.append(a)

            # Build kernel signature and body
            kname = f'kernel_{idx}'
            if self._is_advance(rhs):
                kname = f'kernel_{idx}_Advance'
                # print(f'Generating Advance expr: {expr}')
            params = self._kernel_param_list(used_basis, clean_other_inputs, lhs)
            prologue = self._emit_kernel_prologue(kname, params)
            # print(f"{clean_other_inputs=}, {expr=}")
            # Determine which of clean_other_inputs are actually referenced in expr (they should be)
            used_inputs = []
            for inp in clean_other_inputs:
                if re.search(r'\b' + re.escape(inp) + r'\b', expr):
                    used_inputs.append(inp)

            # Emit loads only for non-basis inputs that are used
            loads = self._emit_input_loads(clean_other_inputs, used_inputs)
            body_lines = prologue + loads

            # Build expression: replace basisX with basisX[tid] and leave other names as variables (we may have loaded them)
            def _basis_repl(m):
                return f'basis{m.group(1)}[tid]'

            expr_for_c = BASIS_RE.sub(_basis_repl, expr)
            # For other inputs that were not loaded (shouldn't happen), we use inp_buf[tid] inline
            for inp in clean_other_inputs:
                if inp not in used_inputs:
                    # not loaded into local var, replace occurrences with inp_buf[tid]
                    expr_for_c = re.sub(r'\b' + re.escape(inp) + r'\b', f'{inp}_buf[tid]', expr_for_c)
            
            params_in_order = []
            op = ''
            if '~' in expr_for_c:
                op = '~'
                pattern = r'\(\s*~\s*([^\s)]+)\s*\)'
                match = re.search(pattern, expr)
                if match:
                    operand = match.group(1).strip()
                    params_in_order = [operand]
            if '&' in expr_for_c:
                op = '&'
                pattern = r'\(\s*([^\s|&,]+)\s*[&|]\s*([^\s|&,]+)\s*\)'
                match = re.search(pattern, expr)
                if match:
                    left = match.group(1).strip()
                    right = match.group(2).strip()
                    params_in_order = [left, right]
            if '|' in expr_for_c:
                op = '|'
                pattern = r'\(\s*([^\s|&,]+)\s*[&|]\s*([^\s|&,]+)\s*\)'
                match = re.search(pattern, expr)
                if match:
                    left = match.group(1).strip()
                    right = match.group(2).strip()
                    params_in_order = [left, right]
            # if '>>' in expr_for_c:
            if '<<' in expr_for_c:
                op = '>>'
                # op = '<<'
                pattern = r'\(\s*([a-zA-Z_]\w*)\s*\)\s*(?:>>|<<)\s*\d+'
                match = re.search(pattern, expr)
                if match:
                    left = match.group(1).strip()
                    params_in_order = [left]
            if '?' in expr_for_c:
                op = '?'
                pattern = r'\((.+?)\s*\?\s*(.+?)\s*:\s*(.+?)\)'
                match = re.search(pattern, expr)
                if match:
                    # group(1), group(2), group(3) 分别对应三个捕获组
                    condition = match.group(1).strip()
                    true_value = match.group(2).strip()
                    false_value = match.group(3).strip()
                    # print(f"Condition: {condition}, True Value: {true_value}, False Value: {false_value}")
                    params_in_order = [condition, true_value, false_value]
            # print(f"kernel {idx}, Operator: {expr}, Params: {params_in_order}")

            # ==================== Core computation line ====================
            # Only declare local vars that are used in RHS
            # If some clean_other_inputs are used, we already declared them as local uint32_t variables in loads
            body_lines.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
            # if idx == 151 or idx == 115:
            #     body_lines.append(f'    if (tid == 32) {{')
            #     body_lines.append(f'        printf("Debug: kernel_{idx} tid=%u, {lhs}=%08X\\n", tid, {lhs});')
            #     body_lines.append(f'        printf("Debug: kernel_{idx} inputs: {params_in_order[0]}=%08X, {params_in_order[1]}=%08X\\n", {params_in_order[0]}, {params_in_order[1]});')
            #     body_lines.append(f'    }}')

            if self._is_advance(rhs):
                adv_match = ADVANCE_RE.search(self._strip_semicolon(rhs))
                adv_src = adv_match.group(1) if adv_match else (params_in_order[0] if params_in_order else "")
                if adv_src and adv_src.isdigit():
                    const_val = int(adv_src)
                    const_word = "0xFFFFFFFFu" if const_val == 1 else "0"
                    body_lines.append(
                        f'        if (tid > 0)  {lhs} |= (({const_word} >> 31));  // Advance special handling (const src)'
                    )
                elif adv_src:
                    body_lines.append(
                        f'        if (tid > 0)  {lhs} |= (({adv_src}_buf[tid - 1] >> 31));  // Advance special handling'
                    )
            body_lines.append(f'        {lhs}_buf[tid] = {lhs};')
            body_lines += self._emit_kernel_epilogue()
            parts.append('\n'.join(body_lines) + '\n')

            # kernels_meta.append({'name': kname, 'inputs': clean_other_inputs, 'output': lhs, 'idx': idx, 'op': 'expr'})
            kernels_meta.append({
                                'name': kname,
                                'inputs': clean_other_inputs,
                                'output': lhs,
                                'idx': idx,
                                'op': op,
                                'basis': used_basis,  # ← 记录用到哪些 basis
                                'params_in_order': params_in_order  # ← 记录三元运算符的参数顺序
                            })
            if self.logger:
                # self.logger.debug(f'Generated kernel {kname} (idx={idx}) inputs={clean_other_inputs} basis={used_basis} output={lhs}')
                pass

        parts.append('} // extern \"C\"\n')
        cuda_source = '\n'.join(parts)

        return {'cuda_source': cuda_source, 'kernels': kernels_meta}


    def _record_dependency_stats(self, kernel_groups: List[List[object]], verbose: bool = False) -> None:
        if not kernel_groups or not kernel_groups[0]:
            return

        first_group = kernel_groups[0]
        cc_chain_map: Dict[str, List[Dict[str, object]]] = {}
        cc_graph_cache: Dict[
            str, Tuple[Dict[int, Dict[str, object]], Dict[int, Set[int]], Optional[int]]
        ] = {}

        for inst in first_group:
            lhs = getattr(inst, "lhs", "")
            dependency_chain = getattr(inst, "dependency_chain", None)
            if not (lhs and lhs.startswith("CC__") and dependency_chain):
                continue
            cc_chain_map[lhs] = dependency_chain
            node_map = {
                item.get("idx"): item
                for item in dependency_chain
                if item.get("idx") is not None
            }
            reverse_edges: Dict[int, Set[int]] = {}
            for node in dependency_chain:
                parent_idx = node.get("idx")
                for dep_idx in node.get("deps", []) or []:
                    reverse_edges.setdefault(dep_idx, set()).add(parent_idx)
            root_idx = dependency_chain[-1].get("idx")
            cc_graph_cache[lhs] = (node_map, reverse_edges, root_idx)
            if verbose:
                print(f"{lhs}:")
                visited: Set[int] = set()

                def _print_dep(idx_val: int, depth: int) -> None:
                    if idx_val in visited:
                        return
                    visited.add(idx_val)
                    node = node_map.get(idx_val)
                    if not node:
                        return
                    name = node.get("lhs")
                    op = node.get("op_detail") or node.get("op")
                    print(f"{'  '*depth}{name} (idx={idx_val}, op={op})")
                    for dep_idx in node.get("deps", []) or []:
                        _print_dep(dep_idx, depth + 1)

                if root_idx is not None:
                    _print_dep(root_idx, 0)
                print()

        summary_stats: Dict[Tuple[str, int], Dict[str, object]] = {}
        summary_order: List[Tuple[str, int]] = []
        detail_rows: List[Dict[str, object]] = []

        for inst in first_group:
            lhs = getattr(inst, "lhs", "")
            if lhs and lhs.startswith("CC__"):
                continue
            cc_dependents = getattr(inst, "cc_dependents", None)
            if not cc_dependents:
                continue
            node_label = lhs or f"inst_{getattr(inst, 'idx', None)}"
            op_name = getattr(inst, "op_detail", None) or getattr(
                getattr(inst, "op_type", None), "name", None
            )
            idx_val = getattr(inst, "idx", None)

            for cc_name in cc_dependents:
                graph = cc_graph_cache.get(cc_name)
                if not graph:
                    continue
                node_map, reverse_edges, root_idx = graph
                if idx_val not in node_map or root_idx is None:
                    continue

                def _shortest_path(
                    start_idx_val: int, target_idx_val: int
                ) -> Optional[List[int]]:
                    dq = deque([start_idx_val])
                    parent: Dict[int, Optional[int]] = {start_idx_val: None}
                    while dq:
                        cur = dq.popleft()
                        if cur == target_idx_val:
                            break
                        for nxt in reverse_edges.get(cur, set()):
                            if nxt not in parent:
                                parent[nxt] = cur
                                dq.append(nxt)
                    if target_idx_val not in parent:
                        return None
                    path_idxs: List[int] = []
                    cur_idx = target_idx_val
                    while cur_idx is not None:
                        path_idxs.append(cur_idx)
                        cur_idx = parent[cur_idx]
                    path_idxs.reverse()
                    return path_idxs

                path_idx_list = _shortest_path(idx_val, root_idx)
                if not path_idx_list:
                    continue
                path_nodes = [
                    node_map[idx_entry]
                    for idx_entry in path_idx_list
                    if idx_entry in node_map
                ]
                if not path_nodes:
                    continue
                op_counter = Counter()
                for node in path_nodes:
                    opname = node.get("op_detail") or node.get("op") or "UNKNOWN"
                    op_counter[opname] += 1
                path_nodes_desc = " -> ".join(
                    f"{node.get('lhs')} (idx={node.get('idx')}, op={node.get('op_detail') or node.get('op')})"
                    for node in path_nodes
                )
                detail_rows.append(
                    {
                        "variable": node_label,
                        "idx": idx_val,
                        "op": op_name,
                        "cc": cc_name,
                        "path_length": len(path_nodes),
                        "path_nodes": path_nodes_desc,
                        "op_counts": json.dumps(dict(op_counter)),
                    }
                )
                stats_key = (node_label, idx_val)
                if stats_key not in summary_stats:
                    summary_order.append(stats_key)
                    summary_stats[stats_key] = {
                        "variable": node_label,
                        "idx": idx_val,
                        "op": op_name,
                        "ccs": set(),
                        "path_lengths": [],
                        "op_counts": Counter(),
                    }
                stats_entry = summary_stats[stats_key]
                stats_entry["ccs"].add(cc_name)
                stats_entry["path_lengths"].append(len(path_nodes))
                stats_entry["op_counts"].update(op_counter)
                if verbose:
                    print(f"{node_label} (idx={idx_val}, op={op_name})")
                    def _print_forward(curr_idx: int, depth: int, visited_path: Set[int]) -> None:
                        if curr_idx in visited_path:
                            return
                        visited_path.add(curr_idx)
                        node = node_map.get(curr_idx)
                        if not node:
                            return
                        name = node.get("lhs")
                        op = node.get("op_detail") or node.get("op")
                        print(f"{'  '*(depth+1)}{name} (idx={curr_idx}, op={op})")
                        children = reverse_edges.get(curr_idx, set())
                        if not children:
                            print(f"{'  '*(depth+2)}=> {cc_name}")
                        for child_idx in children:
                            _print_forward(child_idx, depth + 1, visited_path.copy())

                    _print_forward(idx_val, 0, set())
                    print()

        if summary_stats:
            summary_path = Path("scripts/middle_var_cc_summary.csv")
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = [
                "variable",
                "idx",
                "op",
                "cc_count",
                "avg_path_length",
                "min_path_length",
                "max_path_length",
                "op_counts",
            ]
            summary_rows = []
            for key in summary_order:
                info = summary_stats.get(key)
                if not info:
                    continue
                lengths = info["path_lengths"]
                avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0
                summary_rows.append(
                    {
                        "variable": info["variable"],
                        "idx": info["idx"],
                        "op": info["op"],
                        "cc_count": len(info["ccs"]),
                        "avg_path_length": f"{avg_len:.3f}",
                        "min_path_length": min(lengths) if lengths else 0,
                        "max_path_length": max(lengths) if lengths else 0,
                        "op_counts": json.dumps(dict(info["op_counts"])),
                    }
                )
            with summary_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_rows)

        if detail_rows:
            detail_path = Path("scripts/middle_var_cc_details.csv")
            detail_path.parent.mkdir(parents=True, exist_ok=True)
            detail_fields = [
                "variable",
                "idx",
                "op",
                "cc",
                "path_length",
                "path_nodes",
                "op_counts",
            ]
            with detail_path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=detail_fields)
                writer.writeheader()
                writer.writerows(detail_rows)

        self._last_cc_summary = (first_group, summary_stats, summary_order)

        self.analyze_cc_partitions(
                    kernel_groups,
                    strategy='simple2',
                    target_parts=20,
                )

    def _build_label_map(self, instrs: List[object]) -> Dict[str, object]:
        mapping: Dict[str, object] = {}
        for inst in instrs:
            lhs = getattr(inst, "lhs", "")
            idx_val = getattr(inst, "idx", None)
            label = lhs or (f"inst_{idx_val}" if idx_val is not None else None)
            if label:
                mapping[label] = inst
        return mapping

    def _suggest_cc_partitions(
        self,
        first_group: List[object],
        summary_stats: Dict[Tuple[str, int], Dict[str, object]],
        summary_order: List[Tuple[str, int]],
        label_to_inst: Dict[str, object],
    ) -> None:
        if not summary_stats:
            return

        graph: Dict[str, Set[str]] = defaultdict(set)
        for key in summary_order:
            info = summary_stats.get(key)
            if not info:
                continue
            var = info["variable"]
            ccs = info["ccs"]
            if not ccs:
                continue
            for cc in ccs:
                graph[var].add(cc)
                graph[cc].add(var)

        if graph:
            print("[CC Partitioning] Dependency edges (variable <-> CC):")
            printed = set()
            for node, neighbors in graph.items():
                for neigh in neighbors:
                    edge = tuple(sorted((node, neigh)))
                    if edge in printed:
                        continue
                    printed.add(edge)
                    print(f"  {edge[0]} -- {edge[1]}")
            print()

        partitions: List[Set[str]] = []
        visited: Set[str] = set()
        for node in graph:
            if node in visited:
                continue
            stack = [node]
            component: Set[str] = set()
            has_cc = False
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                component.add(cur)
                if cur.startswith("CC__"):
                    has_cc = True
                for nxt in graph.get(cur, set()):
                    if nxt not in visited:
                        stack.append(nxt)
            if has_cc:
                partitions.append(component)

        if not partitions:
            return

        print("[CC Partitioning] Proposed sub-kernel splits:")
        for idx, nodes in enumerate(partitions):
            cc_nodes = sorted(n for n in nodes if n.startswith("CC__"))
            var_nodes = sorted(n for n in nodes if not n.startswith("CC__"))
            part_insts = []
            for name in sorted(nodes):
                inst = label_to_inst.get(name)
                if inst:
                    part_insts.append(inst)
            print(f"  Partition {idx}:")
            print(f"    CC outputs ({len(cc_nodes)}): {cc_nodes}")
            print(f"    Dep vars ({len(var_nodes)}): {var_nodes}")
            print("    Instructions:")
            for inst in part_insts:
                lhs = getattr(inst, "lhs", "")
                rhs = getattr(inst, "rhs", "")
                inst_idx = getattr(inst, "idx", "?")
                print(f"      [{inst_idx}] {lhs} = {rhs}")
            print()
    
    def analyze_cc_partitions(
        self,
        kernel_groups: List[List[object]],
        strategy: str = "legacy",
        target_parts: Optional[int] = None,
    ) -> Optional[List[Dict[str, object]]]:
        if not kernel_groups or not kernel_groups[0]:
            print("[CC Partitioning] No kernel groups available.")
            return None
        if (
            self._last_cc_summary
            and self._last_cc_summary[0] is kernel_groups[0]
        ):
            first_group, summary_stats, summary_order = self._last_cc_summary
        else:
            self._record_dependency_stats(kernel_groups, verbose=False)
            if not self._last_cc_summary:
                print("[CC Partitioning] Unable to collect summary data.")
                return None
            first_group, summary_stats, summary_order = self._last_cc_summary

        label_map = self._build_label_map(first_group)
        result = None
        # print(f"{summary_order=}")
        if strategy == "legacy":
            result = self._suggest_cc_partitions(first_group, summary_stats, summary_order, label_map)
        elif strategy == "optimize":
            if target_parts is None:
                try:
                    target_parts = int(os.environ.get("GPARBIT_CC_PARTITIONS", "2"))
                except ValueError:
                    target_parts = 2
            if target_parts <= 1:
                print("[CC Partitioning][opt] target_parts <= 1, skipping optimization.")
                return None
            result = self._optimize_cc_partitions(
                first_group,
                summary_stats,
                summary_order,
                label_map,
                target_parts,
            )
        elif strategy == "simple":
            if target_parts is None:
                try:
                    target_parts = int(os.environ.get("GPARBIT_CC_SIMPLE_PARTS", "2"))
                except ValueError:
                    target_parts = 2
            result = self._simple_cc_partitions(
                first_group,
                summary_stats,
                summary_order,
                label_map,
                target_parts,
            )
        elif strategy == "simple2":
            if target_parts is None:
                try:
                    target_parts = int(os.environ.get("GPARBIT_CC_SIMPLE_INST_LIMIT", "50"))
                except ValueError:
                    target_parts = 50
            result = self._simple2_cc_partitions(
                first_group,
                summary_stats,
                summary_order,
                label_map,
                target_parts,
            )
        else:
            raise ValueError(f"Unknown CC partition strategy '{strategy}'.")
        return result

    def _optimize_cc_partitions(
        self,
        first_group: List[object],
        summary_stats: Dict[Tuple[str, int], Dict[str, object]],
        summary_order: List[Tuple[str, int]],
        label_to_inst: Dict[str, object],
        target_parts: int,
    ) -> None:
        """
        Partition CC outputs into `target_parts` ordered groups to minimize cross-kernel globals.
        Each CC retains its original sequence order (cc_order). We treat each intermediate variable
        as needing global storage if the range of CC indices it feeds spans multiple partitions.
        """
        cc_order: List[str] = []
        seen_cc: Set[str] = set()
        for inst in first_group:
            lhs = getattr(inst, "lhs", "")
            if lhs and lhs.startswith("CC__") and lhs not in seen_cc:
                seen_cc.add(lhs)
                cc_order.append(lhs)
        n = len(cc_order)
        if n == 0:
            return
        target_parts = max(1, min(target_parts, n))
        cc_index = {name: idx for idx, name in enumerate(cc_order)}

        # For each intermediate variable, compute the span [l,r] of CC indices it influences.
        var_ranges: List[Tuple[str, int, int]] = []
        for key in summary_order:
            info = summary_stats.get(key)
            # print(f"{key=}, {info=}")
            if not info:
                continue
            cc_indices = [cc_index[cc] for cc in info["ccs"] if cc in cc_index]
            if not cc_indices:
                continue
            l = min(cc_indices)
            r = max(cc_indices)
            var_ranges.append((info["variable"], l, r))
        if not var_ranges:
            return

        """
        “拿到收益”指的是：当某个子 kernel 覆盖了变量 name 影响的所有 CC（它的 [l, r] 范围）时，
        这个变量就不用写回全局内存，可以在该子 kernel 内仅用寄存器保存。
        我们把这种“能避免 spill”视为一个正面的贡献
        所以 gain[i][j] 就记录了区间 [i, j] 能让多少变量保持本地（即收益）。
        DP 的目标就是选出 target_parts 个区间，让 gain 总和最大化，
        也就是让尽可能多的变量都 stay local 从而减少必须写全局的变量数。
        """
        n_vars = len(var_ranges)
        # gain[i][j] counts how many variables can stay local if we form a segment covering cc_order[i..j].
        gain = [[0] * n for _ in range(n)]
        for name, l, r in var_ranges:
            print(f"'{name}' spans CC indices [{l}, {r}]")
            for i in range(l + 1):
                for j in range(r, n):
                    gain[i][j] += 1

        k = target_parts
        # dp[p][j]: best local-variable count using p segments to cover cc_order[0..j].
        dp = [[-1] * n for _ in range(k + 1)]
        choice = [[-1] * n for _ in range(k + 1)]
        for j in range(n):
            dp[1][j] = gain[0][j]
        for p in range(2, k + 1):
            for j in range(p - 1, n):
                best = -1
                best_split = -1
                for m in range(p - 2, j):
                    if dp[p - 1][m] < 0:
                        continue
                    val = dp[p - 1][m] + gain[m + 1][j]
                    if val > best:
                        best = val
                        best_split = m
                dp[p][j] = best
                choice[p][j] = best_split

        if dp[k][n - 1] < 0:
            return

        # Backtrack to recover segment boundaries [seg_l, seg_r].
        segments: List[Tuple[int, int]] = []
        cur_end = n - 1
        cur_parts = k
        while cur_parts > 0 and cur_end >= 0:
            start = 0 if cur_parts == 1 else choice[cur_parts][cur_end] + 1
            segments.append((start, cur_end))
            cur_end = choice[cur_parts][cur_end]
            cur_parts -= 1
        segments.reverse()

        # After determining segments, mark which variables are fully local vs. must spill to global memory.
        partition_vars: Dict[int, List[str]] = defaultdict(list)
        global_vars: List[str] = []
        global_var_spans: Dict[str, Tuple[int, int]] = {}
        for name, l, r in var_ranges:
            assigned = False
            for idx, (seg_l, seg_r) in enumerate(segments):
                if l >= seg_l and r <= seg_r:
                    partition_vars[idx].append(name)
                    assigned = True
                    break
            if not assigned:
                global_vars.append(name)
                global_var_spans[name] = (l, r)

        print(
            f"[CC Partitioning][opt] CC count={n}, target parts={len(segments)}, "
            f"local vars={n_vars - len(global_vars)}, global spill vars={len(global_vars)}"
        )
        for idx, (seg_l, seg_r) in enumerate(segments):
            cc_subset = cc_order[seg_l : seg_r + 1]
            cc_set = set(cc_subset)
            local_vars = partition_vars.get(idx, [])
            # Collect every variable whose CC set intersects this partition
            all_touching_vars: List[str] = []
            for info in summary_stats.values():
                if info and info["ccs"] & cc_set:
                    all_touching_vars.append(info["variable"])
            node_labels = set(cc_subset) | set(all_touching_vars)
            insts = [
                inst
                for inst in (label_to_inst.get(label) for label in node_labels)
                if inst is not None
            ]
            insts.sort(key=lambda inst: getattr(inst, "idx", math.inf))
            print(f"  Opt Partition {idx}: CC range [{seg_l}, {seg_r}] => {cc_subset}")
            print(f"    Local vars ({len(local_vars)}): {local_vars}")
            shared = []
            for name in sorted(set(all_touching_vars)):
                if name not in local_vars:
                    shared.append(name)
            print(f"    Global vars (need mem) touching this part: {shared}")
            print("    Instructions:")
            for inst in insts:
                lhs = getattr(inst, "lhs", "")
                rhs = getattr(inst, "rhs", "")
                inst_idx = getattr(inst, "idx", "?")
                print(f"      [{inst_idx}] {lhs} = {rhs}")
            print()
        print(f"  Variables requiring global storage ({len(global_vars)}): {global_vars}\n")

    def _simple_cc_partitions(
        self,
        first_group: List[object],
        summary_stats: Dict[Tuple[str, int], Dict[str, object]],
        summary_order: List[Tuple[str, int]],
        label_to_inst: Dict[str, object],
        target_parts: int,
    ) -> None:
        """
        Simple sequential strategy: evenly split CC outputs into `target_parts` buckets.
        Intermediates are recomputed per bucket; only CC outputs spill to global memory.
        """
        cc_order: List[str] = []
        seen_cc: Set[str] = set()
        for inst in first_group:
            lhs = getattr(inst, "lhs", "")
            if lhs and lhs.startswith("CC__") and lhs not in seen_cc:
                seen_cc.add(lhs)
                cc_order.append(lhs)
        n = len(cc_order)
        if n == 0 or target_parts <= 0:
            return
        size = math.ceil(n / min(target_parts, n))
        parts = []
        start = 0
        while start < n:
            end = min(start + size, n)
            parts.append((start, end))
            start = end
        print(f"[CC Partitioning][simple] CC count={n}, target parts={len(parts)}, chunk size≈{size}")
        for idx, (seg_l, seg_r) in enumerate(parts):
            cc_subset = cc_order[seg_l:seg_r]
            node_labels = set(cc_subset)
            cc_set = set(cc_subset)
            for info in summary_stats.values():
                if info and info["ccs"] & cc_set:
                    node_labels.add(info["variable"])
            insts = [
                inst
                for inst in (label_to_inst.get(label) for label in node_labels)
                if inst is not None
            ]
            insts.sort(key=lambda inst: getattr(inst, "idx", math.inf))
            print(f"  Simple Partition {idx}: CCs={cc_subset}")
            print("    Instructions:")
            for inst in insts:
                lhs = getattr(inst, "lhs", "")
                rhs = getattr(inst, "rhs", "")
                inst_idx = getattr(inst, "idx", "?")
                print(f"      [{inst_idx}] {lhs} = {rhs}")
            print()

    def _simple2_cc_partitions(
        self,
        first_group: List[object],
        summary_stats: Dict[Tuple[str, int], Dict[str, object]],
        summary_order: List[Tuple[str, int]],
        label_to_inst: Dict[str, object],
        inst_budget: int,
    ) -> Optional[List[Dict[str, object]]]:
        """
        Simple strategy 2: assign CC outputs sequentially until the total number of unique
        instructions (CC + dependencies) reaches inst_budget, then start a new sub-kernel.
        Intermediates may repeat across sub-kernels; only CC outputs spill to global memory.
        """
        self._last_simple2_partitions = None
        if inst_budget <= 0:
            print("[CC Partitioning][simple2] inst_budget <= 0, skipping.")
            return None
        cc_order: List[str] = []
        seen_cc: Set[str] = set()
        for inst in first_group:
            lhs = getattr(inst, "lhs", "")
            if lhs and lhs.startswith("CC__") and lhs not in seen_cc:
                seen_cc.add(lhs)
                cc_order.append(lhs)
        if not cc_order:
            return None

        partitions: List[Dict[str, object]] = []
        idx = 0
        while idx < len(cc_order):
            current_ccs: List[str] = []
            node_labels: Set[str] = set()
            inst_ids: Set[int] = set()
            total_inst = 0
            while idx < len(cc_order):
                cc_name = cc_order[idx]
                candidate_labels = set(node_labels)
                candidate_labels.add(cc_name)
                for info in summary_stats.values():
                    if info and cc_name in info["ccs"]:
                        candidate_labels.add(info["variable"])
                candidate_inst_ids = set(inst_ids)
                new_count = 0
                for inst in (
                    label_to_inst.get(label) for label in candidate_labels
                ):
                    if inst is None:
                        continue
                    inst_idx = getattr(inst, "idx", None)
                    if inst_idx not in candidate_inst_ids:
                        candidate_inst_ids.add(inst_idx)
                        new_count += 1
                if total_inst + new_count > inst_budget and current_ccs:
                    break
                idx += 1
                current_ccs.append(cc_name)
                node_labels = candidate_labels
                inst_ids = set(candidate_inst_ids)
                total_inst += new_count
            partitions.append(
                {
                    "ccs": list(current_ccs),
                    "inst_ids": set(inst_ids),
                }
            )

        # print(f"[CC Partitioning][simple2] inst_budget={inst_budget}, partitions={len(partitions)}")
        stored_partitions: List[Dict[str, object]] = []
        for idx, part in enumerate(partitions):
            ccs = part["ccs"]
            inst_ids = part["inst_ids"]
            inst_id_list = sorted(i for i in inst_ids if i is not None)
            # print(f"  Simple2 Partition {idx}: CCs={ccs}")
            insts = [
                inst
                for inst in label_to_inst.values()
                if getattr(inst, "idx", None) in inst_ids
            ]
            insts.sort(key=lambda inst: getattr(inst, "idx", math.inf))
            # print(f"    total instructions: {len(insts)}; inst_ids={inst_id_list}")
            # print("    Instructions:")
            for inst in insts:
                lhs = getattr(inst, "lhs", "")
                rhs = getattr(inst, "rhs", "")
                inst_idx = getattr(inst, "idx", "?")
            #     print(f"      [{inst_idx}] {lhs} = {rhs}")
            # print()
            stored_partitions.append(
                {
                    "ccs": list(ccs),
                    "inst_ids": inst_id_list,
                    "instructions": insts,
                }
            )
        self._last_simple2_partitions = stored_partitions
        return stored_partitions

    def _emit_fused_kernel_prologue(self, name: str, params: List[str]) -> List[str]:
        # sig = '__global__ void ' + name + '(' + ', '.join(params) + ')'
        sig = '__global__ void ' + name + '(\n'
        # for i, p in enumerate(params):
        #     if i > 0:
        #         sig += ', \n'
        #     sig += '    ' + p
        for i in range(0, len(params), 5):
            chunk = params[i:i+5]
            if i > 0:
                sig += ', \n'
            sig += '    ' + ', '.join(chunk)
        sig += '\n) {'
        prologue = [
            sig,
            # '{',
            '    int blk_beg = W * blockIdx.x;',
            '    int blk_end = W * (blockIdx.x + 1);',
            '',
            '    using BlockScan = cub::BlockScan<GPState, BLOCK_THREADS>;',
            '    __shared__ typename BlockScan::TempStorage temp_storage;',
            # '    for (int tid = blk_beg + threadIdx.x; tid < blk_end; tid += blockDim.x) ',
            '    for (int tid = blk_beg + threadIdx.x; tid < min(n, blk_end); tid += blockDim.x) ',
            # '    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < n; tid += blockDim.x * gridDim.x) ',
            '    {',
        ]
        return prologue
    
    def generate_fused_kernels(self, 
                                kernel_groups: List[List[object]], 
                                blocksize: int = 128,
                            ) -> Dict:
        """
        Generate CUDA code for fused kernels (list of instruction groups). 
        """
        self.blocksize = blocksize
        parts = []
        '''
        # we avoid including <stdint.h> to keep NVRTC simple; backend will inject typedefs if needed
        # parts.append('// Generated by gParBit CUDACodeGen\nextern \"C\" {\n')
        parts.append('// Generated by gParBit CUDACodeGen\n')
        parts.append('#include <cuda_runtime.h>\n#include <stdint.h>\n')
        parts.append('#include <cuda_runtime_api.h>')
        parts.append('#include <cub/cub.cuh>')
        parts.append('#include <cub/block/block_shuffle.cuh>')
        parts.append('#include <cub/block/block_scan.cuh>\n')
        parts.append('#define BLOCK_THREADS ' + str(blocksize) + '\n')
        parts.append("""
struct GPState {
    unsigned int G; // Generate (1-bit)
    unsigned int P; // Propagate (1-bit)

    // Identity (Neutral) 元素: G=0, P=1 (不生成，但传播)
    __host__ __device__
    static GPState Identity() { return {0, 1}; }
};

struct CarryCombineOp {
    __host__ __device__
    GPState operator()(const GPState A, const GPState B) const {
        // A 是左侧 Word/Block 的状态, B 是右侧 Word/Block 的状态
        
        // New Generate (G): Carry generated by A OR (Carry propagated through A AND carry generated by B)
        // unsigned int newG = A.G | (A.P & B.G);
        unsigned int newG = B.G | (B.P & A.G);
        
        // New Propagate (P): Carry propagated through A AND propagated through B
        unsigned int newP = A.P & B.P;
        
        // GPState result = {newG, newP};
        return {newG, newP};
    }
};

template <typename T>
__device__ __forceinline__
void guarded_scatter_store(T v, T* out, int tid) {
    unsigned m = __activemask();
    if (__any_sync(m, v != 0)) {
        out[tid] = v;
    }
}

template <typename T>
__device__ __forceinline__
void warp_guarded_store(T v, T* out, int tid, unsigned full_mask = 0xffffffffu) {
    unsigned m = __ballot_sync(full_mask, v != T(0));
    if (m == 0) return;           // 整 warp 全 0 完全跳过 store 发射
    out[tid] = v;  // lane 级谓词写
}
        """)
        
        '''
        parts.append('#if 1')
        # Header
        parts.extend(pybind_includes_block())
        parts.append(header_includes_block(blocksize))
        parts.append(cuda_macro_block())
        parts.append(gpu_timer_struct())

        parts.append('#endif\n')
        
        kernel_args_defs: List[str] = []
        all_globals: Set[str] = set()
        for instrs in kernel_groups:
            all_globals.update(getattr(instrs, "global_vars", None) or [])
        # if all_globals:
        #     kernel_args_defs.append("struct KernelArgs {")
        #     def _global_sort_key(var_name: str) -> tuple:
        #         if var_name.startswith("basis") and var_name[5:].isdigit():
        #             return (0, int(var_name[5:]), var_name)
        #         if var_name.startswith("CC__"):
        #             return (1, 0, var_name)
        #         return (2, 0, var_name)

        #     for name in sorted(all_globals, key=_global_sort_key):
        #         if name.startswith("basis") and name[5:].isdigit():
        #             field = name
        #         else:
        #             field = name if name.endswith("_buf") else f"{name}_buf"
        #         kernel_args_defs.append(f"    uint32_t* {field};")
        #     kernel_args_defs.append("};")
        #     kernel_args_defs.append("")
        #     parts.append("\n".join(kernel_args_defs))
            
        parts.append('#if 1\n')
        parts.append('extern "C" {\n')
        kernels_meta = []
        
        '''
        self._record_dependency_stats(kernel_groups, verbose=False)
        simple2_partitions = getattr(self, "_last_simple2_partitions", None)
        if simple2_partitions:
            # print(f"[generate_fused_kernels] simple2 partitions ready: {len(simple2_partitions)} group(s)")
            for idx, part in enumerate(simple2_partitions):
                ccs = part.get("ccs", [])
                inst_ids = part.get("inst_ids", [])
                # print(f"  -> Partition {idx}: CC count={len(ccs)}, inst_count={len(inst_ids)}")
                # print(f"     CCs: {ccs}")
                # print("     Instructions:")
                split_name = f'split_kernel0_{idx}'
                used_basis_set: Set[int] = set()
                other_inputs: Set[str] = set()
                global_outputs: Set[str] = set()
                ordered_outputs = {}
                for inst in part.get("instructions", []):
                    inst_idx = getattr(inst, "idx", "?")
                    lhs = getattr(inst, "lhs", "")
                    rhs = getattr(inst, "rhs", "")
                    # print(f"        [{inst_idx}] {lhs} = {rhs}")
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

                param_list: List[str] = []
                for b in sorted(used_basis_set):
                    param_list.append(f'uint32_t* basis{b}')
                for name in sorted(other_inputs):
                    param_list.append(f'uint32_t* {name}_buf')
                for name in sorted(global_outputs):
                    if name in other_inputs:
                        continue
                    param_list.append(f'uint32_t* {name}_buf')
                    
                param_list.append('uint32_t n')
                param_list.append('uint32_t kernel_idx')
                param_list.append('uint32_t W')
                
                split_body = self._emit_fused_kernel_prologue(split_name, param_list)
                
                # load all inputs
                declared_vars: Set[str] = set()
                for b in sorted(used_basis_set):
                    split_body.append(f'        uint32_t basis{b}_val = basis{b}[tid];')
                    declared_vars.add(f'basis{b}_val')
                
                split_body.append('')
                store_code_lines = []
                output_instr_map = {}
                for inst in part.get("instructions", []):
                    inst_idx = getattr(inst, "idx", "?")
                    lhs = getattr(inst, "lhs", "")
                    rhs = getattr(inst, "rhs", "")
                    stripped_rhs = self._strip_semicolon(rhs)
                    expr = self._translate_advance_in_expr(stripped_rhs)
                    output_instr_map[lhs] = rhs
                    needs_global_write = bool(lhs) and lhs in global_outputs
                    # split_body.append(f'        // [{inst_idx}] {lhs} = {rhs}')
                    expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_val', expr)
                    if lhs not in declared_vars:
                        split_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                        declared_vars.add(lhs)
                    else:
                        split_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')

                    if needs_global_write:
                        store_code_lines.append(f'        if ({lhs} > 0) {{')
                        store_code_lines.append(f'            {lhs}_buf[tid] = {lhs};')
                        store_code_lines.append(f'        }}')
                        # store_code_lines.append(f'        guarded_scatter_store({lhs}, {lhs}_buf, tid);')
                        
                for line in store_code_lines:
                    split_body.append(line)
            
                split_body.append('    }')
                split_body.append('}')
                warm_up = True if idx == 0 else False
                parts.append('\n'.join(split_body) + '\n')
                kernels_meta.append({
                    'name': split_name,
                    'inputs' : sorted(other_inputs),
                    'outputs': sorted(global_outputs),
                    'used_basis': sorted(used_basis_set),
                    'idx': 0,
                    'op': 'split',
                    'output_instr_map' : output_instr_map,
                    'ordered_outputs' : ordered_outputs,
                    'warm_up': warm_up,
                })
        '''

        for group_idx, instrs in enumerate(kernel_groups):
            fused_kname = f'fused_kernel_{group_idx}'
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
                # if group_idx == 8:
                #     print(f"[kernel define] adding MatchStar carry param for {ms}")
            # if group_idx == 8:
            #     print(f"[kernel define] {fused_kname} with params: {param_list}")
                
            # self.logger.info(
            #     f"[CUDACodeGen] {fused_kname} params={param_list}"
            # )
            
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
                    # Advance is emitted in the main instruction loop below.
                    continue
            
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
                
                elif self._is_advance(rhs):
                    # Advance handling (supports const source and arbitrary shift)
                    params_in_order = []
                    idents = self._collect_idents(stripped_rhs)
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
                    base_idx_expr = f'tid - {word_shift}'
                    fused_body.append(f'        // Advance by {adv_shift} bits for {lhs}: combine neighbor words')
                    fused_body.append(f'        int {lhs}_base_idx = {base_idx_expr};')
                    fused_body.append(f'        uint32_t {lhs} = 0;')
                    if src.isdigit():
                        const_val = int(src)
                        const_word = "0xFFFFFFFFu" if const_val == 1 else "0"
                        if bit_shift == 0:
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
                    else:
                        if bit_shift == 0:
                            fused_body.append(f'        if ({lhs}_base_idx >= 0) {{')
                            fused_body.append(f'            {lhs} = {src}_buf[{lhs}_base_idx];')
                            fused_body.append(f'        }}')
                        else:
                            fused_body.append(f'        if ({lhs}_base_idx >= 0) {{')
                            fused_body.append(f'            uint32_t src_low = {src}_buf[{lhs}_base_idx];')
                            fused_body.append(f'            {lhs} |= (src_low >> {carry_shift});')
                            fused_body.append(f'        }}')
                            fused_body.append(f'        int {lhs}_next_idx = {lhs}_base_idx + 1;')
                            fused_body.append(f'        if ({lhs}_next_idx >= 0) {{')
                            fused_body.append(f'            uint32_t src_high = {src}_buf[{lhs}_next_idx];')
                            fused_body.append(f'            {lhs} |= (src_high << {bit_shift});')
                            fused_body.append(f'        }}')
                    declared_vars.add(lhs)
                    if needs_global_write:
                        store_code_lines.append(f'        {lhs}_buf[tid] = {lhs};')
                        store_vars.append(lhs)
                        final_output = lhs
                else:
                    # Normal expression handling
                    expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_val', expr)
                    if lhs not in declared_vars:
                        fused_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                        declared_vars.add(lhs)
                    else:
                        fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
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
                    # if group_idx == 0:
                    #     print(line) 
                    # if 'CC__1_9_b_1f_21_7f' in line:
                    #     continue
                    # if count == 0:
                    #     fused_body.append(line)
                    #     break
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
        # if simple2_partitions is not None:
        #     result['simple2_partitions'] = simple2_partitions
        return result
        



    def _get_arg(self, args: Any, key: str, default: Any = None) -> Any:
        if isinstance(args, dict):
            return args.get(key, default)
        return getattr(args, key, default)

    def _append_max_n_estimate_csv(self, args: Any, estimated_count: int) -> None:
        total_mem = self.total_gpu_memory_bytes
        if total_mem is None or total_mem <= 0:
            return
        bytes_per_n = (8 + estimated_count) * 4
        if bytes_per_n <= 0:
            return
        max_n = int(total_mem // bytes_per_n)
        max_n_ratio_312500 = float(max_n) / 312500.0
        ir_path = str(self._get_arg(args, "ir", ""))
        app_name = self._get_arg(args, "app", "")
        if not app_name and ir_path:
            p = Path(ir_path)
            if p.parent and p.parent.name:
                app_name = p.parent.name
        out_csv = Path("logs") / "codegen_max_n_estimate.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not out_csv.exists() or out_csv.stat().st_size == 0
        with out_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(["app", "ir_path", "estimated_count", "max_n", "max_n_div_312500"])
            writer.writerow([app_name, ir_path, estimated_count, max_n, max_n_ratio_312500])
        self.logger.info(
            f"[CodeGen] max_n estimate dumped to {out_csv}: app={app_name}, ir={ir_path}, "
            f"estimated_count={estimated_count}, max_n={max_n}, max_n/312500={max_n_ratio_312500:.6f}"
        )


    def generate_fused_pybind_cpp(self, kernels_meta: List[Dict], N_parts: int, args: Dict, version: str,
                                  filename: str = f"{Path('build') / 'generated_fused_kernels.cu'}",
                                  split_first: bool = False, prefix: int = 3200000) -> str:
        """
        Generate the C++ source code for the pybind11 bindings for fused kernels.
        This function generates:
        - the header and kernel declarations
        - a function to launch all fused kernels sequentially
        - a Pybind11 module definition
        """
        cpp_parts = []

        # Header
        # cpp_parts.append("\n\n// bindings.cpp")
        # cpp_parts.append('#include <pybind11/pybind11.h>')
        # cpp_parts.append('#include <pybind11/numpy.h>')
        # cpp_parts.append('#include <iostream>')
        # cpp_parts.append('#include <fstream>')
        # cpp_parts.append('#include <bitset>')
        # cpp_parts.append('#include <vector>')
        # cpp_parts.append('#include <algorithm>')
        # cpp_parts.append('#include <iomanip> // 包含格式化控制符')
        # cpp_parts.append('namespace py = pybind11;\n')

        # cpp_parts.append("#if 1\n")
        for meta in kernels_meta:
            # Build the kernel signature based on kernel meta
            params = []
            idx = meta['idx']
            for b in meta.get('used_basis', []):
                params.append(f'uint32_t* basis{b}')
            for inp in meta.get('inputs', []):
                params.append(f'uint32_t* {inp}_buf')
            for outp in meta.get('outputs', []):
                params.append(f'uint32_t* {outp}_buf')
            for inputs in meta.get('matchstar_inputs', []):
                for name in inputs.keys():
                    if f"uint32_t* {name}_buf" not in params:
                        params.append(f'uint32_t* {name}_buf')

            for inp in meta.get('matchstar_dep_inputs', []):
                if f"uint32_t* {inp}_buf" not in params:
                    params.append(f'uint32_t* {inp}_buf')
            params.append('uint32_t n')
            params.append(f"uint32_t kernel_idx")  # for debug
            # if meta.get('matchstar_outputs', []):
            params.append('uint32_t W')
            for dep_name in meta.get('matchstar_dep_outputs', []):
                if f'GPState* {dep_name}' not in params:
                    params.append(f'GPState* {dep_name}')
                    # if meta['idx'] == 8:
                    #     print(f"[kernel decl] adding dependent MatchStar carry param for {dep_name}")
            for ms in meta.get('matchstar_outputs', []):
                if f"GPState* d_blk_carrys_{ms}" not in params:
                    params.append(f'GPState* d_blk_carrys_{ms}')
                    # if meta['idx'] == 8:
                    #     print(f"[kernel decl] adding MatchStar carry param for {ms}")

        #     cpp_parts.append(f"extern \"C\" __global__ void {meta['name']}(")
        #     for i in range(0, len(params), 5):
        #         chunk = params[i:i+5]
        #         line = "    " + ", ".join(chunk)
        #         if i + 5 < len(params):
        #             line += ","
        #         cpp_parts.append(line)
        #     cpp_parts.append(");")
        # cpp_parts.append("#endif\n")
        
        '''
        # CUDA error check macro
        cpp_parts.append("""
#define CHECK_CUDA_ERROR(call) { \\
    cudaError_t err = call; \\
    if (err != cudaSuccess) { \\
        std::cerr << "CUDA error in " << __FILE__ << " at line " << __LINE__ << ": " \\
                << cudaGetErrorString(err) << std::endl; \\
        exit(err); \\
    } \\
}

#define UP_DIV(n, a)    (n + a - 1) / a
#define ROUND_UP(n, a)  UP_DIV(n, a) * a

#define CHECK_LAST_CUDA_ERROR() { \\
    cudaError_t err = cudaGetLastError(); \\
    if (err != cudaSuccess) { \\
        std::cerr << "CUDA kernel launch error in " << __FILE__ << " at line " << __LINE__ << ": " \\
                << cudaGetErrorString(err) << std::endl; \\
        exit(err); \\
    } \\
}
    """)

        # GPU Timer struct
        cpp_parts.append("""
struct GPUTimer {
    cudaEvent_t start, stop;

    GPUTimer() {
        CHECK_CUDA_ERROR(cudaEventCreate(&start));
        CHECK_CUDA_ERROR(cudaEventCreate(&stop));
    }

    void start_timer() {
        CHECK_CUDA_ERROR(cudaEventRecord(start, 0));
    }

    void stop_timer() {
        CHECK_CUDA_ERROR(cudaEventRecord(stop, 0));
        CHECK_CUDA_ERROR(cudaEventSynchronize(stop));
    }

    float elapsed_time() {
        float milliseconds = 0;
        CHECK_CUDA_ERROR(cudaEventElapsedTime(&milliseconds, start, stop));
        return milliseconds;
    }
};
    """)
        
        '''
        
        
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
        
        # Preserve the host-provided n for reusable compiled modules.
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
        self._append_max_n_estimate_csv(args, estimated_count)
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
        cpp_parts.append("#endif")
        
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
            if op == "split":
                split_count += 1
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

        cpp_parts.append("    // Allocate a single contiguous buffer for all intermediate/output buffers")
        cpp_parts.append(f"    size_t total_buffers = {len(buffer_names)};")
        cpp_parts.append("    uint32_t* gpu_buf = nullptr;")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaMalloc((void**)&gpu_buf, total_buffers * n * sizeof(uint32_t)));")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaMemset(gpu_buf, 0, total_buffers * n * sizeof(uint32_t)));")
        cpp_parts.append("    memory_needed_GB += total_buffers * n * sizeof(uint32_t);")
        for i, name in enumerate(buffer_names):
            cpp_parts.append(f"    uint32_t* {name}_buf = gpu_buf + {i} * n;")
            intermediate_buffers.add(name)

        cpp_parts.append("#endif\n")

        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        # cpp_parts.append("    gpuTimer.start_timer();")
        matchstar_buffers = set()
        cudagraph_declared = False
        split_kernel_consumed = 0
        kernel_finish_generated = False
        kernel_consumed = 1
        cpp_parts.append("#if 1\n")
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            op = meta.get('op', '')
            if split_first:
                if idx == 0 and op == "fused":
                    continue  # skip first fused kernel launch
            else:
                if idx == 0 and op == "split":
                    continue  # skip split kernel launch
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
            if split_first and cudagraph_declared is False:
                cudagraph_declared = True
                cpp_parts.append(f"    const int kSplitKernelCount = {split_count};")
                cpp_parts.append("""
    cudaGraph_t graph;
    CHECK_CUDA_ERROR(cudaGraphCreate(&graph, 0));
    std::vector<std::unique_ptr<std::vector<void*>>> graph_arg_storage;
    graph_arg_storage.reserve(kSplitKernelCount + 1);

    auto make_args = [](std::initializer_list<void*> list) {
        return std::vector<void*>(list);
    };

    auto add_kernel_node = [&](auto func,
                               dim3 grid,
                               dim3 block,
                               std::vector<void*> args,
                               const std::vector<cudaGraphNode_t>& deps = {}) {
        graph_arg_storage.emplace_back(std::make_unique<std::vector<void*>>(std::move(args)));
        auto& stored_args = *graph_arg_storage.back();
        cudaKernelNodeParams params{};
        params.func = reinterpret_cast<void*>(func);
        params.gridDim = grid;
        params.blockDim = block;
        params.sharedMemBytes = 0;
        params.kernelParams = stored_args.data();
        params.extra = nullptr;
        cudaGraphNode_t node;
        CHECK_CUDA_ERROR(cudaGraphAddKernelNode(
            &node,
            graph,
            deps.empty() ? nullptr : deps.data(),
            deps.size(),
            &params));
        return node;
    };
    
    dim3 split_grid((n + block_size - 1) / block_size);
    dim3 split_block(block_size);
    uint32_t n_u32 = static_cast<uint32_t>(n);
    uint32_t split_kernel_idx = 0;
    std::vector<cudaGraphNode_t> split_nodes;
    split_nodes.reserve(kSplitKernelCount);
    
    cudaStream_t seq_stream;
    CHECK_CUDA_ERROR(cudaStreamCreateWithFlags(&seq_stream, cudaStreamNonBlocking));
    dim3 seq_grid = split_grid;
    dim3 seq_block = split_block;
    auto launch_seq_kernel = [&](auto kernel_func, auto&&... kernel_args) {
        kernel_func<<<seq_grid, seq_block, 0, seq_stream>>>(
            std::forward<decltype(kernel_args)>(kernel_args)...);
    };
    auto seq_scan = [&](GPState* buffer) {
        cub::DeviceScan::ExclusiveScan(
            d_temp_storage,
            temp_storage_bytes,
            buffer,
            buffer,
            carry_op,
            initial,
            N_parts,
            seq_stream);
    };
            """)
                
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
            # if idx == 6:
            #     print(f"[kernel call] {meta['name']} with params: {kernel_params}")
            
            if not split_first:
                if idx >= 0:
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
                    
                    # if idx == 2:
                    #     cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
                    #     cpp_parts.append("    std::vector<GPState> h_carrys(N_parts);")
                    #     cpp_parts.append("    CHECK_CUDA_ERROR(cudaMemcpy(h_carrys.data(), d_blk_carrys_unbounded17, N_parts * sizeof(GPState), cudaMemcpyDeviceToHost));")
                    #     cpp_parts.append('    std::ofstream carrys_out("fused_gpu_carrys.csv");')
                    #     cpp_parts.append("    for (size_t i = 0; i < N_parts; ++i) {")
                    #     cpp_parts.append("        carrys_out << h_carrys[i].G << \",\" << h_carrys[i].P << \"\\n\";")
                    #     cpp_parts.append("    }")
                    
                    for carry_buf in needs_scan_carrys:
                        cpp_parts.append(f"    // Scan carry for {carry_buf}")
                        cpp_parts.append(f"    cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, {carry_buf}, {carry_buf}, carry_op, initial, N_parts);")
                    cpp_parts.append("")
            else:
                # print(f"{op=}")
                if op == "split":
                    cpp_parts.append(f"    split_nodes.push_back(add_kernel_node({meta['name']}, split_grid, split_block, ")
                    cpp_parts.append("                  make_args({")
                    # every parameter need add a & before it, but literal constants must be mapped to vars
                    adjusted_params = []
                    for p in kernel_params:
                        stripped = p.strip()
                        if stripped.isdigit():
                            stripped = "split_kernel_idx"
                        adjusted_params.append(f"&{stripped}")
                    kernel_params = adjusted_params
                    for i in range(0, len(kernel_params), 5):
                        chunk = kernel_params[i:i+5]
                        line = ", ".join(chunk)
                        suffix = "," if i + 5 < len(kernel_params) else ""
                        cpp_parts.append(f"                      {line}{suffix}")
                    cpp_parts.append("                  })));")
                    split_kernel_consumed += 1
                    if split_kernel_consumed == split_count:
                        cpp_parts.append("")
                        cpp_parts.append("    cudaGraph_t seq_graph;")
                        cpp_parts.append("    CHECK_CUDA_ERROR(cudaStreamBeginCapture(seq_stream, cudaStreamCaptureModeGlobal));")
                        cpp_parts.append("")
                if op == "fused":
                    cpp_parts.append(f"    // Launch fused kernel {meta['name']} as part of CUDA Graph")
                    cpp_parts.append(f"    launch_seq_kernel({meta['name']}, ")
                    for i in range(0, len(kernel_params), 5):
                        chunk = kernel_params[i:i+5]
                        line = ", ".join(chunk)
                        suffix = "," if i + 5 < len(kernel_params) else ""
                        cpp_parts.append(f"        {line}{suffix}")
                    cpp_parts.append(f"    );")
                    for carry_buf in needs_scan_carrys:
                        cpp_parts.append(f"    // Scan carry for {carry_buf} as part of CUDA Graph")
                        cpp_parts.append(f"    seq_scan({carry_buf});")
                    cpp_parts.append("")
                    kernel_consumed += 1
                    if kernel_consumed == meta.get('kernel_groups', 1):
                        kernel_finish_generated = True
                # print(f"{meta['name']=}, {meta.get('kernel_groups', 1)=}, {kernel_finish_generated=}")
                if kernel_finish_generated and split_kernel_consumed == split_count:
                    # print(f"{meta['name']=}, generating CUDA Graph launch code")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaStreamEndCapture(seq_stream, &seq_graph));")
                    cpp_parts.append(f"    cudaGraphNode_t seq_child_node;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaGraphAddChildGraphNode(")
                    cpp_parts.append(f"        &seq_child_node,")
                    cpp_parts.append(f"        graph,")
                    cpp_parts.append(f"        split_nodes.data(),")
                    cpp_parts.append(f"        split_nodes.size(),")
                    cpp_parts.append(f"        seq_graph));")
                    cpp_parts.append(f"")
                    cpp_parts.append(f"    cudaGraphExec_t graphExec;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));")
                    cpp_parts.append(f"    gpuTimer.start_timer();")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaGraphLaunch(graphExec, seq_stream));")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaStreamSynchronize(seq_stream));")
                    break  # only generate once
        # '''
            # print(f"fused kernel {meta['idx']} outputs:", end=' ')
            for ordered_outp in meta.get('ordered_outputs', {}).keys():
                outp = f"{ordered_outp}_buf"
                last_output1 = outp
            # print()
            last_output1 = "unbounded2_buf"  # For debugging, set to a known output
            # print(f"last output set to: {last_output1}")
            # if idx == 8:
            #     cpp_parts.append("    {")
            #     cpp_parts.append(f"        std::vector<uint32_t> h_{last_output1}(n);")
            #     cpp_parts.append(f'        CHECK_CUDA_ERROR(cudaMemcpy(h_{last_output1}.data(), {last_output1}, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));')
            #     cpp_parts.append('        int match_count = 0;')
            #     cpp_parts.append('        std::vector<uint32_t> nonzero_indices;')
            #     cpp_parts.append(f'        for (int i = 0; i < n; ++i) {{')
            #     cpp_parts.append(f'            if (h_{last_output1}[i] != 0) {{')
            #     cpp_parts.append(f'                match_count += __builtin_popcount(h_{last_output1}[i]);')
            #     cpp_parts.append(f'                for (int bit = 0; bit < 32; ++bit) {{')
            #     cpp_parts.append(f'                    if ((h_{last_output1}[i] >> (31 - bit)) & 0x1) {{')
            #     cpp_parts.append(f'                        nonzero_indices.push_back((i * 32 + (31 - bit)));')
            #     cpp_parts.append(f'                    }}')
            #     cpp_parts.append(f'                }}')
            #     cpp_parts.append(f'            }}')
            #     cpp_parts.append(f'        }}')
            #     cpp_parts.append(f'        std::cout << "Total matches in (group {idx}) {last_output1} (fused GPU): " << match_count << std::endl;')
            #     cpp_parts.append(f'        std::cout << "Indices of non-zero bits in (group {idx}) output (fused GPU): ";')
            #     cpp_parts.append('        for (int i = 0; i < nonzero_indices.size(); ++i) {')
            #     cpp_parts.append('            uint32_t idx = nonzero_indices[i];')
            #     cpp_parts.append('            if (i < 10) std::cout << idx << " ";')
            #     cpp_parts.append('        }')
            #     cpp_parts.append('        std::cout << std::endl;')
            #     cpp_parts.append("    }")
            
        cpp_parts.append("#endif\n")
        cpp_parts.append("    gpuTimer.stop_timer();")
        cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
        cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time();")
        cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
        cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
        cpp_parts.append("    std::cout << \"Throughput: \" << throughput << \" GB/s\" << std::endl;")
        
        if split_first:
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaStreamDestroy(seq_stream));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphExecDestroy(graphExec));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphDestroy(graph));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphDestroy(seq_graph));")
        
        # last_output = "unbounded2_buf"
        cpp_parts.append("""
    // Copy final output back to host for the last kernel's output to debug
    //std::vector<GPState> h_carrys(N_parts);
    //CHECK_CUDA_ERROR(cudaMemcpy(h_carrys.data(), d_blk_carrys_unbounded2, N_parts * sizeof(GPState), cudaMemcpyDeviceToHost));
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
        # for ms in matchstar_buffers:
        #     cpp_parts.append(f"    if ({ms} != nullptr) {{")
        #     cpp_parts.append(f"        CHECK_CUDA_ERROR(cudaFree({ms}));")
        #     cpp_parts.append("    }")
        cpp_parts.append("    if (d_blk_carrys_buf != nullptr) {")
        cpp_parts.append("        CHECK_CUDA_ERROR(cudaFree(d_blk_carrys_buf));")
        cpp_parts.append("    }")
        cpp_parts.append("    if (gpu_buf != nullptr) {")
        cpp_parts.append("        CHECK_CUDA_ERROR(cudaFree(gpu_buf));")
        cpp_parts.append("    }")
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
            
        # return "\n".join(cpp_parts)
        return host_func_name

    

    def generate_pybind_cpp(self, kernels_meta: List[Dict], 
                            N_parts: int, args: Dict, version: str
                            ) -> int:
        """
        Generate the C++ source code for the pybind11 bindings.
        This function generates:
        - the header and kernel declarations
        - a function to launch all kernels sequentially
        - a Pybind11 module definition
        """
        cpp_parts = []

        # print(f"GPU Total Memory: {self.total_gpu_memory_bytes / (1024**3):.2f} GB")

        # Header
        cpp_parts.append("\n\n// bindings.cpp")
        cpp_parts.append('#include <pybind11/pybind11.h>')
        cpp_parts.append('#include <pybind11/numpy.h>')
        cpp_parts.append('#include <iostream>')
        cpp_parts.append('#include <fstream>')
        cpp_parts.append('#include <bitset>')
        cpp_parts.append('#include <vector>')
        cpp_parts.append('#include <algorithm>')
        cpp_parts.append('#include <iomanip> // 包含格式化控制符')
        cpp_parts.append('namespace py = pybind11;\n')

        # CUDA error check macro
        cpp_parts.append("""
#define CHECK_CUDA_ERROR(call) { \\
    cudaError_t err = call; \\
    if (err != cudaSuccess) { \\
        std::cerr << "CUDA error in " << __FILE__ << " at line " << __LINE__ << ": " \\
                << cudaGetErrorString(err) << std::endl; \\
        exit(err); \\
    } \\
}

#define UP_DIV(n, a)    (n + a - 1) / a
#define ROUND_UP(n, a)  UP_DIV(n, a) * a

#define CHECK_LAST_CUDA_ERROR() { \\
    cudaError_t err = cudaGetLastError(); \\
    if (err != cudaSuccess) { \\
        std::cerr << "CUDA kernel launch error in " << __FILE__ << " at line " << __LINE__ << ": " \\
                << cudaGetErrorString(err) << std::endl; \\
        exit(err); \\
    } \\
}
    """)

        # GPU Timer struct
        cpp_parts.append("""
struct GPUTimer {
    cudaEvent_t start, stop;

    GPUTimer() {
        CHECK_CUDA_ERROR(cudaEventCreate(&start));
        CHECK_CUDA_ERROR(cudaEventCreate(&stop));
    }

    void start_timer() {
        CHECK_CUDA_ERROR(cudaEventRecord(start, 0));
    }

    void stop_timer() {
        CHECK_CUDA_ERROR(cudaEventRecord(stop, 0));
        CHECK_CUDA_ERROR(cudaEventSynchronize(stop));
    }

    float elapsed_time() {
        float milliseconds = 0;
        CHECK_CUDA_ERROR(cudaEventElapsedTime(&milliseconds, start, stop));
        return milliseconds;
    }
};
    """)
        cpp_parts.append("#if 1\n")
        # Kernel extern declarations (no block_size)
        for meta in kernels_meta:
            # Build the kernel signature based on kernel meta
            params = []
            for b in meta.get('basis', []):
                params.append(f'uint32_t* basis{b}')
            for inp in meta.get('inputs', []):
                params.append(f'uint32_t* {inp}_buf')
            params.append(f'uint32_t* {meta["output"]}_buf')
            # params.append('size_t n')
            params.append('uint32_t n')
            params.append(f"uint32_t kernel_idx")  # for debug
            name = meta['name']
            others = meta.get('others', [])
            if len(others) == 1:
                params.append(f'uint32_t {others[0]}')
            if len(others) == 2:
                params.append(f'uint32_t {others[0]}')
                params.append(f'GPState* {others[1]}')

            # Append the function declaration (kernel signature)
            cpp_parts.append(f"extern \"C\" __global__ void {meta['name']}(" + ', '.join(params) + ");")

        cpp_parts.append("#endif\n")
        # Kernel launch function that dynamically handles basis, n, and block_size
        # cpp_parts.append('void launch_kernels(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {')
        cpp_parts.append('py::tuple launch_kernels(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, size_t length, int block_size, int N_parts) {')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        cpp_parts.append(f"    std::cout << \"Launching {version} kernels with n=\" << length << \", block_size=\" << block_size << std::endl;")
        
        # cpp_parts.append(f"    std::vector<uint32_t> out_each_step({len(kernels_meta)}, 0);")
        intermediate_buffers = set()
        # Generate CUDA allocation and kernel launches for each kernel
        last_output = None
        for meta in kernels_meta:
            outname = f"{meta['output']}_buf"
            kernel_params = []
            # Kernel parameters: basis0, basis1,... basis7 and inputs
            for b in meta.get('basis', []):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                kernel_params.append(f"{inp}_buf")
                if inp not in intermediate_buffers:
                    # Allocate intermediate buffer for this input
                    intermediate_buffers.add(inp)
        # print(f"Total buffers needed: {(len(intermediate_buffers) + 8)}")
        # print(f"Total buffers memory needed: {(len(intermediate_buffers) + 8) * self.n * 4 / (1024**3):.2f} GB")
        # max_length = self.compute_max_length_allowed(
        #     total_gpu_memory_gb=self.total_gpu_memory_bytes / (1024**3),
        #     total_buffer_nums=(len(intermediate_buffers) + 8)
        # )
        # print(f"Max length allowed: {max_length}")
        
        # Allocate memory for basis0~7 arrays and intermediate buffers
        cpp_parts.append("""
    uint32_t* basis[8] = {nullptr};
    // Allocate memory for basis0~basis7
    for (int i = 0; i < 8; ++i) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&basis[i], n * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(basis[i], basis_host_ptr + i * length, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
        """)
        # cpp_parts.append(f"    for (int i = 0; i < 8; ++i) {{")
        # cpp_parts.append(f"        std::cout << std::bitset<32>(basis_host_ptr[i]) << std::endl;")
        # cpp_parts.append(f"    }}")
        # cpp_parts.append(f"    std::cout << \"----\" << std::endl;")
        # cpp_parts.append(f"    for (int i = 0; i < 8; ++i) {{")
        # cpp_parts.append(f"        std::cout << std::bitset<32>(basis_host_ptr[n + i]) << std::endl;")
        # cpp_parts.append(f"    }}")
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
        
        cpp_parts.append("    // Initialize GPU timer")
        cpp_parts.append("    GPUTimer gpuTimer;")
        
        if args.use_cudagraph:
            cpp_parts.append("    cudaGraph_t graph;")
            cpp_parts.append("    cudaGraphExec_t graphExec;")
            cpp_parts.append("    cudaStream_t stream;")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaStreamCreate(&stream));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));")
        else:
            cpp_parts.append("    gpuTimer.start_timer();")
            
        intermediate_buffers = set()
        # Generate CUDA allocation and kernel launches for each kernel
        last_output = None
        for meta in kernels_meta:
            outname = f"{meta['output']}_buf"
            kernel_params = []
            idx = meta['idx']
            # Kernel parameters: basis0, basis1,... basis7 and inputs
            for b in meta.get('basis', []):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                kernel_params.append(f"{inp}_buf")
                if inp not in intermediate_buffers:
                    # Allocate intermediate buffer for this input
                    cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                    if args.use_cudagraph:
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMallocAsync((void**)&{inp}_buf, n * sizeof(uint32_t), stream));")
                    else:
                        cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                    # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({inp}_buf, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(inp)
                    cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
                    # cpp_parts.append(f"    std::cout << \"kernel \" << {idx} << \"allocated \" << memory_needed_GB / (1024.0 * 1024.0 * 1024.0) << \" GB so far.\" << std::endl;")
            kernel_params.append(f"{outname}")
            last_output = outname
            kernel_params.append(f"n")
            kernel_params.append(f"{meta['idx']}")  # for debug
            others = meta.get('others', [])
            if len(others) == 1:
                kernel_params.append(f"{others[0]}")  # e.g. W
            if len(others) == 2:
                kernel_params.append(f"{others[0]}")  # e.g. W
                kernel_params.append(f"{others[1]}")  # e.g. carrys

            # Allocate output buffer if not already allocated
            if meta['output'] not in intermediate_buffers:
                cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                if args.use_cudagraph:
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMallocAsync((void**)&{outname}, n * sizeof(uint32_t), stream));")
                else:
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                intermediate_buffers.add(meta['output'])
                cpp_parts.append(f"    memory_needed_GB += n * sizeof(uint32_t);")
                # cpp_parts.append(f"    std::cout << \"kernel \" << {idx} << \" allocated \" << memory_needed_GB / (1024.0 * 1024.0 * 1024.0) << \" GB so far.\" << std::endl;")
            # Kernel launch call with block_size handling
            cpp_parts.append(f"    // Launch kernel {meta['name']}")
            if args.use_cudagraph:
                cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size, 0, stream>>>({', '.join(kernel_params)});")
            else:
                cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>({', '.join(kernel_params)});")
            cpp_parts.append("")
            # cpp_parts.append("    std::cout << \"Executed kernel: " + meta['name'] + "\" << std::endl;")
            
            if "block_MatchStar" in meta['name']:
                # add device scan for block MatchStar kernel
                # cpp_parts.append(f"    cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, d_blk_carrys, d_blk_carrys, carry_op, initial, N_parts);")
                # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc(&d_temp_storage, temp_storage_bytes));")
                
                # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset(d_temp_storage, 0, temp_storage_bytes));")
                if args.use_cudagraph:
                    cpp_parts.append(f"    cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, d_blk_carrys, d_blk_carrys, carry_op, initial, N_parts, stream);")
                else:
                    cpp_parts.append(f"    cub::DeviceScan::ExclusiveScan(d_temp_storage, temp_storage_bytes, d_blk_carrys, d_blk_carrys, carry_op, initial, N_parts);")
                cpp_parts.append("")
                
            # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaDeviceSynchronize());  // Ensure kernel completes")
            # if "block_MatchStar" not in meta['name']:
            #     cpp_parts.append(f"    std::vector<uint32_t> output_{meta['idx']}(n);")
            #     cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemcpy(output_{meta['idx']}.data(), {outname}, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));")
            #     cpp_parts.append(f"    std::ofstream out_{meta['idx']}(\"kernel_{meta['idx']}_output.csv\");")
            #     cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
            #     cpp_parts.append(f"        out_{meta['idx']} << std::hex << std::setfill('0') << std::setw(8) << output_{meta['idx']}[i] << \"\\n\";")
            #     # cpp_parts.append(f"        if ({meta['idx']} == 151 && i == 32) {{")
            #     # cpp_parts.append(f"            std::cout << \"Debug kernel 151 output at index 32: \" << std::hex << std::setfill('0') << std::setw(8) << output_{meta['idx']}[i] << std::endl << std::dec;")
            #     # cpp_parts.append("        }")
            #     cpp_parts.append("    }")
            #     cpp_parts.append(f"    out_{meta['idx']}.close();")

        if args.use_cudagraph:
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaStreamEndCapture(stream, &graph));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
            cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
            cpp_parts.append("    std::cout << \"CUDA Graph captured.\" << std::endl;")
            
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaEventRecord(gpuTimer.start, stream));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphLaunch(graphExec, stream));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaEventRecord(gpuTimer.stop, stream));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaEventSynchronize(gpuTimer.stop));")
            cpp_parts.append("    float elapsedTime;")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaEventElapsedTime(&elapsedTime, gpuTimer.start, gpuTimer.stop));")
            cpp_parts.append("    std::cout << \"CUDA Graph execution time: \" << elapsedTime << \" ms\" << std::endl;")
            cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
            cpp_parts.append("    std::cout << \"Throughput (CUDA Graph): \" << throughput << \" GB/s\" << std::endl;")
            
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphDestroy(graph));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaGraphExecDestroy(graphExec));")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaStreamDestroy(stream));")
        else:
            cpp_parts.append("    gpuTimer.stop_timer();")
            cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
            cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time();")
            cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
            cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
            cpp_parts.append("    std::cout << \"Throughput: \" << throughput << \" GB/s\" << std::endl;")
            
    #     cpp_parts.append("""
    # // Stop GPU timer and print elapsed time
    # gpuTimer.stop_timer();
    # CHECK_LAST_CUDA_ERROR();
    
    # std::cout << "Kernel execution time: " << gpuTimer.elapsed_time() << " ms" << std::endl;
    # float throughput = (n * 32 / (gpuTimer.elapsed_time() / 1000.0f)) / 1e9; // GB/s
    # std::cout << "Throughput: " << throughput << " GB/s" << std::endl;
    # """)
        
        cpp_parts.append("""
    // Copy final output back to host for the last kernel's output to debug
    std::vector<uint32_t> final_output(n);
    CHECK_CUDA_ERROR(cudaMemcpy(final_output.data(), """ + last_output + """, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    
    int match_count = 0;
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
    std::cout << "Total matches in final output (GPU): " << match_count << std::endl;
    std::cout << "Indices of non-zero bits in final output (GPU): ";
    for (int i = 0; i < nonzero_indices.size(); ++i) {
        uint32_t idx = nonzero_indices[i];
        if (i < 10) std::cout << idx << " ";
    }
    std::cout << std::endl;
    
    //std::ofstream outfile("final_output_cpp.csv");
    //for (int i = 0; i < n; ++i) {
    //    outfile << final_output[i] << "\\n";
    //}
    //outfile.close();
    """)
        
        cpp_parts.append(f"\n#if 1")
        cpp_parts.append("    CHECK_CUDA_ERROR(cudaFree(d_temp_storage));")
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
    return py::make_tuple(py::array_t<uint32_t>(final_output.size(), final_output.data()), throughput, memory_needed_GB, elapsedTime / 1000.0);
}
    """)
        
        cpp_code = "\n".join(cpp_parts)
        with open(f"{Path('build') / 'generated_kernels.cu'}", "a") as f:
            f.write(cpp_code)
            
        self.generate_pybind_cpu(kernels_meta, f"{Path('build') / 'generated_kernels.cu'}")
        
        return len(intermediate_buffers) + 8  # total buffers used including basis0~7
    
        
    def generate_pybind_cpu(self, kernels_meta: List[Dict], file_name: str) -> str:
        cpp_parts = []
        cpp_parts.append("\n")
        # Kernel launch function that dynamically handles basis, n, and block_size
        cpp_parts.append('py::array_t<uint32_t> run_cpu_bitstreams(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, int n) {')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        cpp_parts.append("""
    // uint32_t* basis0 = new uint32_t[n];
    // uint32_t* basis1 = new uint32_t[n];
    // uint32_t* basis2 = new uint32_t[n];
    // uint32_t* basis3 = new uint32_t[n];
    // uint32_t* basis4 = new uint32_t[n];
    // uint32_t* basis5 = new uint32_t[n];
    // uint32_t* basis6 = new uint32_t[n];
    // uint32_t* basis7 = new uint32_t[n];
    uint32_t* basis0 = basis_host_ptr;
    uint32_t* basis1 = basis_host_ptr + n;
    uint32_t* basis2 = basis_host_ptr + 2 * n;
    uint32_t* basis3 = basis_host_ptr + 3 * n;
    uint32_t* basis4 = basis_host_ptr + 4 * n;
    uint32_t* basis5 = basis_host_ptr + 5 * n;
    uint32_t* basis6 = basis_host_ptr + 6 * n;
    uint32_t* basis7 = basis_host_ptr + 7 * n;
    """)
        intermediate_var = set()
        for meta in kernels_meta:
            name = meta['name']
            if "global_MatchStar" not in name:
                inputs = meta.get('inputs', [])
                for inp in inputs:
                    if inp not in intermediate_var:
                        # cpp_parts.append(f'    std::vector<uint32_t> {inp}(n, 0);')
                        cpp_parts.append(f'    uint32_t* {inp} = new uint32_t[n];')
                        cpp_parts.append(f'    memset({inp}, 0x0, n * sizeof(uint32_t));')
                        intermediate_var.add(inp)
                output = meta['output']
                if output not in intermediate_var:
                    # cpp_parts.append(f'    std::vector<uint32_t> {output}(n, 0);')
                    cpp_parts.append(f'    uint32_t* {output} = new uint32_t[n];')
                    cpp_parts.append(f'    memset({output}, 0x0, n * sizeof(uint32_t));')
                    intermediate_var.add(output)
        
        cpp_parts.append(f"    uint32_t advance_carry = 0;")
        cpp_parts.append(f"    uint32_t matchstar_carry = 0;")
        cpp_parts.append(f"    bool is_equal = true;")
        cpp_parts.append(f"    std::vector<uint32_t> out_each_step({len(kernels_meta)}, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> test(n, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> accu(n, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> test_next(n, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> accu_next(n, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> s1(n, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> s2(n, 0);")
        cpp_parts.append(f"    std::vector<uint32_t> s3(n, 0);")
        cpp_parts.append(f"    auto is_all_zero = [&test]() -> bool {{")
        cpp_parts.append(f"        return std::all_of(test.begin(), test.end(), [](uint32_t val) {{ return val == 0; }});")
        cpp_parts.append(f"    }};")
        cpp_parts.append(f"    std::ofstream debug(\"scripts/instruction_output_cpp.csv\");")
        # cpp_parts.append(f"    for (int i = 0; i < 32; ++i) {{")
        # cpp_parts.append(f"        uint32_t bit_val = (basis3[0] >> (31 - i)) & 0x1;")
        # cpp_parts.append(f"        std::cout << bit_val;")
        # cpp_parts.append("    }")
        # cpp_parts.append("    std::cout << std::endl;")
        cc_bs_set = set()
        cpp_parts.append("    std::vector<uint32_t*> cc_bs_list;")
        cpp_parts.append("    std::ofstream out_nnz(\"logs/cc_nonzero_bits.csv\");")
        cpp_parts.append("    int nonzero_count = 0;")
        for meta in kernels_meta:
            op = meta.get('op', '')
            idx = meta['idx']
            output = meta['output']
            params = meta.get('params_in_order', [])
            if op == '~':
                cpp_parts.append(f'    // instruction {idx}: NOT operation')
                # inputs = meta.get('inputs', [])
                # basis = meta.get('basis', [])
                output = meta['output']
                params = meta.get('params_in_order', [])
                cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                cpp_parts.append(f'        {output}[i] = ~{params[0]}[i];')
                # cpp_parts.append(f'        if ({output}[i])  out_each_step[{idx}] += __builtin_popcount({output}[i]);')
                cpp_parts.append('    }')
                # cpp_parts.append(f'    std::cout << "instruction {idx} done." << std::endl;')
                cpp_parts.append('')
                # cpp_parts.append(f"    std::ofstream out1_{idx}(\"instruction_{idx}_output.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out1_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out1_{idx}.close();")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        if ({output}[i] != 0) {{")
                # cpp_parts.append(f"            for (int bit = 0; bit < 32; ++bit) {{")
                # cpp_parts.append(f"                uint32_t bit_val = ({output}[i] >> (31 - bit)) & 0x1;")
                # # cpp_parts.append(f"                std::cout << bit_val << \" \";")
                # cpp_parts.append(f"                if (bit_val) {{")
                # cpp_parts.append(f"                    debug << (i * 32 + (31 - bit)) << \" \";")
                # # cpp_parts.append(f"                if ({idx} == 0) std::cout << i * 32 + bit << \" \";")
                # cpp_parts.append("                }")
                # cpp_parts.append("            }")
                # cpp_parts.append("        }")
                # cpp_parts.append("    }")
                # cpp_parts.append("    debug << std::endl;")
                cpp_parts.append("")
            elif op == '&':
                cpp_parts.append(f'    // instruction {idx}: AND operation')
                # inputs = meta.get('inputs', [])
                params = meta.get('params_in_order', [])
                output = meta['output']
                cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                # cpp_parts.append(f'        {output}_buf[i] = {inputs[0]}_buf[i] & {inputs[1]}_buf[i];')
                cpp_parts.append(f'        {output}[i] = {params[0]}[i] & {params[1]}[i];')
                # cpp_parts.append(f'        if ({output}[i])  out_each_step[{idx}] += __builtin_popcount({output}[i]);')
                cpp_parts.append('    }')
                # cpp_parts.append(f'    std::cout << "instruction {idx} done." << std::endl;')
                cpp_parts.append('')
                # cpp_parts.append(f"    std::ofstream out1_{idx}(\"instruction_{idx}_output.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out1_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out1_{idx}.close();")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        if ({output}[i] != 0) {{")
                # cpp_parts.append(f"            for (int bit = 0; bit < 32; ++bit) {{")
                # cpp_parts.append(f"                if (({output}[i] >> (31 - bit)) & 0x1) {{")
                # cpp_parts.append(f"                    debug << (i * 32 + (31 - bit)) << \" \";")
                # cpp_parts.append("                }")
                # cpp_parts.append("            }")
                # cpp_parts.append("        }")
                # cpp_parts.append("    }")
                # cpp_parts.append("    debug << std::endl;")
                cpp_parts.append("")
            elif op == '|':
                cpp_parts.append(f'    // instruction {idx}: OR operation')
                # inputs = meta.get('inputs', [])
                params = meta.get('params_in_order', [])
                output = meta['output']
                cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                # cpp_parts.append(f'        {output}_buf[i] = {inputs[0]}_buf[i] | {inputs[1]}_buf[i];')
                cpp_parts.append(f'        {output}[i] = {params[0]}[i] | {params[1]}[i];')
                # cpp_parts.append(f'        if ({output}[i])  out_each_step[{idx}] += __builtin_popcount({output}[i]);')
                # cpp_parts.append(f"        if ({idx} == 151 && i == 32) {{")
                # cpp_parts.append(f"            std::cout << \"Debug: instruction {idx}, output[32] = \" << std::hex << std::setfill('0') << std::setw(8) << {output}[32] << std::endl << std::dec;")
                # cpp_parts.append("             std::cout << \"  operand1 = \" << std::hex << std::setfill('0') << std::setw(8) << " + params[0] + "[32] << std::endl << std::dec;")
                # cpp_parts.append("             std::cout << \"  operand2 = \" << std::hex << std::setfill('0') << std::setw(8) << " + params[1] + "[32] << std::endl << std::dec;")
                # cpp_parts.append("        }")
                cpp_parts.append('    }')
                # cpp_parts.append(f'    std::cout << "instruction {idx} done." << std::endl;')
                cpp_parts.append('')
                # cpp_parts.append(f"    std::ofstream out1_{idx}(\"instruction_{idx}_output.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out1_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out1_{idx}.close();")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        if ({output}[i] != 0) {{")
                # cpp_parts.append(f"            for (int bit = 0; bit < 32; ++bit) {{")
                # cpp_parts.append(f"                if (({output}[i] >> (31 - bit)) & 0x1) {{")
                # cpp_parts.append(f"                    debug << (i * 32 + (31 - bit)) << \" \";")
                # cpp_parts.append("                }")
                # cpp_parts.append("            }")
                # cpp_parts.append("        }")
                # cpp_parts.append("    }")
                # cpp_parts.append("    debug << std::endl;")
                cpp_parts.append("")
            elif op == '?':
                cpp_parts.append(f'    // instruction {idx}: Select (?:) operation')
                # inputs = meta.get('inputs', [])
                params = meta.get('params_in_order', [])
                output = meta['output']
                cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                # cpp_parts.append(f'        {output}_buf[i] = {inputs[0]}_buf[i] ? {inputs[1]}_buf[i] : {inputs[2]}_buf[i];')
                cpp_parts.append(f'        {output}[i] = {params[0]}[i] ? {params[1]}[i] : {params[2]}[i];')
                # cpp_parts.append(f'        if ({output}[i])  out_each_step[{idx}] += __builtin_popcount({output}[i]);')
                cpp_parts.append('    }')
                # cpp_parts.append(f'    std::cout << "instruction {idx} done." << std::endl;')
                cpp_parts.append('')
                # cpp_parts.append(f"    std::ofstream out1_{idx}(\"instruction_{idx}_output.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out1_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out1_{idx}.close();")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        if ({output}[i] != 0) {{")
                # cpp_parts.append(f"            for (int bit = 0; bit < 32; ++bit) {{")
                # cpp_parts.append(f"                if (({output}[i] >> (31 - bit)) & 0x1) {{")
                # cpp_parts.append(f"                    debug << (i * 32 + (31 - bit)) << \" \";")
                # cpp_parts.append("                }")
                # cpp_parts.append("            }")
                # cpp_parts.append("        }")
                # cpp_parts.append("    }")
                # cpp_parts.append("    debug << std::endl;")
                cpp_parts.append("")
            elif op == '>>':
                cpp_parts.append(f'    // instruction {idx}: RIGHT SHIFT operation')
                params = meta.get('params_in_order', [])
                output = meta['output']
                cpp_parts.append(f"    advance_carry = 0;")
                cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                # cpp_parts.append(f'    for (int i = n-1; i >= 0; --i) {{')
                
                # cpp_parts.append(f'        {output}[i] = ({params[0]}[i] >> 1);')
                # cpp_parts.append(f'        {output}[i] |= (advance_carry << 31);')
                # cpp_parts.append(f'        advance_carry = ({params[0]}[i] & 0x1);')
                # reverse
                cpp_parts.append(f'        {output}[i] = ({params[0]}[i] << 1);')
                cpp_parts.append(f'        {output}[i] |= (advance_carry);')
                cpp_parts.append(f'        advance_carry = ({params[0]}[i] >> 31);')
                
                # cpp_parts.append(f'        if ({output}[i])  out_each_step[{idx}] += __builtin_popcount({output}[i]);')
                cpp_parts.append('    }')
                # cpp_parts.append(f'    std::cout << "instruction {idx} done." << std::endl;')
                cpp_parts.append('')
                # cpp_parts.append(f"    std::ofstream out1_{idx}(\"instruction_{idx}_output.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out1_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out1_{idx}.close();")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        if ({output}[i] != 0) {{")
                # cpp_parts.append(f"            for (int bit = 0; bit < 32; ++bit) {{")
                # cpp_parts.append(f"                if (({output}[i] >> (31 - bit)) & 0x1) {{")
                # cpp_parts.append(f"                    debug << (i * 32 + (31 - bit)) << \" \";")
                # cpp_parts.append("                }")
                # cpp_parts.append("            }")
                # cpp_parts.append("        }")
                # cpp_parts.append("    }")
                # cpp_parts.append("    debug << std::endl;")
                cpp_parts.append("")

            if 'global_MatchStar' in meta['name']:
                cpp_parts.append(f'    // instruction {idx}: MatchStar operation')
                inputs = meta.get('inputs', [])
                output = meta['output']
                # cpp_parts.append(f"    std::ofstream out_{idx}(\"matchstar_{idx}_input_0.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out_{idx} << std::hex << std::setfill('0') << std::setw(8) << {inputs[0]}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out_{idx}.close();")
                # cpp_parts.append(f"    out_{idx}.open(\"matchstar_{idx}_input_1.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out_{idx} << std::hex << std::setfill('0') << std::setw(8) << {inputs[1]}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out_{idx}.close();")
                cpp_parts.append(f"    matchstar_carry = 0;")
                cpp_parts.append(f"    std::vector<uint32_t> myout_{idx}(n, 0);")
                # '''
                cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                # cpp_parts.append(f'    for (int i = n-1; i >= 0; --i) {{')
                cpp_parts.append(f'        uint32_t M_word = {inputs[0]}[i];')
                cpp_parts.append(f'        uint32_t C_word = {inputs[1]}[i];')
                cpp_parts.append(f'        uint32_t T0 = M_word & C_word;')
                cpp_parts.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                
                cpp_parts.append(f'        uint32_t carry_mid = (T0_plus_C < T0) ? 1 : 0;')
                cpp_parts.append(f'        uint32_t T1 = T0_plus_C + matchstar_carry;')
                cpp_parts.append(f'        matchstar_carry = carry_mid | (T1 < T0_plus_C);')
                
                # cpp_parts.append(f'        uint32_t bubble = (T0_plus_C == 0xFFFFFFFF) ? (matchstar_carry & 1) : 0;')
                # cpp_parts.append(f'        uint32_t ta = (M_word >> 31);')
                # cpp_parts.append(f'        uint32_t tb = (C_word >> 31);')
                # cpp_parts.append(f'        uint32_t tp = (T0_plus_C >> 31);')
                # cpp_parts.append(f'        uint32_t tc = (ta & tb) | ((ta | tb) & (tp ^ 1));')
                
                # cpp_parts.append(f'        uint32_t T1 = T0_plus_C + matchstar_carry;')
                # cpp_parts.append(f'        matchstar_carry = tc | (bubble & 1);')
                
                cpp_parts.append(f'        uint32_t T2 = T1 ^ C_word;')
                cpp_parts.append(f'        uint32_t M2 = T2 | M_word;')
                cpp_parts.append(f'        {output}[i] = M2;')
                # cpp_parts.append(f'        myout_{idx}[i] = M2;')
                cpp_parts.append('    }')
                # cpp_parts.append(f"    out_{idx}.open(\"matchstar_{idx}_output_0.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # # cpp_parts.append(f"        out_{idx} << std::hex << std::setfill('0') << std::setw(8) << myout_{idx}[i] << \"\\n\";")
                # cpp_parts.append(f"        out_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out_{idx}.close();")
                # cpp_parts.append(f"    std::ofstream out1_{idx}(\"instruction_{idx}_output.csv\");")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        out1_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                # cpp_parts.append("    }")
                # cpp_parts.append(f"    out1_{idx}.close();")
                # cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                # cpp_parts.append(f"        if ({output}[i] != 0) {{")
                # cpp_parts.append(f"            for (int bit = 0; bit < 32; ++bit) {{")
                # cpp_parts.append(f"                if (({output}[i] >> (31 - bit)) & 0x1) {{")
                # cpp_parts.append(f"                    debug << (i * 32 + (31 - bit)) << \" \";")
                # cpp_parts.append("                }")
                # cpp_parts.append("            }")
                # cpp_parts.append("        }")
                # cpp_parts.append("    }")
                # cpp_parts.append("    debug << std::endl;")
                cpp_parts.append("")
                '''
                # cpp_parts.append(f'    std::cout << "MatchStar {idx} inputs:" << std::endl;')
                # cpp_parts.append(f'    for (int i = 0; i < n; ++i) {{')
                # # cpp_parts.append(f'        std::cout << std::hex << std::setfill(\'0\') << std::setw(8) << {inputs[0]}[i] << " ";')
                # cpp_parts.append(f'        std::cout << {inputs[0]}[i] << " ";')
                # cpp_parts.append(f'     }}')
                # cpp_parts.append(f'    std::cout << std::endl;')
                cpp_parts.append(f"    // Now implement the reference MatchStar algorithm")
                cpp_parts.append(f"    std::copy({inputs[0]}, {inputs[0]} + n, test.begin());")
                cpp_parts.append(f"    std::copy({inputs[0]}, {inputs[0]} + n, accu.begin());")
                cpp_parts.append(f"    while (!is_all_zero()) {{")
                cpp_parts.append(f"        for (int i = 0; i < n; ++i) {{")
                cpp_parts.append(f"            s1[i] = test[i] & {inputs[1]}[i];")
                cpp_parts.append(f"        }}")
                cpp_parts.append(f"        uint32_t carry = 0;")
                cpp_parts.append(f"        for (int i = 0; i < n; ++i) {{")
                cpp_parts.append(f"            s2[i] = s1[i] >> 1;")
                cpp_parts.append(f"            s2[i] |= (carry << 31);")
                cpp_parts.append(f"            carry = s1[i] & 0x1;")
                cpp_parts.append(f"        }}")
                cpp_parts.append(f"        for (int i = 0; i < n; ++i) {{")
                cpp_parts.append(f"            s3[i] = ~accu[i];")
                cpp_parts.append(f"        }}")
                cpp_parts.append(f"        for (int i = 0; i < n; ++i) {{")
                cpp_parts.append(f"            test_next[i] = s2[i] & s3[i];")
                cpp_parts.append(f"            accu_next[i] = accu[i] | s2[i];")
                cpp_parts.append(f"        }}")
                cpp_parts.append(f"        // swap test and test_next, accu and accu_next")
                cpp_parts.append(f"        std::swap(test, test_next);")
                cpp_parts.append(f"        std::swap(accu, accu_next);")
                cpp_parts.append(f"    }}")
                cpp_parts.append(f"    std::copy(accu.begin(), accu.begin() + n, {output});")
                cpp_parts.append(f"    out_{idx}.open(\"matchstar_{idx}_output_1.csv\");")
                cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
                cpp_parts.append(f"        out_{idx} << std::hex << std::setfill('0') << std::setw(8) << {output}[i] << \"\\n\";")
                cpp_parts.append("    }")
                cpp_parts.append(f"    out_{idx}.close();")
                
                # cpp_parts.append(f'    is_equal = std::equal(myout_{idx}.begin(), myout_{idx}.end(), {output});')
                # cpp_parts.append(f'    if (!is_equal) {{')
                # cpp_parts.append(f'        std::cout << "Mismatch found in MatchStar operation at instruction {idx}!" << std::endl;')
                # cpp_parts.append(f'        for (int i = 0; i < n; ++i) {{')
                # cpp_parts.append(f'            if (myout_{idx}[i] != {output}[i]) {{')
                # cpp_parts.append(f'                std::cout << "Index " << i << ": my=" << std::bitset<32>(myout_{idx}[i]) << ", bitgen=" << std::bitset<32>({output}[i]) << std::endl;')
                # cpp_parts.append(f'                break;')
                # cpp_parts.append(f'            }}')
                # cpp_parts.append(f'        }}')
                # cpp_parts.append(f'    }}')
                '''
                # cpp_parts.append(f'    std::cout << "instruction {idx} done." << std::endl;')
                cpp_parts.append('')
        
            if 'CC__' in output:
                cc_bs_set.add(output)
                cpp_parts.append(f"    cc_bs_list.push_back({output});")
            cpp_parts.append("    nonzero_count = 0;")
            cpp_parts.append(f"    for (int i = 0; i < n; ++i) {{")
            cpp_parts.append(f"        if ({output}[i] != 0) {{")
            cpp_parts.append(f"            nonzero_count += __builtin_popcount({output}[i]);")
            cpp_parts.append("        }")
            cpp_parts.append("    }")
            cpp_parts.append(f'    out_nnz << "{output}," << float(nonzero_count) / (n * 32) << "\\n";')
            cpp_parts.append("")
            
                
        cpp_parts.append('    std::ofstream cc_out("scripts/cc_bitstreams.csv");')
        cpp_parts.append('    for (int i = 0; i < n; ++i) {')
        cpp_parts.append('        for (int bit = 0; bit < 32; ++bit) {')
        cpp_parts.append('            for (int j = 0; j < cc_bs_list.size(); ++j) {')
        cpp_parts.append('                uint32_t cc_word = cc_bs_list[j][i];')
        cpp_parts.append('                uint32_t bit_val = (cc_word >> (31 - bit)) & 0x1;')
        cpp_parts.append('                cc_out << bit_val<<",";')
        cpp_parts.append('            }')
        cpp_parts.append('            cc_out << std::endl;')
        cpp_parts.append('        }')
        cpp_parts.append('    }')
        cpp_parts.append('    cc_out.close();')
        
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
        cpp_parts.append('    std::cout << "Indices of non-zero bits in final output (CPU): ";')
        cpp_parts.append('    for (int i = 0; i < nonzero_bit_indices.size(); ++i) {')
        cpp_parts.append('        int index = nonzero_bit_indices[i];')
        cpp_parts.append('        if (i < 10) std::cout << index << " ";')
        cpp_parts.append('    }')
        cpp_parts.append('    std::cout << std::endl;')
        
        # cpp_parts.append('    std::ofstream outfile_cpu("final_output_cpu.csv");')
        # cpp_parts.append(f'    for (size_t i = 0; i < {len(kernels_meta)}; ++i) {{')
        # cpp_parts.append('        outfile_cpu << out_each_step[i] << "\\n";')
        # cpp_parts.append('    }')
        # cpp_parts.append('    outfile_cpu.close();')
        cpp_parts.append(f'    return py::array_t<uint32_t>(n, {last_output});')
        cpp_parts.append('}\n')
        
        # cpp_parts.append(f'\nPYBIND11_MODULE({self.pybind_module_name}, m) {{')
        # cpp_parts.append('    m.doc() = "Pybind11 example for binding CUDA kernels";')
        # cpp_parts.append('    m.def("launch_kernels", &launch_kernels, "Launch CUDA kernels for gParBit");')
        # cpp_parts.append('    m.def("run_cpu_bitstreams", &run_cpu_bitstreams, "Run CPU bitstream processing for gParBit");')
        # cpp_parts.append('}\n')
        cpp_code = "\n".join(cpp_parts)
        # with open(f"{Path('build') / 'generated_kernels.cu'}", "a") as f:
        with open(file_name, "a") as f:
            f.write(cpp_code)
        if self.logger:
            self.logger.info(f"✅ CUDA bindings C++ code generated at build/generated_kernels.cu")
        
        cpp_parts = []
        cpp_parts.append("// bindings.cpp")
        cpp_parts.append('#include <pybind11/pybind11.h>')
        cpp_parts.append('#include <pybind11/numpy.h>')
        cpp_parts.append('#include <stdint.h>')
        cpp_parts.append('#include <iostream>')
        cpp_parts.append('namespace py = pybind11;\n\n')
        cpp_parts.append('extern \"C\" void launch_kernels(py::array_t<uint32_t> basis_host, size_t n, int block_size);\n')
        # Pybind11 module definition (this part binds the C++ functions to Python)
        cpp_parts.append(f'\nPYBIND11_MODULE({self.pybind_module_name}, m) {{')
        cpp_parts.append('    m.doc() = "Pybind11 example for binding CUDA kernels";')
        cpp_parts.append('    m.def("launch_kernels", &launch_kernels, "Launch CUDA kernels for gParBit");')
        cpp_parts.append('}\n')

        with open(f"{Path('build') / 'generated_pybind.cpp'}", "w") as f:
            f.write("\n".join(cpp_parts))
         
        return "\n".join(cpp_parts)


    def generate_pybind_epilogue(self, file_name: str, 
                                 module_name: str = "pybinded_kernels",
                                 args=None
                                ) -> str:
        """
        生成 pybind11 绑定代码的结尾部分.

        Returns:
            str: 包含 pybind11 模块定义的字符串.
        """
        
        cpp_parts = []
        cpp_parts.append(f'\nPYBIND11_MODULE({module_name}, m) {{')
        cpp_parts.append('    m.doc() = "Pybind11 example for binding CUDA kernels";')
        cpp_parts.append('    m.def("launch_kernels", &launch_kernels, "Launch CUDA kernels for OmniBit");')
        cpp_parts.append('    m.def("run_cpu_bitstreams", &run_cpu_bitstreams, "Run CPU bitstream processing for OmniBit");')
        cpp_parts.append('    m.def("run_fused_cpu_bitstreams", &run_fused_cpu_bitstreams, "Run CPU bitstream processing for OmniBit");')
        cpp_parts.append('    m.def("launch_fusion_all_kernels", &launch_fusion_all_kernels, "Launch fused all CUDA kernels for OmniBit");')
        cpp_parts.append('    m.def("launch_fused_cg_kernel", &launch_fused_cg_kernel, "Launch fused cooperative groups CUDA kernel for OmniBit");')
        if args and args.use_mem_reuse:
            cpp_parts.append('    m.def("launch_kernels_regreuse", &launch_kernels_regreuse, "Launch CUDA kernels with register reuse for OmniBit");')
        cpp_parts.append('}\n')
        cpp_code = "\n".join(cpp_parts)
        with open(file_name, "a") as f:
            f.write(cpp_code)

    def append_pybind_binding(
        self,
        func_name: str,
        is_first: bool = False,
        is_last: bool = False,
        module_name: str = "pybinded_kernels",
        file_name: str = f"{Path('build') / 'generated_kernels.cu'}",
        description: Optional[str] = None,
    ) -> None:
        """
        Append a single pybind11 binding line. The module prologue/epilogue is
        inserted based on module state or the is_first/is_last flags.
        """
        state_key = (str(file_name), module_name)
        state = self._pybind_module_state.setdefault(
            state_key, {"started": False, "closed": False}
        )
        if is_first:
            state["started"] = False
            state["closed"] = False
            # open(file_name, "w").close()  # Clear file contents

        cpp_parts: List[str] = []
        if not state["started"]:
            cpp_parts.append(f'\nPYBIND11_MODULE({module_name}, m) {{')
            cpp_parts.append('    m.doc() = "Pybind11 example for binding CUDA kernels";')
            state["started"] = True

        doc = description or self._pybind_doc_for_function(func_name)
        cpp_parts.append(f'    m.def("{func_name}", &{func_name}, "{doc}");\n')

        if is_last and not state["closed"]:
            cpp_parts.append('}\n')
            state["closed"] = True
        # print(cpp_parts)
        with open(file_name, "a") as f:
            f.write("\n".join(cpp_parts))

    @staticmethod
    def _pybind_doc_for_function(func_name: str) -> str:
        words = [w for w in func_name.split("_") if w]
        verb = "Bind"
        if words and words[0] == "launch":
            verb = "Launch"
            words = words[1:]
        elif words and words[0] == "run":
            verb = "Run"
            words = words[1:]
        replacements = {
            "cpu": "CPU",
            "gpu": "GPU",
            "cg": "cooperative groups",
        }
        words = [replacements.get(w, w) for w in words]
        rest = " ".join(words) if words else "function"
        return f"{verb} {rest} for OmniBit"



    def generate_fused_all_kernels(self, kernel_groups: List[List[object]], blocksize: int = 128,
                                   file_name: str = "build/generated_fused_kernels.cu", use_cg_sync=False) -> Dict:
        parts = []
        parts.append('#if 1')
        # Header
        parts.extend(pybind_includes_block())
        parts.append(header_includes_block(blocksize))
        parts.append(cuda_macro_block())
        parts.append(gpu_timer_struct())

        parts.append('#endif\n')
        
        parts.append('extern "C" {\n')
        kernels_meta = []
        
        for group_idx, instrs in enumerate(kernel_groups):
            # self._log_kernel_io_summary(group_idx, instrs)
            fused_kname = f'fused_all_kernels_{group_idx}'
            # print(f"{instrs=}, {fused_kname=}")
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
            
            param_list.append('uint32_t n')
            param_list.append('uint32_t kernel_idx')
            param_list.append('uint32_t W')
            
            def _emit_fused_kernel_prologue(name: str, params: List[str]) -> List[str]:
                sig = '__global__ void ' + name + '(\n'
                for i in range(0, len(params), 5):
                    chunk = params[i:i+5]
                    if i > 0:
                        sig += ', \n'
                    sig += '        ' + ', '.join(chunk)
                sig += '\n    ) '
                prologue = [
                    sig,
                    '{',
                    '    int blk_beg = W * blockIdx.x;',
                    '    int blk_end = W * (blockIdx.x + 1);',
                    '',
                    '    for (int tid = blk_beg + threadIdx.x; tid < blk_end; tid += blockDim.x) ',
                    # '    for (uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x; tid < n; tid += blockDim.x * gridDim.x) ',
                    '    {',
                ]
                return prologue
            fused_body = _emit_fused_kernel_prologue(fused_kname, param_list)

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
            fused_body.append(f'        uint32_t T0, T0_plus_C, T1, T2;\n')
            for inst in instrs:
                lhs = getattr(inst, "lhs", "")
                rhs = self._strip_semicolon(getattr(inst, "rhs", ""))
                stripped_rhs = self._strip_semicolon(rhs)
                expr = self._translate_advance_in_expr(stripped_rhs)
                needs_global_write = bool(lhs) and lhs in global_outputs
                io = getattr(inst, "kernel_io", None) or {}
                
                if self._is_matchstar(rhs):
                    # MatchStar handling
                    inputs = self._collect_idents(rhs)
                    inputs = [name for name in inputs if name not in ('pablo', 'MatchStar', 'Match', 'Advance')]
                    fused_body.append(f'        // MatchStar operation for {lhs}')
                    fused_body.append(f'        T0 = {inputs[0]} & {inputs[1]};')
                    fused_body.append(f'        T0_plus_C = T0 + {inputs[1]};')
                    fused_body.append(f'        T2 = T1 ^ {inputs[1]};')
                    fused_body.append(f'        uint32_t {lhs} = T2 | {inputs[0]};')
                else:
                # if self._is_matchstar(rhs) is False and self._is_advance(rhs) is False:
                    expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_val', expr)
                    if lhs not in declared_vars:
                        fused_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                        declared_vars.add(lhs)
                    else:
                        fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
                    if needs_global_write:
                        fused_body.append(f'        {lhs}_buf[tid] = {lhs};')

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
                'op': 'fused',
            })
        parts.append('} // extern \"C\"\n')
        cuda_source = '\n'.join(parts)
        with open(file_name, "a") as f:
            f.write(cuda_source)
        return {'cuda_source': cuda_source, 'kernels': kernels_meta}


    def generate_fused_all_pybind_cpp(self, kernels_meta: List[Dict], N_parts: int, args: 
                                        Dict, version: str, file_name: str) -> str:
        
        cpp_parts = []
        for meta in kernels_meta:
            # Build the kernel signature based on kernel meta
            params = []
            idx = meta['idx']
            for b in meta.get('used_basis', []):
                params.append(f'uint32_t* basis{b}')
            for inp in meta.get('inputs', []):
                params.append(f'uint32_t* {inp}_buf')
            for outp in meta.get('outputs', []):
                params.append(f'uint32_t* {outp}_buf')
            params.append('uint32_t n')
            params.append(f"uint32_t kernel_idx")  # for debug
            params.append('uint32_t W')
            cpp_parts.append(f"extern \"C\" __global__ void {meta['name']}(")
            for i in range(0, len(params), 5):
                chunk = params[i:i+5]
                line = "    " + ", ".join(chunk)
                if i + 5 < len(params):
                    line += ","
                cpp_parts.append(line)
            cpp_parts.append(");")
            cpp_parts.append("\n")
        host_func_name = "launch_fusion_all_kernels"
        # cpp_parts.append('void launch_fusion_all_kernels(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {')
        cpp_parts.append(f'float {host_func_name}(py::array_t<uint32_t, py::array::c_style | py::array::forcecast> basis_host, size_t n, int block_size, int N_parts) {{')
        cpp_parts.append('    py::buffer_info buf_info = basis_host.request();')
        cpp_parts.append('    uint32_t* basis_host_ptr = static_cast<uint32_t*>(buf_info.ptr);')
        cpp_parts.append(f"    std::cout << \"Launching {version} kernels with n=\" << n << \", block_size=\" << block_size << std::endl;")
        
        cpp_parts.append("""
    uint32_t* basis[8] = {nullptr};
    // Allocate memory for basis0~basis7
    for (int i = 0; i < 8; ++i) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)&basis[i], n * sizeof(uint32_t)));
        CHECK_CUDA_ERROR(cudaMemcpy(basis[i], basis_host_ptr + i * n, n * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
        """)
        
        cpp_parts.append(f"""
    std::cout << "N_parts: " << N_parts << " BLOCK_THREADS: " << BLOCK_THREADS << std::endl;
    uint32_t W = ROUND_UP(UP_DIV(n, N_parts), BLOCK_THREADS);
    uint32_t n_iters1 = UP_DIV(W, block_size);
    uint32_t n_iters = {args.niters};
    std::cout << "N_parts: " << N_parts << ", W: " << W << std::endl;
    std::cout << "Calculated n_iters1: " << n_iters1 << ", using n_iters: " << n_iters << std::endl;
        """)
        
        intermediate_buffers: Set[str] = set()
        last_output = ""
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            for b in meta.get('used_basis', []):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                kernel_params.append(f"{inp}_buf")
                if inp not in intermediate_buffers:
                    # Allocate intermediate buffer for this input
                    cpp_parts.append(f"    uint32_t* {inp}_buf = nullptr;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{inp}_buf, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(inp)
                    
            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                kernel_params.append(f"{outname}")
                last_output = outname
                if outp not in intermediate_buffers:
                    cpp_parts.append(f"    uint32_t* {outname} = nullptr;")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMalloc((void**)&{outname}, n * sizeof(uint32_t)));")
                    cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaMemset({outname}, 0, n * sizeof(uint32_t)));")
                    intermediate_buffers.add(outp)
        
        cpp_parts.append("    // Cooperative launch guard: ensure we do not exceed resident block limit")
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
        # cpp_parts.append("    gpuTimer.start_timer();")
        # cpp_parts.append(f"   std::chrono::high_resolution_clock::time_point start = std::chrono::high_resolution_clock::now();")
        for meta in kernels_meta:
            kernel_params = []
            idx = meta['idx']
            for b in meta.get('used_basis', []):
                kernel_params.append(f"basis[{b}]")  # basis0, basis1, ..., basis7
            for inp in meta.get('inputs', []):
                kernel_params.append(f"{inp}_buf")

            # Allocate output buffer if not already allocated
            for outp in meta.get('outputs', []):
                outname = f"{outp}_buf"
                kernel_params.append(f"{outname}")

            kernel_params.append(f"n")
            kernel_params.append(f"{meta['idx']}")
            kernel_params.append(f"W")
        
            cpp_parts.append(f"    // warm up")
            cpp_parts.append(f"    for (int iter = 0; iter < 10; ++iter) {{")
            cpp_parts.append(f"        {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
            for i in range(0, len(kernel_params), 5):
                chunk = kernel_params[i:i+5]
                line = ", ".join(chunk)
                # 如果后面还有参数就补个逗号
                suffix = "," if i + 5 < len(kernel_params) else ""
                cpp_parts.append(f"                {line}{suffix}")
            cpp_parts.append(f"    );")
            cpp_parts.append("    }")
            cpp_parts.append("    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
            
            cpp_parts.append("    gpuTimer.start_timer();")
            cpp_parts.append(f"    // Launch kernel {meta['name']}")
            cpp_parts.append(f"    {meta['name']}<<<(n + block_size * {args.niters} - 1) / (block_size * {args.niters}), block_size>>>(")
            for i in range(0, len(kernel_params), 5):
                chunk = kernel_params[i:i+5]
                line = ", ".join(chunk)
                # 如果后面还有参数就补个逗号
                suffix = "," if i + 5 < len(kernel_params) else ""
                cpp_parts.append(f"                {line}{suffix}")
            cpp_parts.append(f"    );")

        cpp_parts.append("    gpuTimer.stop_timer();")
        # cpp_parts.append(f"    CHECK_CUDA_ERROR(cudaDeviceSynchronize());")
        # cpp_parts.append(f"    std::chrono::high_resolution_clock::time_point end = std::chrono::high_resolution_clock::now();")
        # cpp_parts.append(f"    std::chrono::duration<double, std::milli> time_span = end - start;")
        cpp_parts.append("    CHECK_LAST_CUDA_ERROR();")
        cpp_parts.append("    float elapsedTime = gpuTimer.elapsed_time() / 1.0f; // Average over 10 iterations")
        # cpp_parts.append("    float elapsedTime = time_span.count() / 10.0f; // Average over 10 iterations")
        cpp_parts.append("    std::cout << \"Kernel execution time: \" << elapsedTime << \" ms\" << std::endl;")
        cpp_parts.append("    float throughput = (n * 32 / (elapsedTime / 1000.0f)) / 1e9; // GB/s")
        cpp_parts.append("    std::cout << \"FusionAll Throughput: \" << throughput << \" GB/s\" << std::endl;")

        cpp_parts.append("""
    // Copy final output back to host for the last kernel's output to debug
    std::vector<uint32_t> final_output(n);
    CHECK_CUDA_ERROR(cudaMemcpy(final_output.data(), """ + last_output + """, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    
    int match_count = 0;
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
    std::cout << "Total matches in final output (GPU): " << match_count << std::endl;
    std::cout << "Indices of non-zero bits in final output (GPU): ";
    for (int i = 0; i < nonzero_indices.size(); ++i) {
        uint32_t idx = nonzero_indices[i];
        if (i < 10) std::cout << idx << " ";
    }
    std::cout << std::endl;
        """)
        cpp_parts.append("""
    // Free allocated memory
    for (int i = 0; i < 8; ++i) {
        if (basis[i] != nullptr) {
            CHECK_CUDA_ERROR(cudaFree(basis[i]));
        }
    }
    return throughput;
        """)
        cpp_parts.append("}\n")
        cpp_code = "\n".join(cpp_parts)
        with open(file_name, "a") as f:
            f.write(cpp_code)

        return host_func_name
        
        

# 禁用 L1 nvcc -Xptxas -dlcm=cg
# 启用 L1 nvcc -Xptxas -dlcm=ca


    def generate_python_code(self, kernels_meta: List[Dict], args) -> str:
        py_code = []
        py_code.append(f"import numpy as np\n")
        py_code.append(f"from typing import List, Dict, Callable\n")
        py_code.append(f"import re\n")
        py_code.append(f"import os\n\n")
        
        py_code.append(f"NUM_LINES = 31250\n")
        py_code.append(f"BITS_PER_UNIT = 32\n")
        py_code.append(f"TOTAL_BITS = NUM_LINES * BITS_PER_UNIT # 10240 bits\n\n")
        py_code.append(f"""

def stitch_hex_file_to_long_int(filename: str) -> int:
    long_integer = 0
    lines: List[str] = []
    
    # if not os.path.exists(filename):
    #     print(f"Error: File '{{filename}}' does not exist.")
    #     return 0

    with open(filename, 'r') as f:
        lines = []
        for line in f:
            if line.strip():
                lines.append(line.strip())
                if len(lines) >= NUM_LINES:
                    break

    # 2. Stitching process (LSB First mode)
    # The data block of lines[i] will be shifted by i * 32 bits
    # print(f"--- Starting to stitch {{len(lines)}} {{BITS_PER_UNIT}}-bit segments (LSB First) ---")
    for i, hex_str in enumerate(lines):
        # Validation and conversion
        if len(hex_str) != 8:
            print(f"Warning: Line {{i+1}} '{{hex_str}}' does not have the required length of 8 characters, skipping.")
            continue
        try:
            # Convert a string representing a hexadecimal number to an int
            current_unit = int(hex_str, 16)
            original_binary = format(current_unit, '032b')
            current_unit = int(original_binary[::-1], 2)
        except ValueError:
            print(f"Warning: Line {{i+1}} '{{hex_str}}' is not a valid hexadecimal number, skipping.")
            continue

        # Core logic: bitwise stitching (Bitwise OR with Explicit Shift)
        # LSB (i=0) shifted by 0, MSB (i=N-1) shifted by (N-1) * 32
        shift_amount = i * BITS_PER_UNIT
        long_integer |= (current_unit << shift_amount)

    return long_integer
    """)
        
        py_code.append(f"\n\nif __name__ == \"__main__\":\n\n")
        py_code.append(f"    basis0 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_0.in')\n")
        py_code.append(f"    basis1 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_1.in')\n")
        py_code.append(f"    basis2 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_2.in')\n")
        py_code.append(f"    basis3 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_3.in')\n")
        py_code.append(f"    basis4 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_4.in')\n")
        py_code.append(f"    basis5 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_5.in')\n")
        py_code.append(f"    basis6 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_6.in')\n")
        py_code.append(f"    basis7 = stitch_hex_file_to_long_int('../BitGen/.basis/Brill/basic_stream_3125000_7.in')\n\n")
        for meta in kernels_meta:
            name = meta['name']
            op = meta.get('op', '')
            params = meta.get('params_in_order', [])
            inputs = meta.get('inputs', [])
            output = meta['output']
            idx = meta['idx']
            py_code.append(f"    # instruction {idx}: {name} operation\n")
            if op == '~':
                py_code.append(f"    {output} = ~{params[0]}\n")
            elif op == '&':
                py_code.append(f"    {output} = {params[0]} & {params[1]}\n")
            elif op == '|':
                py_code.append(f"    {output} = {params[0]} | {params[1]}\n")
            elif op == '?':
                # py_code.append(f"    {output} = {params[0]} if {params[1]} else {params[2]}\n")
                py_code.append(f"    {output} = {params[1]} if {params[0]} else {params[2]}\n")
            elif op == '>>':
                # py_code.append(f"    {output} = {params[0]} >> 1\n")
                py_code.append(f"    {output} = {params[0]} << 1\n")
            elif 'global_MatchStar' in name:
                py_code.append(f"    {output} = (({inputs[0]} & {inputs[1]}) + {inputs[1]}) ^ {inputs[1]} | {inputs[0]}\n")

            # if 'block_MatchStar' not in name:
            #     if idx == 0:
            #         py_code.append(f"    with open(f'scripts/instruction_output_python.csv', 'w') as f:\n")
            #     else:
            #         py_code.append(f"    with open(f'scripts/instruction_output_python.csv', 'a') as f:\n")
            #     py_code.append(f"        for i in range(TOTAL_BITS):\n")
            #     # py_code.append(f"            if ({output} >> (TOTAL_BITS - 1 - i)) & 0x1:\n")
            #     py_code.append(f"            if ({output} >> i) & 0x1:\n")
            #     py_code.append(f"                f.write(f'{{i}} ')\n")
            #     py_code.append(f"        f.write('\\n')\n\n")

        last_output = kernels_meta[-1]['output']
        py_code.append(f"    with open(f'scripts/instruction_output_python.csv', 'a') as f:\n")
        py_code.append(f"        for i in range(TOTAL_BITS):\n")
        # py_code.append(f"            if ({last_output} >> (TOTAL_BITS - 1 - i)) & 0x1:\n")
        py_code.append(f"            if ({last_output} >> i) & 0x1:\n")
        py_code.append(f"                f.write(f'{{i}} ')\n")
        py_code.append(f"        f.write('\\n')\n\n")
        py_code.append(f"\n    match_count = bin({last_output}).count('1')\n")
        py_code.append(f"    print(f'Total matches in final output (Python): {{match_count}}')\n")
        # py_code.append(f"    nonzero_bit_indices = [i for i in range(TOTAL_BITS) if ({last_output} >> (TOTAL_BITS - 1 - i)) & 0x1]\n")
        py_code.append(f"    nonzero_bit_indices = [i for i in range(TOTAL_BITS) if ({last_output} >> i) & 0x1]\n")
        py_code.append(f"    print('Indices of non-zero bits in final output (Python): ', nonzero_bit_indices[:10])\n")

        with open(f"{Path('scripts') / 'generated_python.py'}", "w") as f:
            f.write("".join(py_code))

if __name__ == '__main__':
    cg = CUDACodeGen()
    cg.generate_cuda_pybind_cmake(
        project_name="MyMinimalCudaProject",
        module_name="my_cuda_module",
        cpp_source="bindings.cpp",
        cuda_source="generated_kernels.cu",
        cuda_arch="86" # 推荐使用当前主流架构，例如 Ampere
    )
    # dependency_chain = getattr(inst, "dependency_chain", None)
