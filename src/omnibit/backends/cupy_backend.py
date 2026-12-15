import numpy as np
import cupy as cp
from utils.logger import default_logger
import time

class CuPyBackend:
    def __init__(self, logger=None):
        self.logger = logger or default_logger
        self.module = None

    def compile(self, cuda_source: str):
        self.logger.info("CuPyBackend: compiling with cupy.RawModule")
        # cuda_source = self._inject_stdint_replacements(cuda_source)
        # cupy.RawModule 在后台使用的是 NVRTC，而不是完整的 nvcc 命令行工具。
        # self.module = cp.RawModule(code=cuda_source, options=('-std=c++17', '--maxrregcount=64', '-use_fast_math', '-lineinfo', '--ptxas-options=-v'), 
        #                            name_expressions=None, jitify=True)
        self.module = cp.RawModule(code=cuda_source, options=('-std=c++17', '--maxrregcount=64', '-use_fast_math', 
                                                              '-lineinfo', '--ptxas-options=-v'), 
                                   name_expressions=None, backend='nvcc', jitify=False)
        return self.module
    
    def _inject_stdint_replacements(self, cuda_source: str) -> str:
        """
        NVRTC often chokes on glibc internal headers: if source includes <stdint.h> / <cstdint> / <stddef.h>,
        prepend a small typedef block and comment out the includes.
        """
        need = any(inc in cuda_source for inc in ("#include <stdint.h>", "#include <cstdint>", "#include <stddef.h>"))
        if not need:
            return cuda_source
        repl = (
            "// gParBit NVRTC typedef replacements\n"
            "#ifndef GPARBITS_STDINT_REPLACED\n"
            "#define GPARBITS_STDINT_REPLACED\n"
            "typedef unsigned char uint8_t;\n"
            "typedef unsigned short uint16_t;\n"
            "typedef unsigned int uint32_t;\n"
            "typedef unsigned long long uint64_t;\n"
            "typedef signed char int8_t;\n"
            "typedef short int16_t;\n"
            "typedef int int32_t;\n"
            "typedef long long int64_t;\n"
            "#endif\n\n"
        )
        src = cuda_source.replace("#include <stdint.h>", "// replaced <stdint.h>")
        src = src.replace("#include <cstdint>", "// replaced <cstdint>")
        src = src.replace("#include <stddef.h>", "// replaced <stddef.h>")
        return repl + src

    def launch(self, kernel_meta, var_map, n, block=128):
        if self.module is None:
            raise RuntimeError("module not compiled")
        func = self.module.get_function(kernel_meta['name'])

        arg_names = []
        arg_values = []

        basis_list = kernel_meta.get("basis", []) or []
        for b in basis_list:
            nm = f"basis{b}"
            arg_names.append(nm)
            if nm not in var_map:
                raise KeyError(f"Missing variable in var_map: {nm}")
            arg_values.append(var_map[nm])

        for inp in kernel_meta.get("inputs", []):
            nm = f"{inp}_buf"
            arg_names.append(nm)
            if nm not in var_map:
                raise KeyError(f"Missing variable in var_map: {nm}")
            arg_values.append(var_map[nm])

        outname = f"{kernel_meta['output']}_buf"
        arg_names.append(outname)
        if outname not in var_map:
            raise KeyError(f"Missing variable in var_map: {outname}")
        arg_values.append(var_map[outname])

        # append size_t n (scalar)
        arg_names.append("n")
        arg_values.append(np.int32(n))

        grid = ((n + block - 1) // block, 1, 1)
        # self.logger.debug(f"Launching {kernel_meta['name']} (cupy) grid={grid} block={(block,1,1)}")
        start_gpu = cp.cuda.Event()
        end_gpu = cp.cuda.Event()
        start_gpu.record()
        func(grid=grid, block=(block,1,1), args=arg_values)
        end_gpu.record()
        end_gpu.synchronize()
        elapsed_time = cp.cuda.get_elapsed_time(start_gpu, end_gpu)  # milliseconds
        return elapsed_time
