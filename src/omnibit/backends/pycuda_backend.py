import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
from utils.logger import default_logger

class PyCUDABackend:
    def __init__(self, logger=None):
        self.logger = logger or default_logger
        self.module = None

    def compile(self, cuda_source: str):
        self.logger.info("PyCUDABackend: compiling with SourceModule")
        # use nvcc
        self.module = SourceModule(cuda_source, options=['-std=c++17', '-Xcompiler', '-fPIC', '--maxrregcount=64',
                                                         '-O3', '-use_fast_math', '-lineinfo'])
        return self.module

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
        # self.logger.debug(f"Launching {kernel_meta['name']} (pycuda) grid={grid} block={(block,1,1)}")
        
        start = cuda.Event() # option 1 uses pycuda.driver.Event
        end = cuda.Event()
        
        start.record()
        func(*arg_values, block=(block,1,1), grid=grid)
        end.record()
        end.synchronize()
        elapsed = start.time_till(end)  # milliseconds
        return elapsed
