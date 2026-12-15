from typing import List
from utils.logger import default_logger
from utils.timer import default_timer
from runtime.memory_manager import MemoryManager
from backends.pycuda_backend import PyCUDABackend
from backends.cudabind_backend import CUDABindBackend
from backends.cupy_backend import CuPyBackend
from runtime.executor_base import ExecutorBase
import numpy as np
from cuda.bindings import driver
from pathlib import Path
import cupy as cp
import sys

class Executor(ExecutorBase):
    def __init__(self, backend_name: str = "pycuda", logger=None):
        super().__init__(logger=logger)
        self.timer = 0.0
        self.throughput = 0.0
        self.mm = MemoryManager(self.logger)
        self.backend_name = backend_name
        if backend_name == "pycuda":
            self.backend = PyCUDABackend(self.logger)
        elif backend_name == "cudabindings":
            self.backend = CUDABindBackend(self.logger)
        elif backend_name == "cupy":
            self.backend = CuPyBackend(self.logger)
            total_memory = cp.cuda.Device().mem_info[0]
            free_memory = cp.cuda.Device().mem_info[1]
            print(f"Total GPU Memory: {total_memory / 1024 ** 2:.2f} MB")
            print(f"Free GPU Memory: {free_memory / 1024 ** 2:.2f} MB")
        self.context = None

    def prepare_basis(self, basis_host: List[np.ndarray], n: int):
        for i in range(8):
            name = f"basis{i}"
            if self.backend_name == "cudabindings":
                # self.mm.upload_host_array(name, basis_host[i])
                self.mm.upload_host_array_driver(name, basis_host[i])
            elif self.backend_name == "pycuda":
                self.mm.upload_host_array_pycuda(name, basis_host[i])
            elif self.backend_name == "cupy":
                self.mm.upload_host_array_cupy(name, basis_host[i])
        var_map = {f"basis{i}": self.mm.get(f"basis{i}") for i in range(8)}
        return var_map

    def run(self, cuda_source: str, kernels_meta: List[dict], basis_host: List[np.ndarray], n: int, cu_name: str = "generated_kernels.cu"):
        """
        cu_name: filename to use when creating nvrtc program (must be bytes in NVRTC calls)
        """
        self.logger.info("Executor: compiling and loading kernel module")
        # self.timer.start("compile")
        # persist source to build/<cu_name> for backend and debugging
        try:
            build_dir = Path("build")
            build_dir.mkdir(parents=True, exist_ok=True)
            src_path = build_dir / cu_name
            src_path.write_text(cuda_source)
            # self.logger.debug(f"Wrote CUDA source to {src_path}")
        except Exception:
            pass
        
        if self.backend_name == "pycuda":
            mod = self.backend.compile(cuda_source)
            # self.timer.stop("compile")
            var_map = self.prepare_basis(basis_host, n)
            # run kernels sequentially (baseline)
            for meta in kernels_meta:
                # self.logger.info(f"Executor: meta={meta}")
                outname = f"{meta['output']}_buf"
                with default_timer.time("baseline", "cuda_malloc"):
                    self.mm.alloc_if_needed_pycuda(outname, n, dtype=np.uint32)
                var_map[outname] = self.mm.get(outname)
                # self.logger.info(f"Executor: launching {meta['name']}")
                # self.logger.debug(f"  kernel_meta inputs={meta.get('inputs', [])}, basis={meta.get('basis', [])}, output={meta.get('output')}")
                time = self.backend.launch(meta, var_map, n)
                default_timer.add_timing("baseline", "kernel", time)

            # add all times to timer
            timing = default_timer.get_timing("baseline", "cuda_malloc")
            self.timer += timing["total_time"]
            timing = default_timer.get_timing("baseline", "kernel")
            self.timer += timing["total_time"]
            self.logger.info(f"Total kernel accumulated time: {self.timer:.6f} ms")
            self.throughput = (n * np.uint32().itemsize) / (self.timer / 1000) / (1e9)  # GB/s
            self.logger.info(f"Throughput: {self.throughput:.6f} GB/s")

        if self.backend_name == "cupy":
            mod = self.backend.compile(cuda_source)
            # self.timer.stop("compile")
            var_map = self.prepare_basis(basis_host, n)
            # run kernels sequentially (baseline)
            for meta in kernels_meta:
                # self.logger.info(f"Executor: meta={meta}")
                outname = f"{meta['output']}_buf"
                with default_timer.time("baseline", "cuda_malloc"):
                    self.mm.alloc_if_needed_cupy(outname, n, dtype=np.uint32)
                var_map[outname] = self.mm.get(outname)
                # self.logger.info(f"Executor: launching {meta['name']}")
                # self.logger.debug(f"  kernel_meta inputs={meta.get('inputs', [])}, basis={meta.get('basis', [])}, output={meta.get('output')}")
                time = self.backend.launch(meta, var_map, n)
                default_timer.add_timing("baseline", "kernel", time)
                
            # add all times to timer
            timing = default_timer.get_timing("baseline", "cuda_malloc")
            self.timer += timing["total_time"]
            timing = default_timer.get_timing("baseline", "kernel")
            self.timer += timing["total_time"]
            # self.logger.info(f"Total kernel accumulated time: {self.timer:.6f} ms")
            self.throughput = (n * np.uint32().itemsize) / (self.timer / 1000) / (1e9)  # GB/s
            self.logger.info(f"Throughput: {self.throughput:.6f} GB/s")
            

        if self.backend_name == "cudabindings":
            self.backend.compile(cuda_source, name=src_path, use_nvrtc=False)
            # self.timer.stop("compile")
            # upload basis and build var map
            var_map = self.prepare_basis(basis_host, n)
            # run kernels sequentially (baseline)
            for meta in kernels_meta:
                # self.logger.info(f"Executor: meta={meta}")
                outname = f"{meta['output']}_buf"
                # self.mm.alloc_if_needed(outname, n)
                with default_timer.time("baseline", "cuda_malloc"):
                    self.mm.alloc_if_needed_driver(outname, n, dtype=np.uint32)
                var_map[outname] = self.mm.get(outname)
                # self.logger.info(f"Executor: launching {meta['name']}")
                time = self.backend.launch(meta, var_map, n)
                default_timer.add_timing("baseline", "kernel", time)

            # add all times to timer
            timing = default_timer.get_timing("baseline", "cuda_malloc")
            self.timer += timing["total_time"]
            timing = default_timer.get_timing("baseline", "kernel")
            self.timer += timing["total_time"]
            # self.logger.info(f"Total kernel accumulated time: {self.timer:.6f} ms")
            self.throughput = (n * np.uint32().itemsize) / (self.timer / 1000) / (1e9)  # GB/s
            self.logger.info(f"Throughput: {self.throughput:.6f} GB/s")
            
            # cleanup (backend-specific unload)
            if hasattr(self.backend, "unload"):
                self.backend.unload()
        
        return var_map
