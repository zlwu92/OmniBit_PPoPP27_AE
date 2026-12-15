#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CUDABindBackend
---------------
A CUDA backend using NVIDIA cuda-python bindings (driver/nvrtc/nvjitlink)
to compile, load, and execute generated CUDA kernels from gParBit.
"""
import os
import sys
import ctypes
import subprocess
import tempfile
import shutil
import time
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List
from utils.logger import default_logger
from utils.timer import default_timer

from cuda.bindings import driver, nvrtc, nvjitlink
from cuda.bindings import runtime as cudart
from cuda.bindings.driver import (
    cuOccupancyMaxActiveBlocksPerMultiprocessor,
    cuFuncGetAttribute,
    CUfunction_attribute,
    cuFuncSetAttribute,
)
from cuda.bindings.runtime import (
    cudaGetDeviceProperties,
    cudaKernelSetAttributeForDevice,
    cudaFuncAttribute,
)


# ---------------------------
# Helper: error checking
# ---------------------------
def _cudaGetErrorEnum(error):
    if hasattr(driver, "CUresult") and isinstance(error, driver.CUresult):
        err, name = driver.cuGetErrorName(error)
        return name if err == driver.CUresult.CUDA_SUCCESS else "<unknown>"
    elif nvrtc is not None and hasattr(nvrtc, "nvrtcGetErrorString"):
        try:
            return nvrtc.nvrtcGetErrorString(error)[1]
        except Exception:
            return str(error)
    else:
        return str(error)

def checkCudaErrors(result):
    """
    Try to decode common return shapes from cuda-python wrappers.
    If error code non-zero, raise with message.
    """
    try:
        if isinstance(result, tuple) and len(result) >= 1:
            first = result[0]
            val = getattr(first, "value", None)
            if val is not None and val != 0:
                raise RuntimeError(f"CUDA error code={val} ({_cudaGetErrorEnum(first)})")
            if len(result) == 1:
                return None
            elif len(result) == 2:
                return result[1]
            else:
                return result[1:]
        else:
            if hasattr(result, "value") and result.value != 0:
                raise RuntimeError(f"CUDA error code={result.value} ({_cudaGetErrorEnum(result)})")
            return result
    except Exception:
        # If cannot decode, rethrow for caller to inspect
        raise


# ============================================================
# Core Backend Class
# ============================================================

class CUDABindBackend:
    """
    Backend to compile/load/launch CUDA kernels using cuda-python driver & nvrtc,
    with optional nvcc / nvjitlink path.
    """

    def __init__(self, logger=None):
        self.logger = logger or default_logger
        self.module = None
        self.context = None
        self.stream = None
        self._ptx = None
        self._last_host_objs = None  # keep host-side arrays alive across launch
        self._last_nvcc_outputs = []  # list of generated cubin paths if used

    def get_context(self):
        return self.context
    # ---------------------------
    # Environment helpers
    # ---------------------------
    @staticmethod
    def _detect_arch():
        """
        Probe device compute capability and return an nvrtc-style arch string:
            e.g. compute_75
        """
        try:
            checkCudaErrors(driver.cuInit(0))
            dev = checkCudaErrors(driver.cuDeviceGet(0))
            maj = checkCudaErrors(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev))
            mino = checkCudaErrors(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev))
            return f"compute_{maj}{mino}"
        except Exception:
            return "compute_70"

    def _gather_nvrtc_includes(self) -> List[bytes]:
        """
        Return a list of NVRTC include options (bytes).
        Tries common locations: /usr/include, CUDA_HOME/include, CONDA_PREFIX/include, /usr/local/cuda/include.
        """
        inc_opts = [b"--include-path=/usr/include"]
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or os.environ.get("CUDA_ROOT")
        if cuda_home:
            cuda_inc = os.path.join(cuda_home, "include")
            if os.path.isdir(cuda_inc):
                inc_opts.append(bytes("--include-path=" + cuda_inc, "ascii"))
        conda = os.environ.get("CONDA_PREFIX")
        if conda:
            conda_inc = os.path.join(conda, "include")
            if os.path.isdir(conda_inc):
                inc_opts.append(bytes("--include-path=" + conda_inc, "ascii"))
        common_cuda = "/usr/local/cuda/include"
        if os.path.isdir(common_cuda) and bytes("--include-path=" + common_cuda, "ascii") not in inc_opts:
            inc_opts.append(bytes("--include-path=" + common_cuda, "ascii"))
        return inc_opts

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

    def compile(self, cuda_source: str, name: str = "generated_kernels.cu", use_nvrtc: bool = True) -> bytes:
        """统一入口：先尝试 NVRTC, 失败时自动 fallback 到 NVCC。"""
        if use_nvrtc:
            return self.compile_with_nvrtc(cuda_source, name)
        else:
            return self.compile_with_nvjitlink(cuda_source, name)

    # ---------------------------
    # NVRTC compile
    # ---------------------------
    def compile_with_nvrtc(self, cuda_source: str, name: str = "generated_kernels.cu", options: Optional[List[str]] = None) -> bytes:
        """
        Compile source with NVRTC and return PTX bytes.
        """
        if nvrtc is None:
            raise RuntimeError("nvrtc bindings not available. Install 'cuda-python' package.")

        cuda_source = self._inject_stdint_replacements(cuda_source)

        # persist source to build/ for debugging
        os.makedirs("build", exist_ok=True)
        # src_path = os.path.join("build", name)
        src_path = os.path.join("./", name)
        with open(src_path, "w") as f:
            f.write(cuda_source)
        self.logger.info(f"[NVRTC] Wrote CUDA source to {src_path}")
        # self.logger.debug(f"[NVRTC] First 1000 chars of source:\n{cuda_source[:1000]}")

        if options is None:
            arch = self._detect_arch()
            options = [
                f"--gpu-architecture={arch}",
                "-std=c++17",
                "--use_fast_math",
                "--fmad=false",
                "--ptxas-options=-v",
                "-default-device",
                "-Xcudafe", "--diag_suppress=177",
            ]
        opts = [o.encode("ascii") if isinstance(o, str) else o for o in options]
        opts.extend(self._gather_nvrtc_includes())
        self.logger.info(f"[NVRTC] compile options: {opts}")

        default_timer.start("nvrtc_compile")
        src_bytes = cuda_source.encode("utf-8")
        name = Path(name).name
        # print(name)
        prog = checkCudaErrors(nvrtc.nvrtcCreateProgram(src_bytes, bytes(name, "ascii"), 0, [], []))
        try:
            checkCudaErrors(nvrtc.nvrtcCompileProgram(prog, len(opts), opts))
        except Exception:
            try:
                n = checkCudaErrors(nvrtc.nvrtcGetProgramLogSize(prog))
                log = b" " * n
                nvrtc.nvrtcGetProgramLog(prog, log)
                self.logger.error("[NVRTC] compile error:\n" + log.decode())
            except Exception:
                self.logger.exception("[NVRTC] compile failed and couldn't fetch log")
            default_timer.stop("nvrtc_compile")
            raise

        # log warnings/info
        try:
            n = checkCudaErrors(nvrtc.nvrtcGetProgramLogSize(prog))
            if n:
                log = b" " * n
                nvrtc.nvrtcGetProgramLog(prog, log)
                # self.logger.debug("[NVRTC] compile log:\n" + log.decode())
        except Exception:
            pass

        ptxSize = checkCudaErrors(nvrtc.nvrtcGetPTXSize(prog))
        ptx = b" " * ptxSize
        checkCudaErrors(nvrtc.nvrtcGetPTX(prog, ptx))
        default_timer.stop("nvrtc_compile")
        self._ptx = ptx
        self.logger.info(f"[NVRTC] produced PTX size {len(ptx)}")

        self.load_module(ptx)
        return ptx

    # ---------------------------
    # NVCC (nvcc -> cubin) compile & optional nvjitlink
    # ---------------------------
    def _gen_nvcc_cubin_cmds(self, code_paths: List[str], compute_capability: str = "86", use_lto: bool = False):
        """
        Given list of .cu file paths, generate nvcc commands to produce CUBIN/FATBIN files.
        Returns (cmds, cubin_paths)
        """
        cmds = []
        cubin_paths = []
        if use_lto:
            compute_capability = f"lto_{compute_capability}"
            output_type = "fatbin"
        else:
            compute_capability = f"sm_{compute_capability}"
            output_type = "cubin"

        # fallback register num
        register_num = int(os.environ.get("GPARBIT_CUDA_REGISTER_NUM", "64"))
        cmd_template = f"nvcc -std=c++17 -O3 -use_fast_math --ptxas-options=-v -Xptxas -O3 -rdc=true -{output_type} -arch={compute_capability}"

        if not use_lto:
            cmd_template += f" --maxrregcount={register_num}"

        for code_path in code_paths:
            root, _ = os.path.splitext(os.path.basename(code_path))
            cubin_path = os.path.join(os.path.dirname(code_path), "cubin", f"{root}.{output_type}")
            os.makedirs(os.path.dirname(cubin_path), exist_ok=True)
            cmd = f"{cmd_template} -o {cubin_path} {code_path}"
            cmds.append(cmd)
            cubin_paths.append(cubin_path)
        return cmds, cubin_paths


    def compile_with_nvjitlink(self, cuda_source: str, name: str = "generated_kernels.cu", use_lto: bool = False):
        """
        Compile given CUDA source using system nvcc to produce cubin(s), optionally link them with nvjitlink.
        Returns bytes of the final cubin/fatbin to be loaded via cuModuleLoadData.
        Simplified workflow:
          - write source to a temp file
          - call nvcc to produce cubin(s)
          - if nvjitlink available and multiple cubins, use it to link into single cubin/fatbin
          - return bytes of resulting binary
        """
        nvcc_path = shutil.which("nvcc")
        if nvcc_path is None:
            raise RuntimeError("nvcc not found on PATH; cannot use nvcc compilation path")
        self.logger.info(f"[NVCC] found nvcc at {nvcc_path}")
        self.logger.info(f"[CUDA Kernel Path] {name}")
        # write source to temp .cu file
        # tmpdir = tempfile.mkdtemp(prefix="gparbit_nvcc_")
        # cu_path = os.path.join(tmpdir, name)
        # cuda_source = self._inject_stdint_replacements(cuda_source)

        cu_path = os.path.abspath(name)
        # if not os.path.isfile(cu_path):
        os.makedirs("build", exist_ok=True)
        # src_path = os.path.join("build", name)
        # with open(cu_path, "w") as f:
        #     f.write(cuda_source)
        # self.logger.info(f"[NVCC] wrote temporary source to {cu_path}")
        # else:
        #     self.logger.info(f"[NVCC] using existing source file {cu_path}")

        # determine compute capability
        try:
            checkCudaErrors(driver.cuInit(0))
            dev = checkCudaErrors(driver.cuDeviceGet(0))
            maj = checkCudaErrors(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev))
            mino = checkCudaErrors(driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev))
            compute_capability = f"{maj}{mino}"
        except Exception:
            compute_capability = "86"

        self.context = checkCudaErrors(driver.cuCtxCreate(0, dev))
        checkCudaErrors(driver.cuCtxSetCurrent(self.context))
        # if not hasattr(self, 'context'):
        #     print("Creating new CUDA context for NVCC compilation")
        #     self.context = checkCudaErrors(driver.cuCtxCreate(0, dev))  # Create the context
        #     checkCudaErrors(driver.cuCtxSetCurrent(self.context))  # Set the created context as the current context
        # else:
        #     print("Using existing CUDA context for NVCC compilation")
        #     checkCudaErrors(driver.cuCtxSetCurrent(self.context))  # Ensure the context is current

        cmds, cubin_paths = self._gen_nvcc_cubin_cmds([cu_path], compute_capability, use_lto=use_lto)
        self.logger.debug(f"[NVCC] generated commands: {cmds}")
        self.logger.debug(f"[NVCC] cubin paths: {cubin_paths}")
        
        self.logger.info("[NVCC] Running nvcc to create cubin/fatbin")
        start = time.time()
        results = []
        for cmd in cmds:
            self.logger.debug(f"[NVCC] exec: {cmd}")
            res = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            results.append((cmd, res.returncode, res.stdout.decode(), res.stderr.decode()))
            if res.returncode != 0:
                self.logger.error(f"[NVCC] command failed: {cmd}\nstdout:\n{res.stdout.decode()}\nstderr:\n{res.stderr.decode()}")
                raise RuntimeError("nvcc compilation failed; check nvcc output")
        end = time.time()
        self.logger.info(f"[NVCC] nvcc completed in {end-start:.3f}s")

        # if multiple cubins and nvjitlink available, link them into one binary.
        cubin_path = cubin_paths[0]
        if nvjitlink is not None and len(cubin_paths) >= 1:
            # create handle and add file(s)
            arch_arg = f"-arch=sm_{compute_capability}"
            if use_lto:
                lopts = [arch_arg, "-O3", "-dlto"]
                nvcc_output_type = nvjitlink.InputType.FATBIN
            else:
                lopts = [arch_arg, "-O3"]
                nvcc_output_type = nvjitlink.InputType.CUBIN

            # handle = nvjitlink.create(len(lopts), [bytes(x, "ascii") for x in lopts])
            handle = nvjitlink.create(len(lopts), lopts)
            self.logger.info("[NVCC] Adding cubin files to nvjitlink handle")
            for cubin_path in cubin_paths:
                nvjitlink.add_file(handle, nvcc_output_type, cubin_path)
            nvjitlink.complete(handle)
            cubinSize = nvjitlink.get_linked_cubin_size(handle)
            cubin = bytearray(cubinSize)
            nvjitlink.get_linked_cubin(handle, cubin)
            nvjitlink.destroy(handle)

            try:
                self.module = checkCudaErrors(driver.cuModuleLoadData(cubin))
            except Exception as e:
                self.logger.error(f"[Driver] cuModuleLoadData failed for linked cubin: {e}")
                raise
            # persist cubin to tmpdir for debugging
            linked_path = os.path.join(os.path.dirname(cubin_path), "linked.cubin")
            with open(linked_path, "wb") as f:
                f.write(cubin)
            self.logger.info(f"[NVCC] created linked cubin at {linked_path}")
            self._last_nvcc_outputs = [linked_path]
            return bytes(cubin)
        else:
            # single cubin: read bytes and return
            if len(cubin_paths) != 1:
                raise RuntimeError("nvcc output not found")
            cubin_path = cubin_paths[0]
            with open(cubin_path, "rb") as f:
                cubin = f.read()
            self._last_nvcc_outputs = [cubin_path]
            self.logger.info(f"[NVCC] produced cubin at {cubin_path}")
            return cubin

    # ---------------------------
    # load module (PTX or CUBIN bytes)
    # ---------------------------
    def load_module(self, ptx_or_cubin_bytes: bytes):
        """
        Load PTX/CUBIN bytes into driver module and create context.
        """
        if driver is None:
            raise RuntimeError("CUDA driver bindings not available")

        self.logger.info("[Driver] Initializing driver and loading module")
        default_timer.start("driver_load")
        checkCudaErrors(driver.cuInit(0))
        dev = checkCudaErrors(driver.cuDeviceGet(0))
        ctx = checkCudaErrors(driver.cuCtxCreate(0, dev))
        # try set current
        try:
            checkCudaErrors(driver.cuCtxSetCurrent(ctx))
        except Exception:
            pass

        # If bytes represent PTX or cubin, cuModuleLoadData accepts pointer to bytes
        # Use numpy char array to get pointer
        try:
            ptx_np = np.char.array(ptx_or_cubin_bytes)
            module = checkCudaErrors(driver.cuModuleLoadData(ptx_np.ctypes.data))
        except Exception as e:
            default_timer.stop("driver_load")
            self.logger.exception(f"[Driver] cuModuleLoadData failed: {e}")
            raise

        default_timer.stop("driver_load")
        self.module = module
        self.context = ctx
        self.logger.info("[Driver] module loaded successfully")
        return module

    # ---------------------------
    # Launch kernel (BitGen-style kernel_args)
    # ---------------------------
    def launch(self, kernel_meta: dict, var_map: dict, n: int, block: int = 128):
        """
        Launch kernel. kernel_meta must contain:
          - name: str
          - basis: list[int] optional
          - inputs: list[str]
          - output: str
        var_map must map 'basisX' -> torch.Tensor or int, 'NAME_buf' -> torch.Tensor or int.
        """
        if self.module is None:
            raise RuntimeError("Module not loaded. Call load_module() first")

        # self.logger.debug(f"[Launch] kernel_meta = {kernel_meta}")

        func_name = kernel_meta["name"].encode("utf-8")
        try:
            func = checkCudaErrors(driver.cuModuleGetFunction(self.module, func_name))
        except Exception as e:
            self.logger.error(f"[Driver] cuModuleGetFunction failed for {kernel_meta.get('name')}: {e}")
            raise

        # Build list of arg names and values in the same order as codegen emitted parameters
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
        arg_values.append(n)
        # arg_values.append(np.array([np.uint32(n)], dtype=np.uint64))
        # self.logger.debug(f"{len(arg_values)}, {arg_values=}, {arg_names=}")
        def build_kernel_args(*args):
            """
            Dynamically builds kernel arguments and returns them as two tuples:
            1. A tuple of values for kernel parameters
            2. A tuple of types (None for CUdeviceptr, ctypes.c_uint32 for integers)
            """
            values = []
            types = []
            
            for arg in args:
                if isinstance(arg, driver.CUdeviceptr):  # CUdeviceptr type
                    values.append(arg)
                    types.append(None)  # CUdeviceptr maps to None in kernel arguments
                elif isinstance(arg, int):  # Integer type
                    values.append(arg)
                    types.append(ctypes.c_uint32)  # Integer type maps to ctypes.c_uint32
                elif isinstance(arg, torch.Tensor):  # torch.Tensor type
                    values.append(ctypes.c_void_p(arg.data_ptr()))
                    types.append(None)  # CUdeviceptr maps to None in kernel arguments
                else:
                    raise TypeError(f"Unsupported argument type: {type(arg)}")
            return tuple(values), tuple(types)
        kernel_values, kernel_types = build_kernel_args(*tuple(arg_values))
        # # self.logger.debug(f"{kernel_types=}")
        # print(kernel_values)
        kernel_args = (
            kernel_values, kernel_types
        )
        # kernel_args = np.array([arg.ctypes.data for arg in arg_values], dtype=np.uint64)
        # print(f"{kernel_args}, {type(kernel_args)}")

        grid_x = (n + block - 1) // block
        start = checkCudaErrors(cudart.cudaEventCreate())
        stop = checkCudaErrors(cudart.cudaEventCreate())
        # self.stream = checkCudaErrors(driver.cuStreamCreate(0))
        self.stream = checkCudaErrors(cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking))
        # self.logger.debug(f"[Launch] launching {kernel_meta['name']} grid=({grid_x},1,1) block=({block},1,1)")
        # self.logger.info(f"[DEBUG] module handle = {self.module}")
        # self.logger.info(f"[DEBUG] kernel handle = {func}")
        # self.logger.info(f"[DEBUG] stream handle = {self.stream}")
        # self.logger.info(f"[DEBUG] context handle = {self.context}")
        try:
            checkCudaErrors(cudart.cudaEventRecord(start, self.stream))
            checkCudaErrors(driver.cuLaunchKernel(
                func,
                grid_x, 1, 1,
                block, 1, 1,
                0,
                self.stream,
                # kernel_values,
                kernel_args,
                0
            ))
            checkCudaErrors(cudart.cudaEventRecord(stop, self.stream))
            checkCudaErrors(cudart.cudaEventSynchronize(stop))
            elapsed_ms = checkCudaErrors(cudart.cudaEventElapsedTime(start, stop))
            # checkCudaErrors(driver.cuStreamSynchronize(self.stream))
            checkCudaErrors(cudart.cudaStreamSynchronize(self.stream))
        except Exception as e:
            self.logger.error(f"[ERROR] cuLaunchKernel failed: {e}")
            # extra diagnostics
            try:
                self.logger.debug(f"[DEBUG] module handle: {self.module}, func handle: {func}")
                maxt = checkCudaErrors(driver.cuFuncGetAttribute(driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func))
                self.logger.debug(f"[DEBUG] cuFuncGetAttribute MAX_THREADS_PER_BLOCK: {maxt}")
            except Exception:
                self.logger.exception("[DEBUG] failed to query function attributes")
            raise
        finally:
            # release references so GC can free host arrays when safe
            self._last_host_objs = None
        # self.logger.info(f"[Launch] kernel {kernel_meta['name']} completed")
        
        return elapsed_ms

    # ---------------------------
    # unload
    # ---------------------------
    def unload(self):
        try:
            if self.module is not None:
                try:
                    checkCudaErrors(driver.cuModuleUnload(self.module))
                except Exception:
                    pass
            if self.context is not None:
                try:
                    checkCudaErrors(driver.cuCtxDestroy(self.context))
                except Exception:
                    pass
        except Exception:
            self.logger.exception("Error during CUDABindBackend.unload()")
        finally:
            self.module = None
            self.context = None
            self._ptx = None
            self._last_host_objs = None
            # do not automatically delete nvcc outputs; preserve them for debugging
            self.logger.info("CUDABindBackend: unloaded")
            