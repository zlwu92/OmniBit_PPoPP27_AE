import torch
import numpy as np
import cupy as cp
import pycuda.driver as cuda
import pycuda.autoinit
from utils.logger import default_logger
from cuda.bindings import driver
from backends.cudabind_backend import checkCudaErrors
from pycuda.compiler import DynamicSourceModule

class MemoryManager:
    def __init__(self, logger=None):
        self.logger = logger or default_logger
        self.device_ptrs = {}  # name -> DeviceAllocation
        self.context = None
        # if cp.cuda.is_available():
        #     self.context = cp.cuda.Device().use()
        #     self.logger.info("MemoryManager: Using CuPy CUDA context")

    # def alloc_if_needed(self, name: str, n: int):
    def alloc_if_needed(self, name: str, n: int, dtype=torch.uint32):
        if name in self.device_ptrs:
            return self.device_ptrs[name]
        # buf = cuda.mem_alloc(n * np.dtype(np.uint32).itemsize)
        buf = torch.empty(n, dtype=dtype, device='cuda')
        buf = buf.contiguous()
        # print(f"{type(buf.data_ptr())=}, {buf=}")
        arr = np.array([int(buf.data_ptr())], dtype=np.uint64)
        # self.device_ptrs[name] = buf
        self.device_ptrs[name] = arr
        # self.logger.debug(f"allocated device buffer for {name} (n={n})")
        return buf

    def upload_host_array(self, name: str, host_arr: np.ndarray):
        # dev = self.alloc_if_needed(name, host_arr.size)
        n = host_arr.size
        dtype = self._torch_dtype(host_arr)
        dev = self.alloc_if_needed(name, n, dtype=dtype)
        # cuda.memcpy_htod(dev, host_arr)
        # dev.copy_(torch.from_numpy(host_arr).cuda())
        dev.copy_(torch.from_numpy(host_arr).to(device='cuda', dtype=dtype))
        # dev.copy_(torch.from_numpy(host_arr).to(device='cuda', dtype=dtype))
        # self.logger.debug(f"uploaded {name} to device (size={host_arr.size})")
        arr = np.array([int(dev.data_ptr())], dtype=np.uint64)
        self.device_ptrs[name] = arr
        # self.logger.debug(f"[MemoryManager] Uploaded '{name}' to device (size={n})")
        return arr

    def get(self, name: str):
        return self.device_ptrs.get(name, None)
    
    def alloc_if_needed_driver(self, name: str, n: int, dtype=np.uint32):
        """Allocates memory on the device using CUDA driver bindings."""
        if name in self.device_ptrs:
            return self.device_ptrs[name]

        # Calculate the number of bytes needed
        nbytes = n * np.dtype(dtype).itemsize
        buf = checkCudaErrors(driver.cuMemAlloc(nbytes))
        # print(f"{type(buf)=}, {buf=}")
        self.device_ptrs[name] = buf
        # self.logger.debug(f"allocated device buffer for {name} (n={n}, dtype={dtype})")
        return buf

    def upload_host_array_driver(self, name: str, host_arr: np.ndarray):
        """Uploads data from host (numpy) to device using CUDA driver bindings."""
        n = host_arr.size
        dtype = host_arr.dtype
        dev = self.alloc_if_needed_driver(name, n, dtype=dtype)

        # Copy from host to device memory using CUDA driver bindings
        nbytes = host_arr.nbytes
        checkCudaErrors(driver.cuMemcpyHtoD(dev, host_arr.ctypes.data, nbytes))
        # self.logger.debug(f"[MemoryManager] Uploaded '{name}' to device (size={n})")
        return dev
    

    def alloc_if_needed_pycuda(self, name: str, n: int, dtype=np.uint32):
        """Allocates memory on the device using PyCUDA."""
        if name in self.device_ptrs:
            return self.device_ptrs[name]

        # Calculate the number of bytes needed
        nbytes = n * np.dtype(dtype).itemsize

        # Allocate memory on device using PyCUDA
        buf = cuda.mem_alloc(nbytes)
        # Store the device pointer
        self.device_ptrs[name] = buf
        # self.logger.debug(f"Allocated device buffer for {name} (n={n}, dtype={dtype})")
        return buf
    
    def upload_host_array_pycuda(self, name: str, host_arr: np.ndarray):
        """Uploads data from host (numpy) to device using PyCUDA."""
        n = host_arr.size
        dtype = host_arr.dtype
        dev = self.alloc_if_needed_pycuda(name, n, dtype=dtype)

        # Copy from host to device memory using PyCUDA
        nbytes = host_arr.nbytes
        cuda.memcpy_htod(dev, host_arr)

        # self.logger.debug(f"[MemoryManager] Uploaded '{name}' to device (size={n})")
        return dev

    def alloc_if_needed_cupy(self, name: str, n: int, dtype=np.uint32):
        """Allocates memory on the device using CuPy."""
        if name in self.device_ptrs:
            return self.device_ptrs[name]

        # Calculate the number of bytes needed
        dev_array = cp.zeros(n, dtype=dtype)
        self.device_ptrs[name] = dev_array
        # self.logger.debug(f"[CuPy] Allocated device array for {name} (n={n}, dtype={dev_array.dtype}, size_bytes={dev_array.nbytes})")
        return dev_array
    
    def upload_host_array_cupy(self, name: str, host_arr: np.ndarray):
        """Uploads data from host (numpy) to device using CuPy."""
        n = host_arr.size
        dtype = host_arr.dtype
        dev = self.alloc_if_needed_cupy(name, n, dtype=dtype)

        # Copy from host to device memory using CuPy
        dev.set(host_arr)

        # self.logger.debug(f"[CuPy] Uploaded '{name}' to device (size={n})")
        return dev


    def free_all(self):
        for k, v in list(self.device_ptrs.items()):
            try:
                # v.free()
                checkCudaErrors(driver.cuMemFree(v))
            except Exception:
                pass
            del self.device_ptrs[k]
        # self.device_ptrs.clear()
        torch.cuda.empty_cache()
        self.logger.info("freed all device buffers")
        
    @staticmethod
    def _torch_dtype(np_arr: np.ndarray) -> torch.dtype:
        """
        Convert NumPy dtype to torch dtype.
        """
        if np_arr.dtype == np.uint32:
            return torch.uint32
        if np_arr.dtype == np.float32:
            return torch.float32
        if np_arr.dtype == np.float64:
            return torch.float64
        raise TypeError(f"Unsupported dtype {np_arr.dtype}")
    
    @staticmethod
    def get_device_address(tensor: torch.Tensor) -> int:
        """
        Return the device pointer address (integer) for a torch tensor.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("get_device_address expects a torch.Tensor")
        return int(tensor.data_ptr())
    
