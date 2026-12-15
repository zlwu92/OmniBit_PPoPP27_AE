import time
from contextlib import contextmanager
from typing import Dict
import pandas as pd
from datetime import datetime
import os
import torch


try:
    # optional: cuda-python available
    from cuda.bindings import driver
    HAS_CUDA = True
except Exception:
    HAS_CUDA = False

class Timer:
    def __init__(self):
        self._times = {}
        self._method_times = {}  # Store accumulated times for each method

    def start(self, name: str):
        rec = self._times.setdefault(name, {"acc":0.0, "start":None})
        if rec["start"] is None:
            rec["start"] = time.perf_counter()

    def stop(self, name: str):
        rec = self._times.get(name)
        if not rec or rec["start"] is None:
            return 0.0
        elapsed = time.perf_counter() - rec["start"]
        rec["acc"] += elapsed
        rec["start"] = None
        return elapsed

    def elapsed(self, name: str):
        rec = self._times.get(name)
        return rec["acc"] if rec else 0.0

    @contextmanager
    def time_block(self, name: str):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)
            
    @contextmanager
    def time_block1(self, name: str, cuda_sync: bool = False):
        """
        Context-managed timing block.

        Args:
            name: timer name
            cuda_sync: if True, synchronize GPU before and after (cuCtxSynchronize)
        """
        if cuda_sync and HAS_CUDA:
            try:
                driver.cuCtxSynchronize()
            except Exception:
                pass
        self.start(name)
        try:
            yield
        finally:
            if cuda_sync and HAS_CUDA:
                try:
                    driver.cuCtxSynchronize()
                except Exception:
                    pass
            self.stop(name)
            
            
    class TimerContextManager:
        def __init__(self, store, method: str, name="unnamed"):
            self.store = store
            self.method = method
            self.name = name

        def __enter__(self):
            torch.cuda.synchronize()
            self.start_time = time.perf_counter() * 1000 # milliseconds
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            torch.cuda.synchronize()
            self.end_time = time.perf_counter() * 1000 # milliseconds
            self.duration = self.end_time - self.start_time
            self.store.add_timing(self.method, self.name, self.duration)

    def time(self, method: str, name="unnamed"):
        return Timer.TimerContextManager(self, method, name)
            
    
    def add_timing(self, method: str, name: str, duration: float):
        """
        Adds timing for a specific method and name.
        Accumulates time and calculates average for each unique method-name pair.
        """
        if method not in self._method_times:
            self._method_times[method] = {}

        method_data = self._method_times[method]
        
        if name not in method_data:
            method_data[name] = {"total_time": 0.0, "count": 0, "avg_time": 0.0}

        # Update total time, count and average
        method_data[name]["total_time"] += duration
        method_data[name]["count"] += 1
        method_data[name]["avg_time"] = method_data[name]["total_time"] / method_data[name]["count"]

    def get_timing(self, method: str, name: str):
        """
        Retrieve total and average time for a specific method-name pair.
        """
        if method in self._method_times and name in self._method_times[method]:
            return self._method_times[method][name]
        return {"total_time": 0.0, "count": 0, "avg_time": 0.0}
    
    
    def cuda_event_timing(self, func, *args, **kwargs):
        """
        Measure true GPU kernel time using CUDA events.

        Example:
            t = timer.cuda_event_timing(lambda: backend.launch(meta, var_map, n))
            print("GPU kernel time (ms):", t)
        """
        if not HAS_CUDA:
            raise RuntimeError("CUDA driver not available for event timing")

        start = driver.cuEventCreate(0)[1]
        end = driver.cuEventCreate(0)[1]
        driver.cuEventRecord(start, 0)
        func(*args, **kwargs)
        driver.cuEventRecord(end, 0)
        driver.cuEventSynchronize(end)
        ms = driver.cuEventElapsedTime(start, end)[1]
        driver.cuEventDestroy(start)
        driver.cuEventDestroy(end)
        return ms / 1000.0  # return seconds


# default timer instance
default_timer = Timer()
