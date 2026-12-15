# schedulers/base_scheduler.py
from abc import ABC, abstractmethod
from typing import List
from utils.ir_types import IRInstruction
from utils.logger import default_logger
    
Kernel = List[IRInstruction]

class SchedulerBase(ABC):
    """
    Abstract scheduler interface.
    schedule(instrs) -> list of kernels, each kernel is list[instruction]
    """
    def __init__(self, logger=None):
        self.logger = logger or default_logger

    @abstractmethod
    def schedule(self, instrs: List[IRInstruction]) -> List[Kernel]:
        # raise NotImplementedError("Scheduler must implement schedule()")
        '''
        Abstract method to schedule instructions into kernels.
        '''
        pass
        

    def print_kernels(self, kernels):
        print("\n====== Baseline Kernels ======")
        total_instrs = sum(len(k) for k in kernels)
        if total_instrs > 1000:
            print(f"[baseline] skip kernel dump (total instructions={total_instrs}).")
            return
        for i, k in enumerate(kernels):
            print(f"\n-- Kernel #{i} -- ({len(k)} instructions)")
            for ins in k:
                print(f"  [{ins.idx:04d}] {ins.lhs} = {ins.rhs}")
