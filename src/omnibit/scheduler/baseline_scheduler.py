from typing import List
from utils.logger import default_logger
from scheduler.base_scheduler import SchedulerBase 
from scheduler.kernel_metrics import KernelMetricsReporter

class BaselineScheduler(SchedulerBase):
    def __init__(self, logger=None):
        super().__init__(logger=logger)
        self.logger = logger or default_logger
        self.metrics_reporter = KernelMetricsReporter(logger=self.logger)

    def schedule(self, instrs):
        """
        Baseline scheduling: each kernel contains exactly one instruction.
        Returns list of kernels, where each kernel is list[instruction].
        """
        kernels = [[inst] for inst in instrs]
        self.logger.info(f"BaselineScheduler produced {len(kernels)} kernels")
        try:
            self.metrics_reporter.collect(
                kernels=kernels,
                instrs=instrs,
                pdg_data=None,
                liveness_ctx=None,
                strategy="base_split_all",
            )
        except Exception as exc:
            self.logger.warn(f"BaselineScheduler metrics collection failed: {exc}")
        return kernels
