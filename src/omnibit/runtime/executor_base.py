from utils.logger import default_logger


class ExecutorBase:
    """
    Minimal common base for different executor implementations.
    """

    def __init__(self, logger=None):
        self.logger = logger or default_logger

    def run(self, *args, **kwargs):
        raise NotImplementedError("Executor subclasses must implement run()")
