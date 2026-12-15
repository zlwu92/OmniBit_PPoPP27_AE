# passes/base_pass.py
from typing import List, Dict
from utils.logger import default_logger

class PassBase:
    """
    Base class for transformation/analysis pass.
    Subclasses implement apply(instrs, context) -> instrs (possibly modified)
    context is a dict that can hold PDG/Liveness etc.
    """
    def __init__(self, name: str, logger=None):
        self.name = name
        self.logger = logger or default_logger

    def apply(self, instrs: List[object], context: Dict) -> List[object]:
        raise NotImplementedError("Pass must implement apply()")
