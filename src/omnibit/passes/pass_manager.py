# passes/pass_manager.py
from typing import List, Dict
from .base_pass import PassBase
from utils.logger import default_logger

class PassManager:
    def __init__(self, logger=None):
        self.passes: List[PassBase] = []
        self.logger = logger or default_logger

    def add_pass(self, p: PassBase):
        self.passes.append(p)
        self.logger.debug(f"Added pass: {p.name}")

    def run(self, instrs: List[object], context: Dict = None):
        if context is None:
            context = {}
        cur = instrs
        for p in self.passes:
            self.logger.info(f"Running pass: {p.name}")
            cur = p.apply(cur, context)
        return cur, context
