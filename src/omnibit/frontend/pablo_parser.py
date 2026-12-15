import re
from pathlib import Path
from typing import List
from utils.ir_types import IRInstruction
from utils.logger import default_logger

class PabloParser:
    ASSIGN_RE = re.compile(r'^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$')

    def __init__(self, logger=None):
        self.logger = logger or default_logger

    def parse(self, path: str) -> List[IRInstruction]:
        p = Path(path)
        lines = p.read_text().splitlines()
        instrs = []
        idx = 0
        for ln in lines:
            s = ln.strip()
            if not s or s.startswith('#'):
                continue
            m = PabloParser.ASSIGN_RE.match(s)
            if not m:
                self.logger.debug(f"Skipping unrecognized line: {s}")
                continue
            lhs = m.group(1)
            rhs = m.group(2).rstrip(';').strip()
            # Pablo Select is a bitwise select, not the scalar C++ conditional.
            # Lower the simple ternary form before the common IR path so that
            # generated kernels preserve per-bit semantics.
            if '?' in rhs:
                select = re.fullmatch(r'\(\s*(\w+)\s*\?\s*(\w+)\s*:\s*(\w+)\s*\)', rhs)
                if not select:
                    raise ValueError(f'Unsupported Pablo Select expression: {rhs}')
                cond, yes, no = select.groups()
                rhs = f'(({cond} & {yes}) | ((~{cond}) & {no}))'
            instrs.append(IRInstruction(lhs, rhs, idx))
            idx += 1
        self.logger.info(f"Parsed {len(instrs)} instructions from {path}")
        return instrs
