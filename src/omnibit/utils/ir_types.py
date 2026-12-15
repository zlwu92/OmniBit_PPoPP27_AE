from typing import NamedTuple, List, Set
from enum import Enum
import re

class OpType(Enum):
    """Pablo IR 支持的操作类型。"""
    ASSIGN = 'ASSIGN'           # 简单赋值 (e.g., a = b)
    UNARY = 'NOT'               # 一元操作 (e.g., not_4 = ~basis3)
    BINARY = 'BINARY'           # 二元操作 (e.g., or_ = basis6 | basis7)
    TERNARY_SEL = 'TERNARY_SEL' # 三目选择 (e.g., sel = (c ? t : f))
    ADVANCE = 'ADVANCE'         # Pablo 特有操作 (pablo.Advance) - 调度断点
    MATCH_STAR = 'MATCH_STAR'   # Pablo 特有操作 (pablo.MatchStar) - 调度断点
    BRANCH = 'BRANCH'           # future branch support


class IRInstruction:
    def __init__(self, lhs: str, rhs: str, idx: int):
        self.lhs = lhs
        self.rhs = rhs
        self.idx = idx
        
        # NEW: classify operation
        self.op_type = IRInstruction.classify_op(rhs)
        self.op_detail = IRInstruction.classify_op_detail(rhs)

        # NEW: compute defs / uses
        self.defs: Set[str] = set([lhs]) if lhs else set()
        # NOTE: keep old uses init for reference; we now align uses with inputs.
        # self.uses: Set[str] = set(VAR_RE.findall(rhs))
        self.inputs: List[str] = self._extract_inputs(rhs, lhs)
        self.uses: Set[str] = set(self.inputs)

        # NEW: branch fields (future use)
        self.is_branch = False
        self.branch_target = None
        
    def __repr__(self):
        # return f"IRInstruction({self.idx}: {self.lhs} = {self.rhs})"
        attrs = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"IRInstruction({attrs})"
    
    def classify_op(rhs: str) -> OpType:
        if '?' in rhs and ':' in rhs:
            return OpType.TERNARY_SEL
        if 'pablo.Advance' in rhs:
            return OpType.ADVANCE
        if 'pablo.MatchStar' in rhs:
            return OpType.MATCH_STAR
        if '~' in rhs:
            return OpType.UNARY
        if '&' in rhs or '|' in rhs:
            return OpType.BINARY
        # default to ASSIGN
        return OpType.ASSIGN

    @staticmethod
    def classify_op_detail(rhs: str) -> str:
        if rhs is None:
            return "UNKNOWN"
        if 'pablo.MatchStar' in rhs:
            return "MATCHSTAR"
        if 'pablo.Advance' in rhs:
            return "ADVANCE"
        if '?' in rhs and ':' in rhs:
            return "SEL"
        has_and = '&' in rhs
        has_or = '|' in rhs
        if has_and and has_or:
            return "BOTH"
        if has_and:
            return "AND"
        if has_or:
            return "OR"
        if '~' in rhs:
            return "NOT"
        return "ASSIGN"

    @staticmethod
    def _extract_inputs(rhs: str, lhs: str) -> List[str]:
        tokens: List[str] = []
        if not rhs:
            return tokens
        for match in VAR_RE.finditer(rhs):
            tok = match.group(0)
            if lhs and tok == lhs:
                continue
            if tok in {"pablo", "Advance", "MatchStar"}:
                continue
            if tok not in tokens:
                tokens.append(tok)
        return tokens

VAR_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
