# analysis/cfg.py
from typing import List, Dict, Set, Tuple
from collections import defaultdict
from utils.logger import default_logger

class CFGBuilder:
    """
    Build a Control Flow Graph (CFG) from a list of IRInstruction.
    Two output levels supported:
      - instr-level CFG: mapping instr_idx -> set(succ_instr_idx)
      - basic-block-level CFG: blocks list and block succ map (optional)

    For current Pablo IR (straight-line, no explicit branches), we will produce
    a deterministic sequential CFG: i -> i+1 for i < n-1, last -> {}.

    If IR later contains branch/goto/label constructs, extend _detect_control_flow
    to parse them and produce non-trivial CFG.
    """

    def __init__(self, logger=None):
        self.logger = logger or default_logger

    def build_instr_level_cfg(self, instrs: List[object]) -> Dict[int, Set[int]]:
        """
        Build instruction-level CFG succs:
          - default: sequential flow i -> i+1
        If instrs carry explicit control info (like .is_branch, .branch_targets),
        use that to create edges.
        """
        # --- 新增：保存指令，用于 export_dot() ---
        self.instrs = instrs
        
        n = len(instrs)
        # ensure idx fields
        idxs = [getattr(ins, "idx", i) for i, ins in enumerate(instrs)]
        # if idxs are not contiguous 0..n-1, map them to positions
        pos_of_idx = {idx: pos for pos, idx in enumerate(idxs)}
        succs: Dict[int, Set[int]] = defaultdict(set)

        # Use explicit branch info if provided on instruction objects
        for pos, ins in enumerate(instrs):
            idx = getattr(ins, "idx", pos)
            # If instruction explicitly declares branch targets, use them.
            # branch_targets can be a list/tuple or a single int.
            if getattr(ins, "is_branch", False):
                targets = getattr(ins, "branch_targets", None) or getattr(ins, "branch_target", None)
                if targets is None:
                    # treat as unconditional fallthrough if no explicit target given
                    pass
                else:
                    if isinstance(targets, (list, tuple, set)):
                        for t in targets:
                            # if t is label, caller should have resolved to idx already
                            succs[idx].add(t)
                    else:
                        succs[idx].add(targets)

            # default fallthrough to next instruction in program order (if exists)
            if pos < n - 1:
                next_idx = getattr(instrs[pos+1], "idx", pos+1)
                succs[idx].add(next_idx)
            else:
                # last instruction: succs[idx] may remain empty set
                succs.setdefault(idx, set())

        # convert defaultdict to normal dict
        return dict((k, set(v)) for k, v in succs.items())


    def build_basic_blocks(self, instrs: List[object]) -> Tuple[List[List[int]], Dict[int, Set[int]]]:
        """
        Partition instructions into basic blocks (list of lists of instr idx),
        and build block-level successor map (block index -> set(block indices)).

        For straight-line code, this will produce a single block with all instrs.
        """
        # Very simple splitter: split on explicit "is_block_start" or branch instructions if present.
        # Otherwise, single block.
        n = len(instrs)
        idxs = [getattr(ins, "idx", i) for i, ins in enumerate(instrs)]
        
        idx_set = set(idxs)
        leaders = set()
        if n == 0:
            return [], {}

        # first instruction is leader
        leaders.add(idxs[0])

        # find branch targets and next-of-branch leaders
        for pos, ins in enumerate(instrs):
            idx = getattr(ins, "idx", pos)
            if getattr(ins, "is_branch", False):
                targets = getattr(ins, "branch_targets", None) or getattr(ins, "branch_target", None)
                if targets is not None:
                    if isinstance(targets, (list, tuple, set)):
                        for t in targets:
                            if t in idx_set:
                                leaders.add(t)
                    else:
                        if targets in idx_set:
                            leaders.add(targets)
                # next instruction (fall-through) is leader if exists
                if pos + 1 < n:
                    leaders.add(getattr(instrs[pos+1], "idx", pos+1))

        # group into blocks by leaders, preserve program order
        blocks: List[List[int]] = []
        current_block: List[int] = []
        leader_set = set(leaders)
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            if idx in leader_set and current_block:
                blocks.append(current_block)
                current_block = []
            current_block.append(idx)
        if current_block:
            blocks.append(current_block)

        # build block successor map
        block_index_of = {}
        for bi, blk in enumerate(blocks):
            for node in blk:
                block_index_of[node] = bi

        block_succs: Dict[int, Set[int]] = defaultdict(set)
        for bi, blk in enumerate(blocks):
            last_idx = blk[-1]
            last_pos = pos_of_idx = None
            # try to find corresponding instruction object to read branch info
            # find instr by idx
            for ins in instrs:
                if getattr(ins, "idx", None) == last_idx:
                    last_ins = ins
                    break
            else:
                last_ins = None

            # branch edges
            if last_ins is not None and getattr(last_ins, "is_branch", False):
                targets = getattr(last_ins, "branch_targets", None) or getattr(last_ins, "branch_target", None)
                if targets is not None:
                    if isinstance(targets, (list, tuple, set)):
                        for t in targets:
                            if t in block_index_of:
                                block_succs[bi].add(block_index_of[t])
                    else:
                        if targets in block_index_of:
                            block_succs[bi].add(block_index_of[targets])
            # fallthrough
            if bi + 1 < len(blocks):
                block_succs[bi].add(bi + 1)

        return blocks, dict((k, set(v)) for k, v in block_succs.items())


    def export_dot(self, topo_order: List[int], succs: Dict[int, Set[int]]) -> str:
        lines = []
        lines.append("digraph CFG {")
        lines.append("  rankdir=TB;")
        lines.append("  node [shape=box, fontsize=10];")
        for idx in topo_order:
            # if idx not in self.nodes:
            #     continue
            # instr = str(self.nodes[idx].instr)
            instr = str(self.instrs[idx])
            instr = instr.replace('"', '\\"')  # escape quotes
            lines.append(f'  {idx} [label="{idx}: {instr}"];')

        if -1 in succs:
            lines.append('  "-1" [label="External Input", style=filled, fillcolor=lightgray];')

        for u, outs in succs.items():
            for v in outs:
                if v == -1:
                    continue
                lines.append(f"  {u} -> {v};")

        lines.append("}")
        return "\n".join(lines)

    def export_dot_file(self, filepath: str, topo_order: List[int], succs: Dict[int, Set[int]]):
        dot = self.export_dot(topo_order, succs)
        with open(filepath, "w") as f:
            f.write(dot)
        print(f"CFG DOT graph written to: {filepath}")
        
        
    def export_dot_bb(self, blocks: List[List[int]], block_succs: Dict[int, Set[int]]) -> str:
        lines = []
        lines.append("digraph CFG_BB {")
        lines.append("  rankdir=TB;")
        lines.append("  node [shape=box, fontsize=10];")

        for bi, blk in enumerate(blocks):
            label = "\\n".join(str(i) for i in blk)
            lines.append(f'  B{bi} [label="Block {bi}\\n{label}"];')

        for b, outs in block_succs.items():
            for o in outs:
                lines.append(f"  B{b} -> B{o};")

        lines.append("}")
        return "\n".join(lines)
    
    
    from graphviz import Source

    def export_pdf(self, filepath: str, topo_order, succs):
        dot = self.export_dot(topo_order, succs)
        src = Source(dot)
        pdf_bytes = src.pipe(format="pdf")
        with open(filepath, "wb") as f:
            f.write(pdf_bytes)
        print(f"CFG PDF written to: {filepath}")
        