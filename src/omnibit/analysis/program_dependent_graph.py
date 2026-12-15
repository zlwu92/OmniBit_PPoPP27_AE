# analysis/pdg.py
from typing import List, Dict, Set, Tuple, Optional
from collections import defaultdict, deque  # CHANGED: added deque for topo sort
from pathlib import Path
from utils.ir_types import IRInstruction, OpType
from utils.logger import default_logger
import re
import os

IDENT_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\b')


class PDGNode:
    """
    Node in Program Dependence Graph.
    Stores:
        - instr: original IRInstruction
        - idx: instruction index
        - preds: predecessor node indices
        - succs: successor node indices
        - defs: list of defined variables
        - uses: list of used variables
    """
    def __init__(self, instr: IRInstruction):
        self.instr = instr
        self.idx = instr.idx
        self.preds: Set[int] = set()
        self.succs: Set[int] = set()
        self.defs: List[str] = list(getattr(instr, 'defs', []))
        self.uses: List[str] = list(getattr(instr, 'uses', []))
        
        
class PDGBuilder:
    """
    Build a Program Dependence Graph (data dependencies only for now)
    from a list of IRInstruction objects (with fields: lhs, rhs, idx).
    Returns:
      - succs: Dict[int, Set[int]]  (def idx -> set of consumer idxs)
      - preds: Dict[int, Set[int]]  (ins idx -> set of def idxs it depends on)
      - def_map: Dict[str,int]       (var -> last defining instr idx)
      - uses_map: Dict[int, List[str]] (instr idx -> list of used variable names)
      
    Build Program Dependence Graph (PDG = DDG + control edges).

    build(instrs, cfg_succs=None) -> (succs, preds, def_map, uses_by_idx, uses_by_var, topo_order, csr)
      - If cfg_succs provided, control edges are added:
        For each instr i that is a block-end in CFG, add edge i -> first_instr_of_successor_block
        (caller must provide cfg in instr-level form or basic-block mapping resolved).
    """
    
    IDENT_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]*)\b')
    
    
    def __init__(self, logger=None):
        self.logger = logger or default_logger
        self.nodes: Dict[int, PDGNode] = {}

    def _extract_defs_uses(self, inst: IRInstruction) -> Tuple[Set[str], Set[str]]:
        """Extract defs/uses from IRInstruction"""
        defs = {inst.lhs} if inst.lhs else set()
        uses = set()
        for m in PDGBuilder.IDENT_RE.finditer(inst.rhs):
            tok = m.group(1)
            if tok in ('pablo','Advance','MatchStar','and','or','not','true','false'):
                continue
            if tok.isdigit():
                continue
            if tok != inst.lhs:
                uses.add(tok)
        return defs, uses
    
    def _extract_uses(self, ins_rhs: str, lhs_name: str) -> List[str]:
        uses = []
        for m in IDENT_RE.finditer(ins_rhs or ""):
            tok = m.group(1)
            if tok in ('pablo', 'Advance', 'MatchStar', 'and', 'or', 'not', 'true', 'false', '?'):
                continue
            if tok.isdigit():
                continue
            # skip if token equals lhs (treat as use of prior version, but that's okay)
            # if tok == lhs_name:
            #     uses.append(tok)
            # else:
            uses.append(tok)
        # dedupe preserving order
        seen = set(); out = []
        for u in uses:
            if u in seen:
                continue
            seen.add(u); out.append(u)
        return out
    

    def build(self, instrs: List[object], cfg_succs: Dict[int, Set[int]] = None) -> Tuple[
            Dict[int, Set[int]],
            Dict[int, Set[int]],
            Dict[str,int],
            Dict[int, List[str]],
            Dict[str, List[int]],
            List[int],
            Dict[str, object]
        ]:
        
        n = len(instrs)
        # PDG storage
        succs: Dict[int, Set[int]] = defaultdict(set)
        preds: Dict[int, Set[int]] = defaultdict(set)
        def_map: Dict[str, int] = {}           # final definitions
        uses_by_idx: Dict[int, List[str]] = {}
        uses_by_var: Dict[str, List[int]] = defaultdict(list)

        # -----------------------------
        # 1) 构建 node, defs, uses
        # -----------------------------
        self.nodes = {}
        for i, ins in enumerate(instrs):
            ins.idx = getattr(ins, "idx", i)

            defs, uses = self._extract_defs_uses(ins)
            ins.defs = list(defs)
            ins.uses = list(uses)

            node = PDGNode(ins)
            self.nodes[ins.idx] = node

            uses_by_idx[ins.idx] = node.uses
            for u in node.uses:
                uses_by_var[u].append(ins.idx)

            for d in node.defs:
                def_map[d] = ins.idx  # last definition wins

        # -----------------------------
        # 2) 第二遍: 构建真实 PDG 边
        #  current_def 用于追踪最近的 def
        # -----------------------------
        current_def: Dict[str, int] = {}

        for idx in range(n):
            node = self.nodes[idx]

            # 每个使用的变量
            for v in node.uses:
                if v in current_def:
                    d = current_def[v]      # 最近的定义
                    node.preds.add(d)
                    self.nodes[d].succs.add(idx)

                    preds[idx].add(d)
                    succs[d].add(idx)
                else:
                    # external input
                    node.preds.add(-1)
                    preds[idx].add(-1)
                    succs[-1].add(idx)

            # 更新当前定义
            for d in node.defs:
                current_def[d] = idx
                def_map[d] = idx

        # incorporate control edges if cfg provided
        if cfg_succs:
            # cfg_succs is instr-level succ mapping: for each instr idx -> set(successor_instr_idx)
            # we consider these control successors as additional PDG edges.
            for u, outs in cfg_succs.items():
                for v in outs:
                    if v is None:
                        continue
                    # Add control edge u -> v
                    succs[u].add(v)
                    preds[v].add(u)
                    # update node structures if present
                    if u in self.nodes:
                        self.nodes[u].succs.add(v)
                    if v in self.nodes:
                        self.nodes[v].preds.add(u)

        # 确保所有节点在 succs/preds 中有 entry
        for idx in range(n):
            succs.setdefault(idx, set())
            preds.setdefault(idx, set())
            
        topo_order = self._topo_sort_kahn(n, preds, succs)

        csr = self._build_csr(succs, topo_order)

        self.succs = succs
        self.preds = preds
        self.def_map = def_map
        self.uses_by_idx = uses_by_idx
        self.uses_by_var = uses_by_var

        # advance nodes (可选)
        self.advance_inst_indices = {
            idx for idx, node in self.nodes.items()
            if ("Advance" in str(node.instr.rhs)) or ("MatchStar" in str(node.instr.rhs))
        }

        self.logger.debug(f"PDG built: defs={len(def_map)}, nodes={n}, edges={sum(len(s) for s in succs.values())}")
        
        return dict(succs), dict(preds), dict(def_map), dict(uses_by_idx), dict(uses_by_var), topo_order, csr


    def _topo_sort_kahn(self, n: int, preds: Dict[int, Set[int]], succs: Dict[int, Set[int]]) -> List[int]:
        """
        Kahn's algorithm for topological sort. If cycles exist, append remaining nodes
        deterministically (sorted) so returned list always has length n.
        """
        indeg = {i: 0 for i in range(n)}
        for node in range(n):
            ps = preds.get(node, set())
            indeg[node] = len([p for p in ps if p != -1])

        q = deque([i for i in range(n) if indeg[i] == 0])
        topo = []

        while q:
            u = q.popleft()
            topo.append(u)
            for v in succs.get(u, []):
                if v == -1:
                    continue
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        # if there are remaining nodes (cycle), append them sorted to keep deterministic order
        if len(topo) < n:
            remaining = [i for i in range(n) if i not in set(topo)]
            remaining.sort()
            topo.extend(remaining)

        return topo


    def _build_csr(self, succs: Dict[int, Set[int]], topo_order: List[int]) -> Dict[str, object]:
        """
        Build CSR-like adjacency lists in the order of topo_order.
        Returns dict with 'row_ptr', 'col_idx', 'order', 'idxmap'.
        'col_idx' stores successor positions in topo ordering (mapped via idxmap).
        """
        index_map = {node: pos for pos, node in enumerate(topo_order)}
        row_ptr: List[int] = [0]
        col_idx: List[int] = []

        for node in topo_order:
            succ_list = sorted([s for s in succs.get(node, []) if s >= 0])
            mapped = [index_map[s] for s in succ_list if s in index_map]
            col_idx.extend(mapped)
            row_ptr.append(len(col_idx))

        return {
            "row_ptr": row_ptr,
            "col_idx": col_idx,
            "order": topo_order,
            "idxmap": index_map,
        }


    # helper queries
    @staticmethod
    def backward_slice(preds: Dict[int, Set[int]], def_map: Dict[str,int], targets: List[str]) -> Set[int]:
        """
        Given targets (variable names), return set of instruction indices that influence them.
        """
        from collections import deque
        q = deque()
        visited = set()
        for t in targets:
            if t in def_map:
                idx = def_map[t]
                q.append(idx)
                visited.add(idx)
        while q:
            u = q.popleft()
            for p in preds.get(u, []):
                if p == -1:
                    continue
                if p not in visited:
                    visited.add(p)
                    q.append(p)
        return visited

    @staticmethod
    def forward_slice(succs: Dict[int, Set[int]], start_instrs: List[int]) -> Set[int]:
        """
        Given start instruction indices, return all instructions influenced by them.
        """
        from collections import deque
        q = deque()
        visited = set()

        # 初始化队列
        for s in start_instrs:
            q.append(s)
            visited.add(s)

        # BFS
        while q:
            u = q.popleft()
            for v in succs.get(u, []):
                if v == -1:
                    continue
                if v not in visited:
                    visited.add(v)
                    q.append(v)

        return visited


    # Helper queries
    def depends_on_inst(self, src_idx: int, target_idx: int) -> bool:
        """是否 src 指令 通过 RAW/WAR/WAW 传递依赖于 target 指令"""
        # DFS backward using preds
        visited = set()
        stack = [src_idx]
        while stack:
            x = stack.pop()
            if x == target_idx:
                return True
            for p in self.preds.get(x, []):
                if p not in visited:
                    visited.add(p)
                    stack.append(p)
        return False

    def depends_on_var(self, src_idx: int, var: str) -> bool:
        """src 指令是否直接或间接依赖指定变量"""
        if var not in self.def_map:
            return False
        def_idx = self.def_map[var]
        return self.depends_on_inst(src_idx, def_idx)

    def depends_on_advance(self, src_idx: int) -> bool:
        """src 指令是否 transitively 依赖一个 Advance/MatchStar"""
        for adv_idx in self.advance_inst_indices:
            if self.depends_on_inst(src_idx, adv_idx):
                return True
        return False


    def build_dependency_chain(self, src_idx: int, direction: str = "backward") -> Set[int]:
        """
        General dependency-chain (slicing):
            backward: follow preds
            forward: follow succs
        """
        visited = set()
        stack = [src_idx]

        while stack:
            current_idx = stack.pop()
            if current_idx in visited:
                continue
            visited.add(current_idx)

            if direction == "backward":
                for pred in self.preds.get(current_idx, []):
                    if pred != -1 and pred not in visited:
                        stack.append(pred)

            if direction == "forward":
                for succ in self.succs.get(current_idx, []):
                    if succ != -1 and succ not in visited:
                        stack.append(succ)

        return visited

    def _is_cc_node(self, idx: int) -> bool:
        node = self.nodes.get(idx)
        if not node:
            return False
        lhs = getattr(node.instr, "lhs", "")
        return isinstance(lhs, str) and lhs.startswith("CC__")
    
    def _format_node_label(self, idx: int) -> str:
        node = self.nodes.get(idx)
        if not node:
            return str(idx)
        lhs = getattr(node.instr, "lhs", "")
        rhs = getattr(node.instr, "rhs", "")
        if lhs and rhs:
            text = f"{idx}: {lhs} = {rhs}"
        elif lhs:
            text = f"{idx}: {lhs}"
        else:
            text = f"{idx}: {rhs}"
        return text.replace('"', '\\"')
    
    def export_cc_dependency_pdf(self, filepath: str = "cc_dependency_graph") -> None:
        """
        Export a global graph that only contains CC__ outputs and the instructions
        that depend on them (forward slice).
        """
        cc_indices = [idx for idx, node in self.nodes.items() if self._is_cc_node(idx)]
        if not cc_indices:
            self.logger.warn("No CC__ nodes found; skipping CC dependency export.")
            return
        sub_nodes = set()
        for idx in cc_indices:
            sub_nodes.add(idx)
            sub_nodes.update(self.build_dependency_chain(idx, "forward"))

        lines = []
        lines.append("digraph PDG_CC {")
        lines.append('  rankdir=TB;')
        lines.append('  node [shape=box, fontsize=9];')

        for nid in sorted(sub_nodes):
            color = "lightsalmon" if self._is_cc_node(nid) else "lightgrey"
            label = self._format_node_label(nid)
            lines.append(f'  {nid} [label="{label}", style=filled, fillcolor={color}];')

        for u in sub_nodes:
            for v in self.succs.get(u, []):
                if v in sub_nodes:
                    lines.append(f"  {u} -> {v};")

        lines.append("}")
        output_dir = Path(".pdf")
        output_dir.mkdir(parents=True, exist_ok=True)
        dot_path = output_dir / f"{filepath}.dot"
        pdf_path = output_dir / f"{filepath}.pdf"
        with open(dot_path, "w") as f:
            f.write("\n".join(lines))
        os.system(f'dot -Tpdf -Gdpi=300 "{dot_path}" -o "{pdf_path}"')
        print(f"[PDG CC dependency] PDF written to: {pdf_path}")

    def get_instruction_slice(self, instr_idx: int, direction: str = "backward") -> Set[int]:
        return self.build_dependency_chain(instr_idx, direction)

    def forward_slice(self, instr_idx: int) -> Set[int]:
        return self.get_instruction_slice(instr_idx, direction="forward")

    def backward_slice(self, instr_idx: int) -> Set[int]:
        return self.get_instruction_slice(instr_idx, direction="backward")
    


    def print_pdg(self, topo_order: List[int], succs: Dict[int, Set[int]], to_file: bool = True, path: str = "logs/pdg_dump.log"):
        """
        Pretty-print PDG; if to_file=True, dump to 'path' in addition to stdout.
        """
        lines = []
        lines.append("==== Program Dependence Graph (Topological Order) ====")

        # External input (-1) if present
        if -1 in succs:
            lines.append("Node -1:  <External Input>")
            outs = sorted(succs[-1])
            if outs:
                lines.append("  Successors:")
                for v in outs:
                    if v in self.nodes:
                        lines.append(f"    -> {v}: {self.nodes[v].instr}")
                    else:
                        lines.append(f"    -> {v}")
            lines.append("")

        # Normal nodes in topo order
        for idx in topo_order:
            if idx not in self.nodes:
                continue

            node = self.nodes[idx]
            instr = node.instr

            lines.append(f"Node {idx}:")
            lines.append(f"  Instr: {instr}")

            # DEF / USE
            if node.defs:
                lines.append(f"  Defs: {node.defs}")
            if node.uses:
                lines.append(f"  Uses: {node.uses}")

            # Preds
            preds_list = sorted(node.preds)
            if not preds_list:
                lines.append("  Preds: <none>")
            else:
                lines.append("  Preds:")
                for p in preds_list:
                    if p == -1:
                        lines.append("    <- -1: <External Input>")
                    else:
                        lines.append(f"    <- {p}: {self.nodes[p].instr}")

            # Succs
            succ_list = sorted(node.succs)
            if not succ_list:
                lines.append("  Succs: <none>")
            else:
                lines.append("  Succs:")
                for s in succ_list:
                    if s in self.nodes:
                        lines.append(f"    -> {s}: {self.nodes[s].instr}")
                    else:
                        lines.append(f"    -> {s}")

            lines.append("")

        output = "\n".join(lines)
        if to_file:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(output, encoding="utf-8")
        else:
            print(output)


    def export_dot(self, topo_order: List[int], succs: Dict[int, Set[int]]) -> str:
        """
        Produce DOT graph string.
        """
        lines = []
        lines.append("digraph PDG {")
        lines.append("  rankdir=TB;")
        lines.append("  node [shape=box, fontsize=10];")

        # Nodes (topo order)
        for idx in topo_order:
            if idx not in self.nodes:
                continue
            label = self._format_node_label(idx)
            lines.append(f'  {idx} [label="{label}"];')

        # External input node -1 (if exists)
        if -1 in succs:
            lines.append('  "-1" [label="External Input", style=filled, fillcolor=lightgray];')

        # Edges
        for u, outs in succs.items():
            for v in outs:
                if v == -1:
                    continue
                lines.append(f"  {u} -> {v};")

        lines.append("}")
        return "\n".join(lines)

    
    def export_subgraph_pdf(self, focus_idx: int, filepath: str,
                        mode: str = "both"):
        """
        导出只包含与 focus_idx 相关的子图。
        
        mode:
            - "backward" : 只显示支配 focus_idx 的节点
            - "forward"  : 只显示被 focus_idx 支配的节点
            - "both"     : backward ∪ forward
        """

        # ----------- 1. 找到相关节点 ----------
        cc_focus = self._is_cc_node(focus_idx)
        effective_mode = "forward" if cc_focus else mode

        if effective_mode == "backward":
            sub_nodes = self.build_dependency_chain(focus_idx, "backward")

        elif effective_mode == "forward":
            sub_nodes = self.build_dependency_chain(focus_idx, "forward")

        else:  # both
            bw = self.build_dependency_chain(focus_idx, "backward")
            fw = self.build_dependency_chain(focus_idx, "forward")
            sub_nodes = bw | fw

        # 保证包含焦点节点
        sub_nodes.add(focus_idx)

        # ----------- 2. 构造 dot ----------
        lines = []
        lines.append("digraph PDG_Sub {")
        lines.append('  rankdir=TB;')
        lines.append('  node [shape=box, fontsize=10];')

        # 节点颜色:
        #   focus = red
        #   others = lightblue
        for nid in sorted(sub_nodes):
            color = "red" if nid == focus_idx else "lightblue"
            label = self._format_node_label(nid)
            lines.append(f'  {nid} [label="{label}", style=filled, fillcolor={color}];')

        # 边
        for u in sub_nodes:
            for v in self.succs.get(u, []):
                if v in sub_nodes:
                    lines.append(f"  {u} -> {v};")

        lines.append("}")

        output_dir = Path(".pdf")
        output_dir.mkdir(parents=True, exist_ok=True)
        base_name = Path(filepath).name
        dot_path = output_dir / f"{base_name}.dot"
        pdf_path = output_dir / f"{base_name}.pdf"

        with open(dot_path, "w") as f:
            f.write("\n".join(lines))

        print(f"[PDG subgraph] dot written to: {dot_path}")

        # ----------- 3. 高分辨率 PDF ------------
        # dpi=300 对复杂图已经相当清晰
        os.system(f'dot -Tpdf -Gdpi=300 "{dot_path}" -o "{pdf_path}"')
        print(f"[PDG subgraph] PDF written to: {pdf_path}")
