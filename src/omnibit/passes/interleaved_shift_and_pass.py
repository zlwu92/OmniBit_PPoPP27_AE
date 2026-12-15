from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set
import re

from passes.base_pass import PassBase
from utils.ir_types import IRInstruction
from analysis.program_dependent_graph import PDGBuilder
from analysis.control_flow_graph import CFGBuilder
from analysis.liveness import LivenessAnalyzer


class InterleavedShiftAndRewritePass(PassBase):
    """
    Identify chains of the form:
      R1 = (Input >> 1) & M1
      R2 = (R1    >> 1) & M2
      ...
      Rk = (R{k-1} >> 1) & Mk
    Rewrite into a set of Advance() instructions and a single AND reduction.
    Rewritten form (for chain length k):
      R_k = Advance(Input, k) & Advance(M_1, k-1) & ... & Advance(M_{k-1}, 1) & M_k
    """

    SHIFT_AND_RE = re.compile(
        r"^\s*\(?\s*(?P<prev>[A-Za-z_][A-Za-z0-9_]*)\s*>>\s*(?P<shift>\d+)\s*\)?"
        r"\s*&\s*\(?\s*(?P<mask>[A-Za-z_][A-Za-z0-9_]*)\s*\)?\s*$"
    )
    ADV_RE = re.compile(
        r"pablo\.Advance\s*\(\s*(?P<arg>[A-Za-z_][A-Za-z0-9_]*)\s*,\s*(?P<shift>\d+)\s*\)"
    )
    AND_RE = re.compile(
        r"^\s*\(?\s*(?P<a>[A-Za-z_][A-Za-z0-9_]*)\s*\)?\s*&\s*\(?\s*(?P<b>[A-Za-z_][A-Za-z0-9_]*)\s*\)?\s*$"
    )

    def __init__(
        self,
        logger=None,
        min_chain_len: int = 2,
        log_path: str = "logs/interleaved_chain_rewrite.log",
    ):
        super().__init__(name="interleaved_shift_and", logger=logger)
        self.min_chain_len = min_chain_len
        self.log_path = Path(log_path)

    def apply(
        self, instrs: List[object], context: Dict
    ) -> Tuple[List[object], tuple, dict, List[List[object]]]:
        if "pdg" not in context:
            self.logger.warn("[InterleavedShiftAnd] expected 'pdg' in context.")
        pdg_tuple = context.get("pdg")
        if isinstance(pdg_tuple, tuple) and len(pdg_tuple) >= 6:
            succs, preds, _, _, _, topo_order, *_ = pdg_tuple
            self._dump_pdg_topo(
                topo_order,
                preds,
                succs,
                instrs,
                log_path="logs/interleaved_chain_rewrite_pdg_before.log",
            )

        if isinstance(pdg_tuple, tuple) and len(pdg_tuple) >= 6:
            succs, preds, _, _, _, topo_order, *_ = pdg_tuple
            chain_infos = self._find_chains_with_pdg(instrs, succs, topo_order)
        else:
            chain_infos = self._find_chains_legacy(instrs)
        if not chain_infos:
            self._dump_log(["[InterleavedShiftAnd] no eligible chains found."])
            context["interleaved_chain_stats"] = {
                "count": 0,
                "lengths": [],
                "max_len": 0,
            }
            kernel_list = [list(instrs)]
            context["interleaved_kernel_list"] = kernel_list
            context["interleaved_instrs"] = list(instrs)
            return instrs, pdg_tuple, context.get("live_ctx", {}), kernel_list

        next_idx = -2
        skip_positions = set()
        keep_positions = set()
        chain_end_map: Dict[int, List[IRInstruction]] = {}
        chain_partial_map: Dict[int, List[IRInstruction]] = {}
        log_lines: List[str] = []
        include_partial_chains = not bool(context.get("partial_chain_as_non_chain", True))
        partial_chain_infos: List[Dict[str, Any]] = []
        partial_chain_targets: Set[str] = set()
        partial_chain_lhs: Set[str] = set()
        self.logger.info(f"[InterleavedShiftAnd] include_partial_chains={include_partial_chains}")
        log_lines.append(
            f"[InterleavedShiftAnd] include_partial_chains={include_partial_chains}"
        )
        for info in chain_infos:
            chain_pos = info["positions"]
            base = info["base"]
            masks = info["masks"]
            target = info["target"]
            log_lines.append(
                f"[InterleavedShiftAnd] include_partial_chains={include_partial_chains}"
            )
            log_lines.append(
                f"[InterleavedShiftAnd] chain len={len(chain_pos)} base={base} target={target}"
            )
            for pos in chain_pos:
                ins = instrs[pos]
                log_lines.append(
                    f"  [{getattr(ins, 'idx', 0):04d}] {getattr(ins, 'lhs', '')} = {getattr(ins, 'rhs', '')}"
                )
            log_lines.append(
                f"  [chain-debug] target={target} chain_pos={chain_pos}"
            )
            if chain_pos:
                last_pos = chain_pos[-1]
                if 0 <= last_pos < len(instrs):
                    last_ins = instrs[last_pos]
                    log_lines.append(
                        f"  [chain-debug] last_pos={last_pos} idx={getattr(last_ins, 'idx', None)} lhs={getattr(last_ins, 'lhs', '')}"
                    )
                else:
                    log_lines.append(
                        f"  [chain-debug] last_pos={last_pos} out_of_range"
                    )
            # If any chain-produced lhs is used outside the chain, rewrite a partial chain for it.
            chain_lhs_by_pos = {
                pos: getattr(instrs[pos], "lhs", "") for pos in chain_pos
            }
            chain_lhs_to_pos = {
                lhs: pos for pos, lhs in chain_lhs_by_pos.items() if lhs
            }
            chain_lhs = set(chain_lhs_to_pos.keys())
            adv_lhs_to_input: Dict[str, str] = {}
            adv_lhs_to_meta: Dict[str, Tuple[str, int]] = {}
            for pos in chain_pos:
                ins = instrs[pos]
                adv_meta = self._parse_advance(getattr(ins, "rhs", ""))
                if adv_meta:
                    adv_arg, adv_shift = adv_meta
                    lhs = getattr(ins, "lhs", "")
                    if lhs:
                        adv_lhs_to_input[lhs] = adv_arg
                        adv_lhs_to_meta[lhs] = (adv_arg, adv_shift)
            external_uses: Set[str] = set()
            if chain_lhs:
                ident_re = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
                for out_pos, out_ins in enumerate(instrs):
                    if out_pos in chain_pos:
                        continue
                    rhs = getattr(out_ins, "rhs", "") or ""
                    idents = [
                        t for t in ident_re.findall(rhs)
                        if t not in ("pablo", "Advance", "MatchStar", "Match")
                    ]
                    for t in idents:
                        if t in chain_lhs:
                            external_uses.add(t)
            partial_targets = set(external_uses)
            for adv_lhs, adv_arg in adv_lhs_to_input.items():
                if adv_lhs in external_uses and adv_arg in chain_lhs:
                    partial_targets.add(adv_arg)
            external_advs = [lhs for lhs in adv_lhs_to_meta.keys() if lhs in external_uses]

            lhs_to_step: Dict[str, int] = {}
            step = 0
            for pos in chain_pos:
                ins = instrs[pos]
                if self._parse_and(getattr(ins, "rhs", "")):
                    step += 1
                    lhs = getattr(ins, "lhs", "")
                    if lhs:
                        lhs_to_step[lhs] = step

            new_instrs: List[IRInstruction] = []
            and_terms: List[str] = []

            # Partial rewrites for chain nodes used outside (excluding final target).
            partial_instrs: List[IRInstruction] = []
            partial_targets_list: List[str] = []
            for lhs, step_idx in lhs_to_step.items():
                if lhs == target or lhs not in partial_targets:
                    continue
                partial_targets_list.append(lhs)
                # Build terms for this partial length.
                partial_terms: List[str] = []
                adv_base_name = f"{lhs}_adv_base_{base}_{step_idx}"
                adv_base_ins = IRInstruction(
                    adv_base_name,
                    f"pablo.Advance({base}, {step_idx})",
                    next_idx,
                )
                setattr(adv_base_ins, "original_idx", next_idx)
                partial_instrs.append(adv_base_ins)
                next_idx -= 1
                partial_terms.append(adv_base_name)

                for i, mask in enumerate(masks[:step_idx], start=1):
                    shift = step_idx - i
                    if shift > 0:
                        adv_name = f"{lhs}_adv_{mask}_{shift}"
                        adv_ins = IRInstruction(
                            adv_name,
                            f"pablo.Advance({mask}, {shift})",
                            next_idx,
                        )
                        setattr(adv_ins, "original_idx", next_idx)
                        partial_instrs.append(adv_ins)
                        next_idx -= 1
                        partial_terms.append(adv_name)
                    else:
                        partial_terms.append(mask)

                base_is_cc = str(base).startswith("CC__")
                if base_is_cc:
                    and_expr = " & ".join(partial_terms)
                    and_ins = IRInstruction(lhs, f"({and_expr})", next_idx)
                    setattr(and_ins, "original_idx", next_idx)
                    partial_instrs.append(and_ins)
                    next_idx -= 1
                else:
                    tail_terms = partial_terms[1:]
                    tail_name = f"{lhs}_tail_and"
                    tail_expr = " & ".join(tail_terms)
                    tail_ins = IRInstruction(tail_name, f"({tail_expr})", next_idx)
                    setattr(tail_ins, "original_idx", next_idx)
                    partial_instrs.append(tail_ins)
                    next_idx -= 1

                    final_expr = f"{partial_terms[0]} & {tail_name}"
                    final_ins = IRInstruction(lhs, f"({final_expr})", next_idx)
                    setattr(final_ins, "original_idx", next_idx)
                    partial_instrs.append(final_ins)
                    next_idx -= 1

            for lhs in external_advs:
                adv_meta = adv_lhs_to_meta.get(lhs)
                if not adv_meta:
                    continue
                adv_arg, adv_shift = adv_meta
                adv_ins = IRInstruction(lhs, f"pablo.Advance({adv_arg}, {adv_shift})", next_idx)
                setattr(adv_ins, "original_idx", next_idx)
                partial_instrs.append(adv_ins)
                next_idx -= 1
            if partial_instrs:
                # NOTE: Always record partial-chain targets/lhs for downstream passes (even if
                # partial chains are treated as non-chain). This keeps opt3 stage2 able to detect
                # and split kernels based on partial-chain density without changing chain policy.
                if partial_targets_list:
                    for partial_target in partial_targets_list:
                        if partial_target:
                            partial_chain_targets.add(partial_target)
                else:
                    if target:
                        partial_chain_targets.add(target)
                for ni in partial_instrs:
                    lhs = getattr(ni, "lhs", "")
                    if lhs:
                        partial_chain_lhs.add(lhs)
                log_lines.append(
                    f"[InterleavedShiftAnd] include_partial_chains={include_partial_chains}"
                )
                log_lines.append(
                    "[InterleavedShiftAnd] partial rewrite (chain)"
                    if include_partial_chains
                    else "[InterleavedShiftAnd] partial rewrite (non-chain)"
                )
                log_lines.append("partial: original chain")
                for pos in chain_pos:
                    ins = instrs[pos]
                    log_lines.append(
                        f"  [{getattr(ins, 'idx', 0):04d}] {getattr(ins, 'lhs', '')} = {getattr(ins, 'rhs', '')}"
                    )
                log_lines.append("partial: generated instrs")
                for ni in partial_instrs:
                    idx = getattr(ni, "idx", None)
                    idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                    log_lines.append(f"  [{idx_str}] {ni.lhs} = {ni.rhs}")
                if include_partial_chains:
                    partial_generated = [
                        {
                            "lhs": getattr(ni, "lhs", ""),
                            "rhs": getattr(ni, "rhs", ""),
                            "idx": getattr(ni, "idx", None),
                        }
                        for ni in partial_instrs
                    ]
                    if partial_targets_list:
                        for partial_target in partial_targets_list:
                            partial_chain_infos.append(
                                {
                                    "positions": [],
                                    "base": base,
                                    "masks": masks,
                                    "target": partial_target,
                                    "is_partial": True,
                                    "partial_len": len(partial_instrs),
                                    "source_positions": list(chain_pos),
                                    "generated_instrs": partial_generated,
                                }
                            )
                    else:
                        partial_chain_infos.append(
                            {
                                "positions": [],
                                "base": base,
                                "masks": masks,
                                "target": target,
                                "is_partial": True,
                                "partial_len": len(partial_instrs),
                                "source_positions": list(chain_pos),
                                "generated_instrs": partial_generated,
                            }
                        )

            adv_base_name = f"{target}_adv_base_{base}_{len(masks)}"
            adv_base_ins = IRInstruction(
                adv_base_name,
                f"pablo.Advance({base}, {len(masks)})",
                next_idx,
            )
            setattr(adv_base_ins, "original_idx", next_idx)
            new_instrs.append(adv_base_ins)
            next_idx -= 1
            and_terms.append(adv_base_name)

            for i, mask in enumerate(masks, start=1):
                shift = len(masks) - i
                if shift > 0:
                    adv_name = f"{target}_adv_{mask}_{shift}"
                    adv_ins = IRInstruction(adv_name, f"pablo.Advance({mask}, {shift})", next_idx)
                    setattr(adv_ins, "original_idx", next_idx)
                    new_instrs.append(adv_ins)
                    next_idx -= 1
                    and_terms.append(adv_name)
                else:
                    and_terms.append(mask)

            # Build SSA chain for debugging, but do not emit into PDG/log.
            ssa_chain: List[IRInstruction] = []
            cur = and_terms[0]
            for t_idx, term in enumerate(and_terms[1:], start=1):
                is_last = t_idx == len(and_terms) - 1
                lhs = target if is_last else f"{target}_and_{t_idx}"
                ssa_ins = IRInstruction(lhs, f"({cur} & {term})", next_idx)
                setattr(ssa_ins, "original_idx", next_idx)
                ssa_chain.append(ssa_ins)
                next_idx -= 1
                cur = lhs

            # AND reduction expression(s) used for PDG/log.
            base_is_cc = str(base).startswith("CC__")
            if base_is_cc:
                and_expr = " & ".join(and_terms)
                and_ins = IRInstruction(target, f"({and_expr})", next_idx)
                setattr(and_ins, "original_idx", next_idx)
                new_instrs.append(and_ins)
                next_idx -= 1
                context.setdefault("interleaved_chain_ssa", []).append(ssa_chain)

                # Log rewrite summary: advances (inputs) and final AND expression.
                log_lines.append("rewrite: advances")
                for ni in new_instrs:
                    if "pablo.Advance" in ni.rhs:
                        log_lines.append(f"  {ni.lhs} = {ni.rhs}")
                log_lines.append("rewrite: AND reduction")
                log_lines.append(f"  {target} = {and_expr}")
            else:
                # If the base is not a CC__, split the AND into two steps to reduce
                # repeated global spills: first reduce the tail terms, then AND with base.
                tail_terms = and_terms[1:]
                tail_name = f"{target}_tail_and"
                tail_expr = " & ".join(tail_terms)
                tail_ins = IRInstruction(tail_name, f"({tail_expr})", next_idx)
                setattr(tail_ins, "original_idx", next_idx)
                new_instrs.append(tail_ins)
                next_idx -= 1

                final_expr = f"{and_terms[0]} & {tail_name}"
                final_ins = IRInstruction(target, f"({final_expr})", next_idx)
                setattr(final_ins, "original_idx", next_idx)
                new_instrs.append(final_ins)
                next_idx -= 1
                context.setdefault("interleaved_chain_ssa", []).append(ssa_chain)

                # Log rewrite summary: advances (inputs) and two-stage AND.
                log_lines.append("rewrite: advances")
                for ni in new_instrs:
                    if "pablo.Advance" in ni.rhs:
                        log_lines.append(f"  {ni.lhs} = {ni.rhs}")
                log_lines.append("rewrite: AND reduction")
                log_lines.append(f"  {tail_name} = {tail_expr}")
                log_lines.append(f"  {target} = {final_expr}")
            # log_lines.append("  rewrite: SSA instructions")
            # for ni in new_instrs:
            #     log_lines.append(f"    {ni.lhs} = {ni.rhs}")

            skip_positions.update(chain_pos)
            chain_end_map[chain_pos[-1]] = new_instrs
            if partial_instrs and chain_pos:
                chain_partial_map[chain_pos[0]] = partial_instrs
            # Never keep the original chain end (target); it is replaced by rewrite.
            if chain_pos:
                keep_positions.discard(chain_pos[-1])

        rewritten: List[object] = []
        for pos, ins in enumerate(instrs):
            if pos in skip_positions:
                if pos in chain_partial_map:
                    rewritten.extend(chain_partial_map[pos])
                if pos in keep_positions:
                    rewritten.append(ins)
                if pos in chain_end_map:
                    rewritten.extend(chain_end_map[pos])
                continue
            rewritten.append(ins)

        if include_partial_chains and partial_chain_infos:
            chain_infos = list(chain_infos) + partial_chain_infos
        if include_partial_chains:
            log_lines.append(
                f"[InterleavedShiftAnd] partial_chain_infos={len(partial_chain_infos)}"
            )
            if partial_chain_infos:
                partial_targets = [
                    info.get("target")
                    for info in partial_chain_infos
                    if info.get("target")
                ]
                log_lines.append(
                    f"[InterleavedShiftAnd] partial_chain_targets={partial_targets}"
                )
        # Always record partial-chain metadata for downstream passes (even if not treated as chains).
        if partial_chain_targets:
            context["interleaved_partial_chain_targets"] = sorted(partial_chain_targets)
        if partial_chain_lhs:
            context["interleaved_partial_chain_lhs"] = sorted(partial_chain_lhs)

        def _chain_len(info: Dict[str, Any]) -> int:
            if info.get("is_partial"):
                return int(info.get("partial_len", 0))
            return len(info.get("positions", []))

        chain_lengths = [_chain_len(info) for info in chain_infos]
        max_len = max(chain_lengths) if chain_lengths else 0
        context["interleaved_chain_stats"] = {
            "count": len(chain_infos),
            "lengths": list(chain_lengths),
            "max_len": max_len,
        }
        log_lines.insert(
            0,
            f"[InterleavedShiftAnd] chains={len(chain_infos)} max_len={max_len} lengths={chain_lengths}",
        )
        context["interleaved_chain_info"] = chain_infos
        context["rewritten_instrs"] = rewritten

        log_lines.append(
            f"[InterleavedShiftAnd] rewritten_instrs={len(rewritten)} (from {len(instrs)})"
        )
        self._dump_log(log_lines)
        self._dump_rewritten_pdg(rewritten)

        # Rebuild PDG after rewrite using temporary sequential indices to avoid KeyError.
        temp_instrs: List[IRInstruction] = []
        for i, ins in enumerate(rewritten):
            tmp = IRInstruction(getattr(ins, "lhs", ""), getattr(ins, "rhs", ""), i)
            tmp.op_type = getattr(ins, "op_type", None)
            tmp.original_idx = getattr(ins, "original_idx", getattr(ins, "idx", None))
            temp_instrs.append(tmp)

        pdg_builder = PDGBuilder(logger=self.logger)
        succs_r, preds_r, def_map_r, uses_by_idx_r, uses_by_var_r, topo_order_r, csr_r = pdg_builder.build(temp_instrs)

        # Reorder using PDG topo order so defs appear before uses.
        topo_instrs = [rewritten[i] for i in topo_order_r if 0 <= i < len(rewritten)]
        if len(topo_instrs) != len(rewritten):
            topo_instrs = list(rewritten)

        for new_idx, ins in enumerate(topo_instrs):
            if getattr(ins, "original_idx", None) is None:
                ins.original_idx = getattr(ins, "idx", None)
            ins.idx = new_idx

        # Final PDG/CFG/Liveness for downstream passes.
        succs_f, preds_f, def_map_f, uses_by_idx_f, uses_by_var_f, topo_order_f, csr_f = pdg_builder.build(topo_instrs)
        pdg_tuple_final = (succs_f, preds_f, def_map_f, uses_by_idx_f, uses_by_var_f, topo_order_f, csr_f)
        self._dump_pdg_topo(
            topo_order_f,
            preds_f,
            succs_f,
            topo_instrs,
            log_path="logs/interleaved_chain_rewrite_pdg_final.log",
            use_original_idx=False,
        )
        self._dump_linear_instrs(
            topo_instrs,
            log_path="logs/interleaved_chain_rewrite_pdg_final.log",
        )

        cfg_builder = context.get("cfg_builder") or CFGBuilder(logger=self.logger)
        cfg_succs = cfg_builder.build_instr_level_cfg(topo_instrs)
        live_analyzer = context.get("live_analyzer") or LivenessAnalyzer(logger=self.logger)
        live_ctx = live_analyzer.analyze(topo_instrs, cfg_succs=cfg_succs)

        kernel_list = [list(topo_instrs)]
        context["pdg"] = pdg_tuple_final
        context["cfg_succs"] = cfg_succs
        context["live_ctx"] = live_ctx
        context["interleaved_kernel_list"] = kernel_list
        context["interleaved_instrs"] = list(topo_instrs)
        return topo_instrs, pdg_tuple_final, live_ctx, kernel_list

    def _find_chains_with_pdg(
        self,
        instrs: List[object],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        topo_order: List[int],
    ) -> List[Dict[str, object]]:
        idx_to_ins = {getattr(ins, "idx", None): ins for ins in instrs}
        idx_to_pos = {getattr(ins, "idx", None): pos for pos, ins in enumerate(instrs)}
        visited: Set[int] = set()
        chain_infos: List[Dict[str, object]] = []

        def is_adv(ins: object) -> Optional[Tuple[str, int]]:
            return self._parse_advance(getattr(ins, "rhs", ""))

        def is_and(ins: object) -> Optional[Tuple[str, str]]:
            return self._parse_and(getattr(ins, "rhs", ""))

        def succ_list(i: int) -> List[int]:
            return list(succs.get(i, []))

        # DFS-style scan in topo order: extend only ADV->AND->ADV->AND chains.
        for idx in topo_order:
            if idx in visited:
                continue
            ins = idx_to_ins.get(idx)
            adv_parsed = is_adv(ins) if ins else None
            if not adv_parsed or adv_parsed[1] != 1:
                continue

            # Start chain only if there is a matching AND succ that consumes ADV.
            adv_lhs = getattr(ins, "lhs", "") or ""
            next_and = None
            for s in succ_list(idx):
                sin = idx_to_ins.get(s)
                and_parsed = is_and(sin) if sin else None
                if not and_parsed:
                    continue
                a, b = and_parsed
                if a == adv_lhs or b == adv_lhs:
                    next_and = s
                    break
            if next_and is None:
                continue

            chain_positions: List[int] = []
            masks: List[str] = []
            base = adv_parsed[0]
            cur_adv = idx
            cur_and = next_and

            # Walk forward: ADV -> AND -> ADV -> AND until we cannot extend.
            while True:
                if cur_adv in visited or cur_and in visited:
                    break
                adv_ins = idx_to_ins.get(cur_adv)
                and_ins = idx_to_ins.get(cur_and)
                adv_lhs = getattr(adv_ins, "lhs", "") if adv_ins else ""
                and_lhs = getattr(and_ins, "lhs", "") if and_ins else ""
                and_parsed = is_and(and_ins)
                if not adv_lhs or not and_lhs or not and_parsed:
                    break

                a, b = and_parsed
                if a == adv_lhs:
                    masks.append(b)
                elif b == adv_lhs:
                    masks.append(a)
                else:
                    break

                chain_positions.append(idx_to_pos.get(cur_adv, -1))
                chain_positions.append(idx_to_pos.get(cur_and, -1))
                visited.add(cur_adv)
                visited.add(cur_and)

                # Advance to next ADV successor of this AND (chain continuation).
                and_succs = succ_list(cur_and)
                next_adv = None
                for s in and_succs:
                    sin = idx_to_ins.get(s)
                    adv_parsed = is_adv(sin) if sin else None
                    if not adv_parsed or adv_parsed[1] != 1:
                        continue
                    if adv_parsed[0] == and_lhs:
                        next_adv = s
                        break
                if next_adv is None:
                    break

                # Find matching AND successor of the next ADV.
                next_and = None
                next_adv_ins = idx_to_ins.get(next_adv)
                next_adv_lhs = getattr(next_adv_ins, "lhs", "") if next_adv_ins else ""
                for s in succ_list(next_adv):
                    sin = idx_to_ins.get(s)
                    and_parsed = is_and(sin) if sin else None
                    if not and_parsed:
                        continue
                    a, b = and_parsed
                    if a == next_adv_lhs or b == next_adv_lhs:
                        next_and = s
                        break
                if next_and is None:
                    break

                cur_adv = next_adv
                cur_and = next_and

            chain_positions = [p for p in chain_positions if p >= 0]
            if len(masks) < self.min_chain_len or not chain_positions:
                continue
            chain_positions.sort()
            target_ins = idx_to_ins.get(cur_and)
            chain_infos.append(
                {
                    "positions": chain_positions,
                    "base": base,
                    "masks": masks,
                    "target": getattr(target_ins, "lhs", "") if target_ins else "",
                }
            )

        return chain_infos

    def _find_chains_legacy(self, instrs: List[object]) -> List[Dict[str, object]]:
        lhs_to_pos: Dict[str, int] = {}
        uses_by_var: Dict[str, List[int]] = {}
        adv_lhs_to_arg: Dict[str, str] = {}
        and_lhs_to_parts: Dict[str, Tuple[str, str]] = {}

        for pos, ins in enumerate(instrs):
            lhs = getattr(ins, "lhs", "") or ""
            rhs = getattr(ins, "rhs", "") or ""
            if lhs:
                lhs_to_pos[lhs] = pos
            for var in self._extract_rhs_vars(rhs):
                uses_by_var.setdefault(var, []).append(pos)
            adv_parsed = self._parse_advance(rhs)
            if lhs and adv_parsed and adv_parsed[1] == 1:
                adv_lhs_to_arg[lhs] = adv_parsed[0]
            and_parsed = self._parse_and(rhs)
            if lhs and and_parsed:
                and_lhs_to_parts[lhs] = and_parsed

        visited: set[int] = set()
        chain_infos: List[Dict[str, object]] = []

        for pos, ins in enumerate(instrs):
            if pos in visited:
                continue
            parsed = self._parse_shift_and(getattr(ins, "rhs", ""))
            if not parsed:
                adv_chain = self._parse_advance_and_chain(
                    pos,
                    instrs,
                    lhs_to_pos,
                    uses_by_var,
                    adv_lhs_to_arg,
                    and_lhs_to_parts,
                    visited,
                )
                if adv_chain is not None:
                    chain_infos.append(adv_chain)
                continue
            lhs = getattr(ins, "lhs", "") or ""
            if lhs:
                is_chain_tail = True
                for user_pos in uses_by_var.get(lhs, []):
                    user_ins = instrs[user_pos]
                    user_parsed = self._parse_shift_and(getattr(user_ins, "rhs", ""))
                    if user_parsed and user_parsed[0] == lhs and user_parsed[1] == 1:
                        is_chain_tail = False
                        break
                if not is_chain_tail:
                    continue
            prev, shift, mask = parsed
            if shift != 1:
                continue

            chain_positions = [pos]
            masks = [mask]
            cur_prev = prev

            while cur_prev in lhs_to_pos:
                prev_pos = lhs_to_pos[cur_prev]
                if prev_pos in visited:
                    break
                prev_ins = instrs[prev_pos]
                prev_parsed = self._parse_shift_and(getattr(prev_ins, "rhs", ""))
                if not prev_parsed:
                    break
                prev_prev, prev_shift, prev_mask = prev_parsed
                if prev_shift != 1:
                    break
                # ensure this intermediate is only consumed by the chain
                if uses_by_var.get(getattr(prev_ins, "lhs", ""), []) != [chain_positions[-1]]:
                    break
                chain_positions.append(prev_pos)
                masks.append(prev_mask)
                cur_prev = prev_prev

            if len(chain_positions) < self.min_chain_len:
                continue

            chain_positions.sort()
            visited.update(chain_positions)
            chain_infos.append(
                {
                    "positions": chain_positions,
                    "base": cur_prev,
                    "masks": list(reversed(masks)),
                    "target": getattr(ins, "lhs", ""),
                }
            )

        return chain_infos

    def _parse_advance(self, rhs: str) -> Optional[Tuple[str, int]]:
        if not rhs:
            return None
        match = self.ADV_RE.search(rhs)
        if not match:
            return None
        try:
            shift = int(match.group("shift"))
        except ValueError:
            return None
        return match.group("arg"), shift

    def _parse_and(self, rhs: str) -> Optional[Tuple[str, str]]:
        if not rhs:
            return None
        match = self.AND_RE.match(rhs.strip())
        if not match:
            return None
        return match.group("a"), match.group("b")

    def _parse_advance_and_chain(
        self,
        pos: int,
        instrs: List[object],
        lhs_to_pos: Dict[str, int],
        uses_by_var: Dict[str, List[int]],
        adv_lhs_to_arg: Dict[str, str],
        and_lhs_to_parts: Dict[str, Tuple[str, str]],
        visited: set[int],
    ) -> Optional[Dict[str, object]]:
        ins = instrs[pos]
        lhs = getattr(ins, "lhs", "") or ""
        parts = and_lhs_to_parts.get(lhs)
        if not lhs or not parts:
            return None
        a, b = parts

        # identify adv var and mask
        adv_var = None
        mask = None
        if a in adv_lhs_to_arg:
            adv_var = a
            mask = b
        elif b in adv_lhs_to_arg:
            adv_var = b
            mask = a
        else:
            return None

        # ensure this AND result is the tail (no further Advance uses it)
        for user_pos in uses_by_var.get(lhs, []):
            user_ins = instrs[user_pos]
            adv_parsed = self._parse_advance(getattr(user_ins, "rhs", ""))
            if adv_parsed and adv_parsed[0] == lhs and adv_parsed[1] == 1:
                return None

        chain_positions = [pos]
        masks = [mask]

        # walk backward: AND <- ADV <- AND <- ADV ...
        cur_adv = adv_var
        base = None
        while cur_adv in lhs_to_pos:
            adv_pos = lhs_to_pos[cur_adv]
            if adv_pos in visited:
                break
            adv_arg = adv_lhs_to_arg.get(cur_adv)
            if not adv_arg:
                break

            chain_positions.append(adv_pos)

            # adv var should feed only this AND
            if lhs_to_pos.get(cur_adv) is not None:
                consumers = uses_by_var.get(cur_adv, [])
                if chain_positions[-2] not in consumers:
                    break

            if adv_arg not in lhs_to_pos:
                base = adv_arg
                break

            prev_pos = lhs_to_pos[adv_arg]
            prev_lhs = getattr(instrs[prev_pos], "lhs", "") or ""
            prev_parts = and_lhs_to_parts.get(prev_lhs)
            if not prev_parts:
                base = adv_arg
                break

            pa, pb = prev_parts
            adv_prev = None
            mask_prev = None
            if pa in adv_lhs_to_arg:
                adv_prev = pa
                mask_prev = pb
            elif pb in adv_lhs_to_arg:
                adv_prev = pb
                mask_prev = pa
            else:
                break

            # previous AND must only feed the current ADV
            if uses_by_var.get(prev_lhs, []) != [adv_pos]:
                break

            chain_positions.append(prev_pos)
            masks.append(mask_prev)
            cur_adv = adv_prev

        if base is None:
            return None

        if len(masks) < self.min_chain_len:
            return None

        chain_positions.sort()
        visited.update(chain_positions)
        return {
            "positions": chain_positions,
            "base": base,
            "masks": list(reversed(masks)),
            "target": lhs,
        }

    def _parse_shift_and(self, rhs: str) -> Optional[Tuple[str, int, str]]:
        if not rhs:
            return None
        expr = rhs.strip()
        match = self.SHIFT_AND_RE.match(expr)
        if not match:
            return None
        prev = match.group("prev")
        mask = match.group("mask")
        try:
            shift = int(match.group("shift"))
        except ValueError:
            return None
        return prev, shift, mask

    def _extract_rhs_vars(self, rhs: str) -> List[str]:
        if not rhs:
            return []
        tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", rhs)
        return [t for t in tokens if t not in {"pablo", "Advance"}]

    def _dump_log(self, lines: List[str]) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as exc:
            self.logger.warn(f"[InterleavedShiftAnd] log write failed: {exc}")

    def _dump_pdg_topo(
        self,
        topo_order: List[int],
        preds: Dict[int, List[int]] | Dict[int, Set[int]],
        succs: Dict[int, List[int]] | Dict[int, Set[int]],
        instr_list: List[Any],
        log_path: str,
        use_original_idx: bool = True,
        append: bool = False,
    ) -> None:
        idx_to_ins = {getattr(ins, "idx", None): ins for ins in instr_list}
        lines: List[str] = []
        lines.append(f"[InterleavedShiftAnd][PDG] total nodes={len(topo_order)} (topo order)")
        for idx in topo_order:
            ins = idx_to_ins.get(idx)
            lhs = getattr(ins, "lhs", "") if ins else ""
            rhs = getattr(ins, "rhs", "") if ins else ""
            op = getattr(getattr(ins, "op_detail", None), "name", None) or getattr(ins, "op_detail", "") if ins else ""
            orig = getattr(ins, "original_idx", None)
            if use_original_idx and orig is not None:
                idx_label = f"{orig}"
            else:
                idx_label = f"{idx}"
            if rhs:
                lines.append(f"{idx_label}({lhs},{op}) = {rhs}")
            else:
                lines.append(f"{idx_label}({lhs},{op})")
            pred_items = []
            for p in sorted(preds.get(idx, [])):
                pin = idx_to_ins.get(p)
                plhs = getattr(pin, "lhs", "") if pin else ""
                prhs = getattr(pin, "rhs", "") if pin else ""
                pop = getattr(getattr(pin, "op_detail", None), "name", None) or getattr(pin, "op_detail", "") if pin else ""
                porig = getattr(pin, "original_idx", None)
                if use_original_idx and porig is not None:
                    p_label = f"{porig}"
                else:
                    p_label = f"{p}"
                if prhs:
                    pred_items.append(f"{p_label}({plhs},{pop}) = {prhs}")
                else:
                    pred_items.append(f"{p_label}({plhs},{pop})")
            succ_items = []
            for s in sorted(succs.get(idx, [])):
                sin = idx_to_ins.get(s)
                slhs = getattr(sin, "lhs", "") if sin else ""
                srhs = getattr(sin, "rhs", "") if sin else ""
                sop = getattr(getattr(sin, "op_detail", None), "name", None) or getattr(sin, "op_detail", "") if sin else ""
                sorig = getattr(sin, "original_idx", None)
                if use_original_idx and sorig is not None:
                    s_label = f"{sorig}"
                else:
                    s_label = f"{s}"
                if srhs:
                    succ_items.append(f"{s_label}({slhs},{sop}) = {srhs}")
                else:
                    succ_items.append(f"{s_label}({slhs},{sop})")
            lines.append("  preds : " + ", ".join(pred_items))
            lines.append("  succs : " + ", ".join(succ_items))

        try:
            log_file = Path(log_path)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            with log_file.open(mode, encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            pass

    def _dump_rewritten_pdg(self, rewritten: List[object]) -> None:
        try:
            builder = PDGBuilder(logger=self.logger)
            tmp_instrs: List[IRInstruction] = []
            for i, ins in enumerate(rewritten):
                lhs = getattr(ins, "lhs", "")
                rhs = getattr(ins, "rhs", "")
                tmp_ins = IRInstruction(lhs, rhs, i)
                orig_idx = getattr(ins, "original_idx", None)
                if orig_idx is None:
                    orig_idx = getattr(ins, "idx", None)
                setattr(tmp_ins, "original_idx", orig_idx)
                tmp_instrs.append(tmp_ins)
            succs, preds, _, _, _, topo_order, *_ = builder.build(tmp_instrs)
            self._dump_pdg_topo(
                topo_order,
                preds,
                succs,
                tmp_instrs,
            log_path="logs/interleaved_chain_rewrite_pdg_after.log",
            )
        except Exception as exc:
            self.logger.warn(f"[InterleavedShiftAnd] PDG rebuild failed: {exc}")

    def _dump_linear_instrs(self, instrs: List[object], log_path: str) -> None:
        lines: List[str] = []
        for ins in instrs:
            idx = getattr(ins, "idx", None)
            lhs = getattr(ins, "lhs", "")
            rhs = getattr(ins, "rhs", "")
            if idx is None:
                lines.append(f"{lhs} = {rhs}".rstrip())
            else:
                lines.append(f"[{idx:04d}] {lhs} = {rhs}".rstrip())
        try:
            log_file = Path(log_path)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            pass
