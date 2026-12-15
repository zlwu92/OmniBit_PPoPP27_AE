from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
from collections import defaultdict
import re
from pathlib import Path
from codegen.cuda_snippets import (
    header_includes_block,
    cuda_macro_block,
    gpu_timer_struct,
    pybind_includes_block,
    _emit_fused_kernel_prologue,
    _collect_idents,
    _collect_basis_indices,
    _translate_advance_in_expr,
    _is_matchstar,
    _is_advance,
    _strip_semicolon,
    BASIS_RE,
    ADVANCE_RE,
)
from utils.logger import default_logger
from codegen.codegen_helper import (
    rebuild_kernel_io_old_style,
    generate_fused_rewrite_kernels_fusion_all,
)

CC_BASIS_LOAD_THRESHOLD = 0.75


def _emit_kernel_common(
    group_idx: int,
    instrs_to_emit: List[object],
    use_cc_preload: bool,
    kernel_groups_len: int,
    warm_up_idx: int,
    cc_kernel0_targets: Optional[Set[str]],
    kernel0_defer_cc_store: bool,
    mem_ctx_local: Dict[str, Any],
    kernel0_log: Path,
    use_mem_reuse: bool,
    use_zero_skip: bool,
    order_instrs_fn,
    collect_cc_names_used_fn,
    expand_cc_chain_fn,
    collect_cc_offsets_fn,
    load_model_log: Path,
    load_model_stats: List[Dict[str, Any]],
    generated_dependent_matchstar: Set() = None,
) -> tuple[str, Dict[str, Any]]:
    ordered_instrs = order_instrs_fn(instrs_to_emit)
    fused_kname = f'memory_reuse_fused_kernel_{group_idx}'
    used_basis_set: Set[int] = set()
    direct_basis_set: Set[int] = set()
    other_inputs: Set[str] = set()
    global_outputs: Set[str] = set()
    ordered_outputs = {}
    matchstar_outputs: List[str] = []
    matchstar_inputs: List[str] = []
    dependent_matchstar_deps: Dict[str, Dict] = {}
    dependent_matchstar_inputs: Set[str] = set()
    # Step 1: scan instrs for IO/basis/matchstar metadata.
    for inst in ordered_instrs:
        rhs = getattr(inst, "rhs", "")
        io = getattr(inst, "kernel_io", None) or {}
        if _is_matchstar(rhs):
            lhs = getattr(inst, "lhs", None)
            if lhs and lhs not in matchstar_outputs:
                matchstar_outputs.append(lhs)
            matchstar_inputs.append(io.get("inputs", []))
        deps = io.get("matchstar_deps", [])
        for dep in deps or []:
            dep_key = dep.get("output") or dep.get("var")
            if dep_key:
                dependent_matchstar_deps[dep_key] = dep
        inputs = io.get("inputs", {})
        # if group_idx == 1:
        #     print(f"{inst=}, {inputs=}")
        for name, storage in inputs.items():
            if storage != "global":
                continue
            if name.startswith("CC__"):
                continue
            basis_match = BASIS_RE.match(name)
            if basis_match:
                basis_idx = int(basis_match.group(1))
                used_basis_set.add(basis_idx)
                direct_basis_set.add(basis_idx)
                continue
            other_inputs.add(name)
        output_storage = io.get("output", "global")
        lhs = getattr(inst, "lhs", None)
        if lhs and output_storage == "global":
            global_outputs.add(lhs)
            ordered_outputs[lhs] = inst.idx
        if not io:
            stripped_rhs = _strip_semicolon(rhs)
            rhs_basis = set(_collect_basis_indices(stripped_rhs))
            used_basis_set |= rhs_basis
            direct_basis_set |= rhs_basis
        matchstar_deps = io.get("matchstar_deps", []) or []
        if matchstar_deps:
            matchstar_dep_inputs = [
                list(dep.get("inputs") or dep.get("args", []))
                for dep in matchstar_deps
            ]
            for inputs in matchstar_dep_inputs:
                dependent_matchstar_inputs.add(inputs[0])
                dependent_matchstar_inputs.add(inputs[1])
    # if group_idx == 1:
    #     print(f"{other_inputs=}")
    if group_idx == 0:
        try:
            cc_outs = sorted([name for name in global_outputs if name.startswith("CC__")])
            # default_logger.info(
            #     f"[CodeGenShiftRewriteNoCC] kernel0 CC outputs: {cc_outs}"
            # )
            lines = ["[CodeGenShiftRewriteNoCC] kernel0 CC output scan:"]
            lines.append(f"[CodeGenShiftRewriteNoCC] global_outputs={sorted(global_outputs)}")
            for inst in ordered_instrs:
                lhs = getattr(inst, "lhs", "") or ""
                if not lhs.startswith("CC__"):
                    continue
                io = getattr(inst, "kernel_io", None) or {}
                out_storage = io.get("output", "global")
                idx = getattr(inst, "idx", None)
                idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                lines.append(
                    f"[CodeGenShiftRewriteNoCC]   [{idx_str}] {lhs} output_storage={out_storage}"
                )
            with kernel0_log.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            pass

    if group_idx == 0 and not use_cc_preload and cc_kernel0_targets is not None:
        # Kernel0 only emits CCs used by later kernels.
        global_outputs = {name for name in global_outputs if name in cc_kernel0_targets}
        ordered_outputs = {k: v for k, v in ordered_outputs.items() if k in global_outputs}

    # Step 2: collect CC dependency info and add required basis inputs.
    cc_chain_map: Dict[str, List[Dict[str, Any]]] = mem_ctx_local.get("cc_dependency_chains", {}) or {}
    cc_plan_map: Dict[str, Dict[str, Any]] = mem_ctx_local.get("cc_recompute_plan", {}) or {}
    cc_names_used = collect_cc_names_used_fn(
        ordered_instrs,
        matchstar_inputs,
        dependent_matchstar_inputs,
    )
    if group_idx == 0 and not use_cc_preload:
        if cc_kernel0_targets is not None:
            cc_names_used = set(cc_kernel0_targets)
        else:
            for name in global_outputs:
                if isinstance(name, str) and name.startswith("CC__"):
                    cc_names_used.add(name)
            # Kernel0 should emit all CC outputs; rely on dependency chains.
            cc_names_used.update(cc_chain_map.keys())

    cc_basis_inputs: Dict[str, List[int]] = {}
    cc_chain_exprs: Dict[str, str] = {}
    for cc_name in sorted(cc_names_used):
        basis_inputs = cc_plan_map.get(cc_name, {}).get("basis_inputs", []) or []
        chain_exprs = cc_chain_map.get(cc_name, []) or []
        if chain_exprs:
            chain_basis, chain_expr = expand_cc_chain_fn(cc_name, chain_exprs)
            if not basis_inputs:
                basis_inputs = chain_basis
            cc_chain_exprs[cc_name] = chain_expr
        if basis_inputs:
            cc_basis_inputs[cc_name] = sorted(set(basis_inputs))
            used_basis_set.update(cc_basis_inputs[cc_name])

    # Step 3: build kernel parameter list.
    # CC usage for this kernel (used for param selection and preload choice).
    cc_offsets_pre = collect_cc_offsets_fn(
        ordered_instrs,
        matchstar_inputs,
        dependent_matchstar_inputs,
    )
    param_list: List[str] = []
    if not use_cc_preload:
        for b in sorted(used_basis_set):
            param_list.append(f'uint32_t* basis{b}')
    else:
        # Keep basis params first for direct RHS references.
        for b in sorted(direct_basis_set):
            param_list.append(f'uint32_t* basis{b}')
        for name in sorted(cc_offsets_pre.keys()):
            param_list.append(f'uint32_t* {name}_buf')
    for name in sorted(other_inputs):
        if use_cc_preload and name.startswith("CC__"):
            continue
        param_list.append(f'uint32_t* {name}_buf')
    for name in sorted(global_outputs):
        if name in other_inputs:
            continue
        param_list.append(f'uint32_t* {name}_buf')
    for inputs in matchstar_inputs:
        for name in inputs.keys():
            if name.startswith("CC__"):
                continue
            if f"uint32_t* {name}_buf" not in param_list:
                param_list.append(f'uint32_t* {name}_buf')
    for name in sorted(dependent_matchstar_inputs):
        if name.startswith("CC__"):
            continue
        if f"uint32_t* {name}_buf" not in param_list:
            param_list.append(f'uint32_t* {name}_buf')

    param_list.append('uint32_t n')
    param_list.append('uint32_t kernel_idx')
    param_list.append('uint32_t W')
    matchstar_dep_outputs_list = []
    for dep_name in sorted(dependent_matchstar_deps):
        param_list.append(f'GPState* d_blk_carrys_{dep_name}')
        matchstar_dep_outputs_list.append(f"d_blk_carrys_{dep_name}")
    for ms in matchstar_outputs:
        param_list.append(f'GPState* d_blk_carrys_{ms}')

    cc_param_names: Set[str] = set()
    for p in param_list:
        if not (isinstance(p, str) and p.startswith("uint32_t* CC__")):
            continue
        name = p[len("uint32_t* "):]
        if name.endswith("_buf"):
            name = name[:-4]
        cc_param_names.add(name)

    fused_body = _emit_fused_kernel_prologue(fused_kname, param_list)
    # Step 4: build preload blocks and advance temp buffers.
    declared_vars: Set[str] = set()
    advance_inputs: Set[str] = set()
    # Step 4a: compute advance inputs and preload non-advance globals.
    for inst in ordered_instrs:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        stripped_rhs = _strip_semicolon(rhs)
        idents = _collect_idents(stripped_rhs)
        for name in idents:
            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                continue
            if BASIS_RE.match(name):
                continue
            if _is_advance(rhs):
                advance_inputs.add(name)

    basis_preload_lines: List[str] = []
    cc_preload_lines: List[str] = []
    other_preload_lines: List[str] = []
    advance_init_lines: List[str] = []
    advance_src_exprs: Dict[str, tuple[str, str]] = {}
    all_lhs: Set[str] = {getattr(inst, "lhs", "") for inst in instrs_to_emit if getattr(inst, "lhs", "")}
    for b in sorted(used_basis_set):
        if use_cc_preload and b not in direct_basis_set:
            continue
        basis_preload_lines.append(f'        uint32_t basis{b}_tp0 = basis{b}[tid];')
        declared_vars.add(f'basis{b}_tp0')
    matchstar_input_names: Set[str] = set()
    for ms_inputs in matchstar_inputs:
        if isinstance(ms_inputs, dict):
            matchstar_input_names.update(ms_inputs.keys())
    for name in sorted(other_inputs):
        dep_meta = dependent_matchstar_deps.get(name)
        if dep_meta is None:
            if name.startswith("CC__"):
                continue
            if name not in advance_inputs:
                if group_idx == 1 and name in mem_ctx_local.get("kernel1_skip_preload", set()):
                    # Kernel1 replays kernel0 non-CC outputs; skip redundant load.
                    continue
                other_preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 1')
                declared_vars.add(name)
            if name in matchstar_input_names and name not in declared_vars:
                other_preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 2')
                declared_vars.add(name)
    extra_preload: Set[str] = set()
    # Step 4b: predeclare normal-expression outputs.
    for inst in ordered_instrs:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        if _is_advance(rhs) or _is_matchstar(rhs):
            continue
        idents = _collect_idents(rhs)
        for name in idents:
            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                continue
            if BASIS_RE.match(name):
                continue
            if name in all_lhs:
                continue
            extra_preload.add(name)
    for name in sorted(extra_preload):
        if group_idx == 0 and not use_cc_preload:
            continue
        if name in declared_vars:
            continue
        if name.startswith("CC__"):
            continue
        other_preload_lines.append(f'        uint32_t {name} = {name}_buf[tid]; // 3')
        declared_vars.add(name)

    for inst in ordered_instrs:
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        if _is_advance(rhs) or _is_matchstar(rhs):
            continue
        lhs = getattr(inst, "lhs", "")
        if not lhs or lhs in declared_vars:
            continue
        if group_idx == 0 and not use_cc_preload:
            continue
        other_preload_lines.append(f'        uint32_t {lhs} = 0;')
        declared_vars.add(lhs)

    def _cc_preload_var(src: str, offset: int) -> str:
        suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
        return f"{src}_t{suffix}"

    def _cc_idx_expr(offset: int) -> str:
        return f"tid - {offset}" if offset >= 0 else f"tid + {abs(offset)}"

    # Step 4c: build basis/CC preload blocks (deduped by offsets).
    cc_offsets = cc_offsets_pre
    # Preload basis inputs and recompute CC__ values per offset.
    # NOTE: load-model uses basis_offsets regardless of preload choice.
    basis_offsets: Dict[int, Set[int]] = defaultdict(set)
    cc_missing_basis: Set[str] = set()
    for src, offsets in sorted(cc_offsets.items()):
        basis_list = cc_basis_inputs.get(src, [])
        if not basis_list:
            cc_missing_basis.add(src)
            continue
        for b in basis_list:
            for offset in offsets:
                basis_offsets[b].add(offset)

    # Load-count model: compare CC loads vs basis loads for this kernel.
    cc_offsets_model = cc_offsets
    if group_idx == 0 and not use_cc_preload:
        # Kernel0 should model all CC outputs as offset 0 loads.
        cc_offsets_model = {name: {0} for name in cc_chain_map.keys()}
    cc_loads = sum(len(offsets) for offsets in cc_offsets_model.values())
    basis_loads = sum(len(offsets) for offsets in basis_offsets.values())
    load_model_stats.append(
        {
            "kernel": group_idx,
            "cc_loads": cc_loads,
            "basis_loads": basis_loads,
            "cc_names": sorted(cc_offsets_model.keys()),
            "basis_used": sorted(basis_offsets.keys()),
        }
    )
    # Model-only logging (decision logic comes later).
    # default_logger.info(
    #     "[CodeGenShiftRewriteNoCC][LoadModel] "
    #     f"kernel={group_idx} cc_loads={cc_loads} basis_loads={basis_loads} "
    #     f"cc_names={sorted(cc_offsets_model.keys())} basis_used={sorted(basis_offsets.keys())}"
    # )
    try:
        with load_model_log.open("a", encoding="utf-8") as handle:
            handle.write(
                "[CodeGenShiftRewriteNoCC][LoadModel] "
                f"kernel={group_idx} cc_loads={cc_loads} basis_loads={basis_loads} "
                f"cc_names={sorted(cc_offsets_model.keys())} basis_used={sorted(basis_offsets.keys())}\n"
            )
    except Exception:
        pass
    if cc_missing_basis:
        # default_logger.info(
        #     f"[CodeGenShiftRewriteNoCC][LoadModel] kernel={group_idx} "
        #     f"missing_basis_for={sorted(cc_missing_basis)}"
        # )
        pass

    basis_preload_vars: Dict[tuple[int, int], str] = {}
    if not use_cc_preload:
        for b, offsets in sorted(basis_offsets.items()):
            for offset in sorted(offsets):
                suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
                var = f"basis{b}_t{suffix}"
                if offset == 0:
                    basis_preload_vars[(b, offset)] = f"basis{b}_tp0"
                    continue
                idx_expr = _cc_idx_expr(offset)
                basis_preload_lines.append(
                    f'        uint32_t {var} = {idx_expr} >= 0 ? basis{b}[{idx_expr}] : 0;'
                )
                declared_vars.add(var)
                basis_preload_vars[(b, offset)] = var

    cc_preload_zero: Dict[str, str] = {}
    if not (group_idx == 0 and not use_cc_preload):
        for src, offsets in sorted(cc_offsets.items()):
            if use_cc_preload:
                # Use original CC buffers for preload when requested.
                for offset in sorted(offsets):
                    var = _cc_preload_var(src, offset)
                    if offset == 0:
                        cc_preload_lines.append(f'        uint32_t {var} = {src}_buf[tid];')
                    else:
                        idx_expr = _cc_idx_expr(offset)
                        cc_preload_lines.append(
                            f'        uint32_t {var} = {idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0;'
                        )
                    declared_vars.add(var)
                    if offset == 0:
                        cc_preload_zero[src] = var
                continue
            if src in cc_missing_basis:
                # Fallback to CC buffer load when no basis mapping is available.
                for offset in sorted(offsets):
                    var = _cc_preload_var(src, offset)
                    if offset == 0:
                        cc_preload_lines.append(f'        uint32_t {var} = {src}_buf[tid];')
                    else:
                        idx_expr = _cc_idx_expr(offset)
                        cc_preload_lines.append(
                            f'        uint32_t {var} = {idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0;'
                        )
                    declared_vars.add(var)
                    if offset == 0:
                        cc_preload_zero[src] = var
                continue

            chain_expr = cc_chain_exprs.get(src, "")
            if not chain_expr:
                continue
            for offset in sorted(offsets):
                suffix = f"p{offset}" if offset >= 0 else f"m{abs(offset)}"
                basis_list = cc_basis_inputs.get(src, [])
                rhs_expr = chain_expr
                for b in basis_list:
                    basis_var = basis_preload_vars.get((b, offset), f"basis{b}_tp0")
                    rhs_expr = re.sub(rf'\bbasis{b}\b', basis_var, rhs_expr)
                lhs_var = f"{src}_t{suffix}"
                if lhs_var in declared_vars:
                    cc_preload_lines.append(f'        {lhs_var} = {rhs_expr};')
                else:
                    cc_preload_lines.append(f'        uint32_t {lhs_var} = {rhs_expr};')
                    declared_vars.add(lhs_var)
                if offset == 0:
                    cc_preload_zero[src] = lhs_var

    # Kernel0: build direct CC expressions (one line per CC) and stores.
    cc_chain_lhs: Set[str] = set()
    cc_recompute_lines: List[str] = []
    cc_store_lines: List[str] = []
    if group_idx == 0 and not use_cc_preload:
        for chain_entries in cc_chain_map.values():
            for entry in chain_entries:
                lhs = entry.get("lhs")
                if isinstance(lhs, str):
                    cc_chain_lhs.add(lhs)
        if cc_chain_exprs:
            cc_recompute_lines.append("        // Kernel0 CC recompute (direct, one line per CC)")
        for cc_name in sorted(cc_chain_exprs.keys()):
            rhs_expr = cc_chain_exprs[cc_name]
            for b in cc_basis_inputs.get(cc_name, []):
                rhs_expr = re.sub(rf'\bbasis{b}\b', f"basis{b}_tp0", rhs_expr)
            if cc_name in declared_vars:
                cc_recompute_lines.append(f'        {cc_name} = {rhs_expr};')
            else:
                cc_recompute_lines.append(f'        uint32_t {cc_name} = {rhs_expr};')
                declared_vars.add(cc_name)
            if cc_name in global_outputs:
                if kernel0_defer_cc_store:
                    cc_store_lines.append(f'        warp_guarded_store({cc_name}, {cc_name}_buf, tid);')
                    # cc_store_lines.append(f'        {cc_name}_buf[tid] = {cc_name};')
                else:
                    cc_recompute_lines.append(f'        warp_guarded_store({cc_name}, {cc_name}_buf, tid);')
                    # cc_recompute_lines.append(f'        {cc_name}_buf[tid] = {cc_name};')
            cc_preload_zero[cc_name] = cc_name
        if cc_chain_exprs:
            cc_recompute_lines.append("")

    matchstar_dep_outputs_all = []
    matchstar_cnt = 0
    matchstar_out_cnt = 0
    output_instr_map = {}
    # generated_dependent_matchstar = set()
    store_vars = []
    store_code_lines = []
    final_output = None
    # Step 4d: precompute Advance() values for later use.
    for inst in ordered_instrs:
        lhs = getattr(inst, "lhs", "")
        if group_idx == 0 and not use_cc_preload:
            continue
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        stripped_rhs = _strip_semicolon(rhs)
        if not _is_advance(rhs):
            continue
        io = getattr(inst, "kernel_io", None) or {}
        needs_global_write = bool(lhs) and lhs in global_outputs
        matchstar_consumers = io.get("matchstar_consumers", [])
        needs_global_write |= bool(matchstar_consumers)
        params_in_order = []
        idents = _collect_idents(stripped_rhs)
        for name in idents:
            if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                continue
            if BASIS_RE.match(name):
                continue
            params_in_order.append(name)
        adv_match = ADVANCE_RE.search(stripped_rhs)
        adv_shift = int(adv_match.group(2)) if adv_match else 1
        word_shift = (adv_shift + 31) // 32
        bit_shift = adv_shift % 32
        carry_shift = 32 - bit_shift
        src = params_in_order[0] if params_in_order else (adv_match.group(1) if adv_match else "")
        if not src:
            continue
        base_idx = f"{lhs}_base_idx"
        next_idx = f"{lhs}_next_idx"
        src_low = f"src_low__{lhs}_base_idx"
        src_high = f"src_high__{lhs}_next_idx"
        advance_init_lines.append(f'        uint32_t {lhs} = 0;')
        if src.startswith("CC__"):
            src_low_var = _cc_preload_var(src, word_shift)
            src_high_var = _cc_preload_var(src, word_shift - 1)
            if src_low_var in declared_vars:
                low_expr = src_low_var
            else:
                idx_expr = _cc_idx_expr(word_shift)
                low_expr = f'({idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0)'
            if src_high_var in declared_vars:
                high_expr = src_high_var
            else:
                idx_expr = _cc_idx_expr(word_shift - 1)
                high_expr = f'({idx_expr} >= 0 ? {src}_buf[{idx_expr}] : 0)'
            advance_src_exprs[lhs] = (low_expr, high_expr)
        else:
            if src.isdigit():
                const_val = int(src)
                const_word = "0xFFFFFFFFu" if const_val == 1 else "0"
                advance_init_lines.append(f'        int {base_idx} = tid - {word_shift};')
                advance_init_lines.append(
                    f'        uint32_t {src_low} = {base_idx} >= 0 ? {const_word} : 0;'
                )
                advance_init_lines.append(f'        int {next_idx} = {base_idx} + 1;')
                advance_init_lines.append(
                    f'        uint32_t {src_high} = {next_idx} >= 0 ? {const_word} : 0;'
                )
                advance_src_exprs[lhs] = (src_low, src_high)
                declared_vars.add(lhs)
                continue
            advance_init_lines.append(f'        int {base_idx} = tid - {word_shift};')
            advance_init_lines.append(
                f'        uint32_t {src_low} = {base_idx} >= 0 ? {src}_buf[{base_idx}] : 0;'
            )
            advance_init_lines.append(f'        int {next_idx} = {base_idx} + 1;')
            advance_init_lines.append(
                f'        uint32_t {src_high} = {next_idx} >= 0 ? {src}_buf[{next_idx}] : 0;'
            )
            advance_src_exprs[lhs] = (src_low, src_high)
        declared_vars.add(lhs)

    preload_lines: List[str] = []
    if basis_preload_lines:
        preload_lines.extend(basis_preload_lines)
        preload_lines.append("")
    if cc_recompute_lines:
        preload_lines.extend(cc_recompute_lines)
        preload_lines.append("")
    if cc_store_lines:
        preload_lines.extend(cc_store_lines)
        preload_lines.append("")
    if cc_preload_lines:
        preload_lines.extend(cc_preload_lines)
        preload_lines.append("")
    if other_preload_lines:
        preload_lines.extend(other_preload_lines)
    # Debug log: dump preload/advance blocks by kernel.
    try:
        preload_log = Path("logs/preload_blocks.log")
        preload_log.parent.mkdir(parents=True, exist_ok=True)
        if group_idx <= 1:
            lines: List[str] = [
                f"[CodeGenShiftRewriteNoCC][PreloadBlocks] kernel={group_idx} use_cc_preload={use_cc_preload}",
                "[BasisPreload]",
            ]
            lines.extend(basis_preload_lines if basis_preload_lines else ["<empty>"])
            lines.extend(["", "[CCRecompute]"])
            lines.extend(cc_recompute_lines if cc_recompute_lines else ["<empty>"])
            lines.extend(["", "[CCStore]"])
            lines.extend(cc_store_lines if cc_store_lines else ["<empty>"])
            lines.extend(["", "[CCPreload]"])
            lines.extend(cc_preload_lines if cc_preload_lines else ["<empty>"])
            lines.extend(["", "[OtherPreload]"])
            lines.extend(other_preload_lines if other_preload_lines else ["<empty>"])
            lines.extend(["", "[AdvanceInit]"])
            lines.extend(advance_init_lines if advance_init_lines else ["<empty>"])
            lines.append("")
            with preload_log.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
    except Exception:
        pass
    # Step 5: emit preload blocks (basis -> CC -> other), then main compute body.
    fused_body.extend(preload_lines)
    if preload_lines:
        fused_body.append("")
    fused_body.extend(advance_init_lines)
    if advance_init_lines:
        fused_body.append("")
    skip_label_set = set()
    for inst in ordered_instrs:
        lhs = getattr(inst, "lhs", "")
        if group_idx == 0 and not use_cc_preload:
            continue
        rhs = _strip_semicolon(getattr(inst, "rhs", ""))
        stripped_rhs = _strip_semicolon(rhs)
        expr = _translate_advance_in_expr(stripped_rhs)
        needs_global_write = bool(lhs) and lhs in global_outputs
        io = getattr(inst, "kernel_io", None) or {}
        matchstar_deps = io.get("matchstar_deps", []) or []
        matchstar_dep_outputs = [dep.get("output") or dep.get("var") for dep in matchstar_deps if dep.get("output") or dep.get("var")]
        matchstar_dep_inputs = [list(dep.get("args", [])) for dep in matchstar_deps]

        output_instr_map[lhs] = rhs
        matchstar_consumers = io.get("matchstar_consumers", [])
        needs_global_write |= bool(matchstar_consumers)
        if _is_advance(rhs):
            params_in_order = []
            idents = _collect_idents(stripped_rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                params_in_order.append(name)
            adv_match = ADVANCE_RE.search(stripped_rhs)
            adv_shift = int(adv_match.group(2)) if adv_match else 1
            bit_shift = adv_shift % 32
            carry_shift = 32 - bit_shift
            base_idx = f"{lhs}_base_idx"
            next_idx = f"{lhs}_next_idx"
            src_low = f"src_low__{lhs}_base_idx"
            src_high = f"src_high__{lhs}_next_idx"
            low_expr, high_expr = advance_src_exprs.get(lhs, (src_low, src_high))
            fused_body.append(f'        // Advance by {adv_shift} bits for {lhs}')
            if bit_shift == 0:
                fused_body.append(f'        {lhs} = {low_expr};')
            else:
                fused_body.append(f'        {lhs} |= ({low_expr} >> {carry_shift});')
                fused_body.append(f'        {lhs} |= ({high_expr} << {bit_shift});')
                skip_prefix = lhs.split("_", 1)[0] if "_" in lhs else lhs
                if getattr(inst, "is_chain_inst", False) and use_zero_skip:
                    fused_body.append(f'        if (warp_all_zeros({lhs})   ) {{ goto SKIP_{skip_prefix}; }}')
                    skip_label_set.add(f'SKIP_{skip_prefix}')
            if needs_global_write:
                if use_mem_reuse is False:
                    fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                    # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                else:
                    fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                store_vars.append(lhs)
                final_output = lhs
            continue
        if matchstar_deps:
            for i in range(len(matchstar_dep_outputs)):
                if matchstar_dep_outputs[i] not in generated_dependent_matchstar:
                    generated_dependent_matchstar.add(matchstar_dep_outputs[i])
                    inputs = matchstar_dep_inputs[i]
                    fused_body.append(f'        // global MatchStar for {matchstar_dep_outputs[i]}')
                    if matchstar_cnt == 0:
                        if inputs[0].startswith("CC__"):
                            fused_body.append(f'        uint32_t M_word = {inputs[0]}_tp0;')
                        else:
                            fused_body.append(f'        uint32_t M_word = {inputs[0]}_buf[tid];')
                        if inputs[1].startswith("CC__"):
                            fused_body.append(f'        uint32_t C_word = {inputs[1]}_tp0;')
                        else:
                            fused_body.append(f'        uint32_t C_word = {inputs[1]}_buf[tid];')
                        fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                        fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                        fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                        fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                        fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                        fused_body.append(f'        GPState prefix_gp;')
                        fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                        fused_body.append("")

                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append("")

                    if matchstar_cnt > 0:
                        if inputs[0].startswith("CC__"):
                            fused_body.append(f'        M_word = {inputs[0]}_tp0;')
                        else:
                            fused_body.append(f'        M_word = {inputs[0]}_buf[tid];')
                        if inputs[1].startswith("CC__"):
                            fused_body.append(f'        C_word = {inputs[1]}_tp0;')
                        else:
                            fused_body.append(f'        C_word = {inputs[1]}_buf[tid];')
                        fused_body.append(f'        T0 = M_word & C_word;')
                        fused_body.append(f'        T0_plus_C = T0 + C_word;')
                        fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                        fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                        fused_body.append(f'        thread_input = {{G_val, P_val}};')
                        fused_body.append(f'        prefix_gp = GPState();')
                        fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x].G, 0}};')
                        fused_body.append("")

                        fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                        fused_body.append("")

                    if matchstar_out_cnt == 0:
                        fused_body.append(f'        uint32_t T1 = T0_plus_C + prefix_gp.G;')
                        fused_body.append(f'        uint32_t T2 = T1 ^ C_word;')
                        fused_body.append(f'        uint32_t M2 = T2 | M_word;')
                        fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                        fused_body.append("")

                    if matchstar_out_cnt > 0:
                        fused_body.append(f'        T1 = T0_plus_C + prefix_gp.G;')
                        fused_body.append(f'        T2 = T1 ^ C_word;')
                        fused_body.append(f'        M2 = T2 | M_word;')
                        fused_body.append(f'        {matchstar_dep_outputs[i]}_buf[tid] = M2;')
                        fused_body.append("")
                    matchstar_out_cnt += 1
                    matchstar_cnt += 1
                    fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
                    fused_body.append(f'        {{')
                    fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
                    fused_body.append(f'            d_blk_carrys_{matchstar_dep_outputs[i]}[blockIdx.x] = block_carry_out;')
                    fused_body.append(f'        }}')
                    fused_body.append(f'        __syncthreads();')
                    fused_body.append("")
                    if matchstar_dep_outputs[i] not in declared_vars:
                        fused_body.append(f'        uint32_t {matchstar_dep_outputs[i]} = {matchstar_dep_outputs[i]}_buf[tid];')
                        declared_vars.add(f"{matchstar_dep_outputs[i]}")
                    else:
                        fused_body.append(f'        {matchstar_dep_outputs[i]} = {matchstar_dep_outputs[i]}_buf[tid];')

                    matchstar_dep_outputs_all.append("d_blk_carrys_" + matchstar_dep_outputs[i])

        if _is_matchstar(rhs):
            inputs = _collect_idents(rhs)
            inputs = [name for name in inputs if name not in ('pablo', 'MatchStar', 'Match', 'Advance')]
            # m_word_src = f"{inputs[0]}_tp0" if inputs[0] in advance_inputs else inputs[0]
            # c_word_src = f"{inputs[1]}_tp0" if inputs[1] in advance_inputs else inputs[1]
            # fused_body.append(f'        // MatchStar operation for {lhs}')
            def _matchstar_input_expr(name: str) -> str:
                if name.startswith("CC__"):
                    return f"{name}_tp0"
                if name in declared_vars:
                    return name
                return f"{name}_buf[tid]"

            m_word_src = _matchstar_input_expr(inputs[0])
            c_word_src = _matchstar_input_expr(inputs[1])
            fused_body.append(f'        // MatchStar operation for {lhs}')
            try:
                log_path = Path("logs/matchstar_input_debug.log")
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        f"[CodeGenShiftRewriteNoCC][MatchStar] kernel={group_idx} lhs={lhs} inputs={inputs}\n"
                    )
                    handle.write(f"  m_word_src={m_word_src} c_word_src={c_word_src}\n")
                    for name in inputs:
                        handle.write(
                            f"  input={name} declared={name in declared_vars} "
                            f"other_input={name in other_inputs} advance_input={name in advance_inputs} "
                            f"is_cc={name.startswith('CC__')}\n"
                        )
            except Exception:
                pass
            if matchstar_cnt == 0:
                # if inputs[0].startswith("CC__"):
                #     fused_body.append(f'        uint32_t M_word = {inputs[0]}_tp0;')
                # else:
                #     fused_body.append(f'        uint32_t M_word = {inputs[0]};')
                # if inputs[1].startswith("CC__"):
                #     fused_body.append(f'        uint32_t C_word = {inputs[1]}_tp0;')
                # else:
                #     fused_body.append(f'        uint32_t C_word = {inputs[1]};')
                fused_body.append(f'        uint32_t M_word = {m_word_src};')
                fused_body.append(f'        uint32_t C_word = {c_word_src};')
                fused_body.append(f'        uint32_t T0 = M_word & C_word;')
                fused_body.append(f'        uint32_t T0_plus_C = T0 + C_word;')
                fused_body.append(f'        uint32_t G_val = (T0_plus_C < T0) ? 1 : 0;')
                fused_body.append(f'        uint32_t P_val = (T0_plus_C == 0xFFFFFFFF);')

                fused_body.append(f'        GPState thread_input = {{G_val, P_val}};')
                fused_body.append(f'        GPState prefix_gp;')
                fused_body.append(f'        GPState initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                fused_body.append("")

                fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                fused_body.append("")

            else:
                # if inputs[0].startswith("CC__"):
                #     fused_body.append(f'        M_word = {inputs[0]}_tp0;')
                # else:
                #     fused_body.append(f'        M_word = {inputs[0]};')
                # if inputs[1].startswith("CC__"):
                #     fused_body.append(f'        C_word = {inputs[1]}_tp0;')
                # else:
                #     fused_body.append(f'        C_word = {inputs[1]};')
                fused_body.append(f'        M_word = {m_word_src};')
                fused_body.append(f'        C_word = {c_word_src};')
                fused_body.append(f'        T0 = M_word & C_word;')
                fused_body.append(f'        T0_plus_C = T0 + C_word;')
                fused_body.append(f'        G_val = (T0_plus_C < T0) ? 1 : 0;')
                fused_body.append(f'        P_val = (T0_plus_C == 0xFFFFFFFF);')

                fused_body.append(f'        thread_input = {{G_val, P_val}};')
                fused_body.append(f'        prefix_gp = GPState();')
                fused_body.append(f'        initial_carry_state = {{d_blk_carrys_{lhs}[blockIdx.x].G, 0}};')
                fused_body.append("")

                fused_body.append(f'        BlockScan(temp_storage).ExclusiveScan(thread_input, prefix_gp, initial_carry_state, CarryCombineOp());')
                fused_body.append("")
            matchstar_cnt += 1
            fused_body.append(f'        if (threadIdx.x == blockDim.x - 1) ')
            fused_body.append(f'        {{')
            fused_body.append(f'            GPState block_carry_out = CarryCombineOp()(prefix_gp, thread_input);')
            fused_body.append(f'            d_blk_carrys_{lhs}[blockIdx.x] = block_carry_out;')
            fused_body.append(f'        }}')
            fused_body.append(f'        __syncthreads();')
            fused_body.append("")
        else:
            expr_for_c = BASIS_RE.sub(lambda m: f'basis{m.group(1)}_tp0', expr)
            for cc_name, cc_var in cc_preload_zero.items():
                expr_for_c = re.sub(rf'\b{re.escape(cc_name)}\b', cc_var, expr_for_c)
            # if _is_advance(rhs):
            #     fused_body.append(f'        uint32_t {lhs} = (uint32_t)({expr_for_c});')
                
            if not _is_advance(rhs):
                fused_body.append(f'        {lhs} = (uint32_t)({expr_for_c});')
            if needs_global_write:
                if use_mem_reuse is False:
                    fused_body.append(f'        warp_guarded_store({lhs}, {lhs}_buf, tid);')
                    # fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                    if getattr(inst, "is_chain_inst", False):
                        for label in skip_label_set:
                            if lhs in label:
                                fused_body.append(f'{label}: ')
                else:
                    fused_body.append(f'        {lhs}_buf[tid] = {lhs};')
                fused_body.append("")
                store_vars.append(lhs)
                final_output = lhs
            if not _is_advance(rhs) and needs_global_write is False:
                if getattr(inst, "is_chain_inst", False) and use_zero_skip:
                    for label in skip_label_set:
                        if lhs in label:
                            fused_body.append(f'{label}: ')

    fused_body.append("")

    warm_up = True if group_idx == warm_up_idx else False
    fused_body.append('    }')
    fused_body.append('}')
    kernel_code = '\n'.join(fused_body) + '\n'
    if use_cc_preload:
        other_inputs = set(other_inputs) | set(cc_offsets_pre.keys())
    else:
        other_inputs = {name for name in other_inputs if not name.startswith("CC__")}
    meta_matchstar_inputs = matchstar_inputs
    if not use_cc_preload:
        meta_matchstar_inputs = [
            {k: v for k, v in inputs.items() if not k.startswith("CC__")}
            if isinstance(inputs, dict) else inputs
            for inputs in matchstar_inputs
        ]
    meta_matchstar_dep_inputs = sorted(dependent_matchstar_inputs)
    if not use_cc_preload:
        meta_matchstar_dep_inputs = sorted(
            name for name in dependent_matchstar_inputs if not name.startswith("CC__")
        )
    meta_used_basis = sorted(used_basis_set) if not use_cc_preload else sorted(direct_basis_set)
    meta = {
        'name': fused_kname,
        'inputs' : sorted(other_inputs),
        'outputs': sorted(global_outputs),
        'matchstar_inputs': meta_matchstar_inputs,
        'matchstar_outputs': matchstar_outputs,
        'used_basis': meta_used_basis,
        'idx': group_idx,
        'matchstar_dep_inputs': meta_matchstar_dep_inputs,
        'matchstar_dep_outputs' : matchstar_dep_outputs_list,
        'op': 'fused',
        'output_instr_map' : output_instr_map,
        'ordered_outputs' : ordered_outputs,
        'warm_up': warm_up,
        'kernel_groups' : 0,
        'cc_params': sorted(cc_param_names),
    }
    meta["kernel_groups"] = kernel_groups_len
    return kernel_code, meta



def generate_fused_rewrite_kernels_with_no_cc_store(
    codegen_obj: object,
    kernel_groups: List[List[object]],
    blocksize: int = 128,
    use_mem_reuse: bool = False,
    append_store_kernel_ids: List[int] | None = None,
    use_zero_skip: bool = False,
    memory_ctx: Optional[Dict[str, Any]] = None,
    adaptive: str = "None",
    kernel0_defer_cc_store: bool = False,
) -> Dict:
    default_logger.info("[CodeGenShiftRewriteNoCC] enter generate_fused_rewrite_kernels_with_no_cc_store")

    def _order_instrs_by_deps(items: List[object]) -> List[object]:
        lhs_to_inst: Dict[str, object] = {}
        for inst in items:
            lhs = getattr(inst, "lhs", "") or ""
            if lhs:
                lhs_to_inst[lhs] = inst

        idx_map = {id(inst): i for i, inst in enumerate(items)}
        indeg: Dict[object, int] = {inst: 0 for inst in items}
        succs: Dict[object, Set[object]] = {inst: set() for inst in items}
        for inst in items:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                dep = lhs_to_inst.get(name)
                if dep is None or dep is inst:
                    continue
                if inst not in succs[dep]:
                    succs[dep].add(inst)
                    indeg[inst] += 1

        ready = [inst for inst, d in indeg.items() if d == 0]
        ready.sort(key=lambda x: idx_map.get(id(x), 0))
        ordered: List[object] = []
        while ready:
            cur = ready.pop(0)
            ordered.append(cur)
            for nxt in succs[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
            if ready:
                ready.sort(key=lambda x: idx_map.get(id(x), 0))

        if len(ordered) != len(items):
            return items
        return ordered

    def _extract_cc_dependency_chains_from_kernel0(
        groups: List[List[object]],
    ) -> Dict[str, List[Dict[str, Any]]]:
        if not groups or not groups[0]:
            return {}
        lhs_map: Dict[str, Dict[str, Any]] = {}
        for inst in groups[0]:
            lhs = getattr(inst, "lhs", "") or ""
            rhs = getattr(inst, "rhs", "") or ""
            if not lhs or not rhs:
                continue
            lhs_map[lhs] = {
                "lhs": lhs,
                "rhs": _strip_semicolon(rhs),
                "idx": getattr(inst, "idx", None),
            }
        deps: Dict[str, Set[str]] = {name: set() for name in lhs_map}
        for name, entry in lhs_map.items():
            rhs = entry.get("rhs", "") or ""
            idents = _collect_idents(rhs)
            for ident in idents:
                if ident in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(ident):
                    continue
                if ident in lhs_map and ident != name:
                    deps[name].add(ident)
        chains: Dict[str, List[Dict[str, Any]]] = {}
        for name in lhs_map:
            if not name.startswith("CC__"):
                continue
            seen: Set[str] = set()
            stack = [name]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                for dep in deps.get(cur, set()):
                    if dep not in seen:
                        stack.append(dep)
            chain_entries = [lhs_map[n] for n in seen if n in lhs_map]
            chain_entries.sort(key=lambda e: e.get("idx", 0) if isinstance(e.get("idx"), int) else 0)
            chains[name] = chain_entries
        return chains

    mem_ctx_local = memory_ctx or {}
    cc_dependency_chains = mem_ctx_local.get("cc_dependency_chains", {}) or {}
    if not cc_dependency_chains:
        cc_dependency_chains = _extract_cc_dependency_chains_from_kernel0(kernel_groups)
        mem_ctx_local["cc_dependency_chains"] = cc_dependency_chains
    # print(f"[CodeGenShiftRewriteNoCC] cc_dependency_chains keys: {list(cc_dependency_chains.keys())}")
    if cc_dependency_chains:
        codegen_obj._mem_reuse_summary["cc_recompute"] = {
            name: {
                "chain": chain,
                "basis_inputs": mem_ctx_local.get("cc_recompute_plan", {}).get(name, {}).get("basis_inputs", []),
            }
            for name, chain in cc_dependency_chains.items()
        }

    parts = []
    parts.append('#if 1')
    # Header
    parts.extend(pybind_includes_block())
    parts.append(header_includes_block(blocksize))
    parts.append(cuda_macro_block())
    parts.append(gpu_timer_struct())

    parts.append('#endif\n')

    parts.append('#if 1\n')
    parts.append('extern "C" {\n')
    kernels_meta = []
    
    kernel_id_set = set(append_store_kernel_ids) if append_store_kernel_ids is not None else None
    if cc_dependency_chains:
        try:
            log_path = Path("logs/cc_dependency_chains.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
            lines: List[str] = ["[CodeGenShiftRewriteNoCC] CC dependency chains:"]
            for cc_name, chain in cc_dependency_chains.items():
                lines.append(f"[CodeGenShiftRewriteNoCC] {cc_name}:")
                for entry in chain:
                    lhs = entry.get("lhs", "")
                    rhs = entry.get("rhs", "")
                    idx = entry.get("idx", None)
                    idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                    lines.append(f"[CodeGenShiftRewriteNoCC]   [{idx_str}] {lhs} = {rhs}")
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            pass

    load_model_log = Path("logs/cc_basis_load_model.log")
    try:
        load_model_log.parent.mkdir(parents=True, exist_ok=True)
        load_model_log.write_text("", encoding="utf-8")
    except Exception:
        pass
    preload_blocks_log = Path("logs/preload_blocks.log")
    try:
        preload_blocks_log.parent.mkdir(parents=True, exist_ok=True)
        preload_blocks_log.write_text("", encoding="utf-8")
    except Exception:
        pass
    load_model_stats: List[Dict[str, Any]] = []

    def _expand_cc_chain(target: str, chain: List[Dict[str, Any]]) -> tuple[List[int], str]:
        lhs_map: Dict[str, str] = {}
        for entry in chain:
            lhs = entry.get("lhs") or ""
            rhs = entry.get("rhs") or ""
            if lhs and rhs:
                lhs_map[lhs] = rhs

        expr = lhs_map.get(target, target)
        basis_inputs: Set[int] = set()
        basis_pat = re.compile(r"basis(?:\[(\d+)\]|(\d+))")

        # Expand intermediate names until only basis terms remain or no progress.
        prev = None
        while expr != prev:
            prev = expr
            for name, rhs in lhs_map.items():
                expr = re.sub(rf"\b{re.escape(name)}\b", f"({rhs})", expr)
            for match in basis_pat.finditer(expr):
                val = match.group(1) or match.group(2)
                if val is not None:
                    basis_inputs.add(int(val))

        return sorted(basis_inputs), expr

    def _collect_cc_names_used(
        ordered: List[object],
        ms_inputs: List[dict],
        dep_inputs: Set[str],
    ) -> Set[str]:
        names: Set[str] = set()
        for inst in ordered:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if name.startswith("CC__"):
                    names.add(name)
        for entry in ms_inputs:
            if isinstance(entry, dict):
                for name in entry.keys():
                    if isinstance(name, str) and name.startswith("CC__"):
                        names.add(name)
        for name in dep_inputs:
            if isinstance(name, str) and name.startswith("CC__"):
                names.add(name)
        return names

    def _collect_cc_offsets(
        ordered: List[object],
        ms_inputs: List[dict],
        dep_inputs: Set[str],
    ) -> Dict[str, Set[int]]:
        offsets: Dict[str, Set[int]] = defaultdict(set)
        for inst in ordered:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            if not _is_advance(rhs):
                continue
            idents = _collect_idents(rhs)
            src = None
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                src = name
                break
            if not src or not src.startswith("CC__"):
                continue
            adv_match = ADVANCE_RE.search(rhs)
            adv_shift = int(adv_match.group(2)) if adv_match else 1
            word_shift = (adv_shift + 31) // 32
            offsets[src].add(word_shift)
            offsets[src].add(word_shift - 1)
        for inst in ordered:
            rhs = _strip_semicolon(getattr(inst, "rhs", ""))
            if _is_advance(rhs) or _is_matchstar(rhs):
                continue
            idents = _collect_idents(rhs)
            for name in idents:
                if name in ('pablo', 'Advance', 'MatchStar', 'Match'):
                    continue
                if BASIS_RE.match(name):
                    continue
                if name.startswith("CC__"):
                    offsets[name].add(0)
        for entry in ms_inputs:
            if isinstance(entry, dict):
                for name in entry.keys():
                    if isinstance(name, str) and name.startswith("CC__"):
                        offsets[name].add(0)
        for name in dep_inputs:
            if isinstance(name, str) and name.startswith("CC__"):
                offsets[name].add(0)
        return offsets

    def _compute_load_model_for_kernel(
        ordered: List[object],
        ms_inputs: List[dict],
        dep_inputs: Set[str],
        mem_ctx: Dict[str, Any],
    ) -> tuple[int, int]:
        cc_chain_map: Dict[str, List[Dict[str, Any]]] = mem_ctx.get("cc_dependency_chains", {}) or {}
        cc_plan_map: Dict[str, Dict[str, Any]] = mem_ctx.get("cc_recompute_plan", {}) or {}
        cc_names_used = _collect_cc_names_used(ordered, ms_inputs, dep_inputs)
        cc_basis_inputs: Dict[str, List[int]] = {}
        for cc_name in sorted(cc_names_used):
            basis_inputs = cc_plan_map.get(cc_name, {}).get("basis_inputs", []) or []
            chain_exprs = cc_chain_map.get(cc_name, []) or []
            if chain_exprs and not basis_inputs:
                chain_basis, _ = _expand_cc_chain(cc_name, chain_exprs)
                basis_inputs = chain_basis
            if basis_inputs:
                cc_basis_inputs[cc_name] = sorted(set(basis_inputs))

        cc_offsets = _collect_cc_offsets(ordered, ms_inputs, dep_inputs)
        basis_offsets: Dict[int, Set[int]] = defaultdict(set)
        for src, offsets in sorted(cc_offsets.items()):
            basis_list = cc_basis_inputs.get(src, [])
            if not basis_list:
                continue
            for b in basis_list:
                for offset in offsets:
                    basis_offsets[b].add(offset)

        cc_loads = sum(len(offsets) for offsets in cc_offsets.values())
        basis_loads = sum(len(offsets) for offsets in basis_offsets.values())
        return cc_loads, basis_loads

    # Kernel emission pipeline:
    # 1) Collect IO/basis/matchstar metadata from instructions.
    # 2) Collect CC dependency info and derive basis usage for CC recompute.
    # 3) Build kernel params, then emit preload blocks (basis -> CC -> other).
    # 4) Precompute Advance() temporaries, then emit main compute/store body.
    # 5) Assemble kernel code + meta.
    # Move any non-CC, global outputs from kernel0 into kernel1.
    use_fusion_all_test = bool(mem_ctx_local.get("use_fusion_all_test"))
    kernel0_log = Path("logs/kernel0_cc_outputs.log")
    try:
        kernel0_log.parent.mkdir(parents=True, exist_ok=True)
        kernel0_log.write_text("", encoding="utf-8")
    except Exception:
        pass
    kernel0_noncc_log = Path("logs/kernel0_noncc_global_outputs.log")
    try:
        kernel0_noncc_log.parent.mkdir(parents=True, exist_ok=True)
        kernel0_noncc_log.write_text("", encoding="utf-8")
    except Exception:
        pass
    if use_fusion_all_test:
        return generate_fused_rewrite_kernels_fusion_all(
            codegen_obj=codegen_obj,
            kernel_groups=kernel_groups,
            blocksize=blocksize,
            use_mem_reuse=use_mem_reuse,
            use_zero_skip=use_zero_skip,
            memory_ctx=mem_ctx_local,
        )
    kernel0_extra_instrs: List[object] = []
    if kernel_groups:
        for inst in kernel_groups[0]:
            lhs = getattr(inst, "lhs", "") or ""
            if not lhs or lhs.startswith("CC__"):
                continue
            io = getattr(inst, "kernel_io", None) or {}
            if io.get("output", "global") != "global":
                continue
            kernel0_extra_instrs.append(inst)
    if kernel0_extra_instrs:
        # Kernel1 will execute these; avoid preloading their outputs.
        mem_ctx_local["kernel1_skip_preload"] = {
            getattr(inst, "lhs", "") for inst in kernel0_extra_instrs if getattr(inst, "lhs", "")
        }
    if kernel0_extra_instrs:
        try:
            lines = ["[CodeGenShiftRewriteNoCC] kernel0 non-CC global outputs moved to kernel1:"]
            for inst in kernel0_extra_instrs:
                lhs = getattr(inst, "lhs", "") or ""
                rhs = _strip_semicolon(getattr(inst, "rhs", "") or "")
                idx = getattr(inst, "idx", None)
                idx_str = f"{idx:04d}" if isinstance(idx, int) else "----"
                lines.append(f"[CodeGenShiftRewriteNoCC]   [{idx_str}] {lhs} = {rhs}")
            with kernel0_noncc_log.open("a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
        except Exception:
            pass
    adaptive_mode = (adaptive or "None").lower()
    cc_basis_load_threshold = mem_ctx_local.get("cc_basis_load_threshold", CC_BASIS_LOAD_THRESHOLD)
    store_cc_kernel_ids = None
    if adaptive_mode == "all":
        store_cc_kernel_ids = range(1, len(kernel_groups))
    elif adaptive_mode == "none":
        store_cc_kernel_ids = None
        # default_logger.info("[CodeGenShiftRewriteNoCC][Adaptive] mode=none (basis preload for all kernels)")
    elif adaptive_mode == "use_model":
        store_cc_kernel_ids = []
        default_logger.info("[CodeGenShiftRewriteNoCC][Adaptive] mode=none (basis preload for all kernels)")
        for group_idx, instrs in enumerate(kernel_groups):
            if group_idx == 0:
                continue
            ordered_instrs = _order_instrs_by_deps(instrs)
            matchstar_inputs: List[dict] = []
            dependent_matchstar_inputs: Set[str] = set()
            for inst in ordered_instrs:
                rhs = getattr(inst, "rhs", "")
                io = getattr(inst, "kernel_io", None) or {}
                if _is_matchstar(rhs):
                    matchstar_inputs.append(io.get("inputs", []))
                matchstar_deps = io.get("matchstar_deps", []) or []
                if matchstar_deps:
                    matchstar_dep_inputs = [
                        list(dep.get("inputs") or dep.get("args", []))
                        for dep in matchstar_deps
                    ]
                    for inputs in matchstar_dep_inputs:
                        if len(inputs) >= 2:
                            dependent_matchstar_inputs.add(inputs[0])
                            dependent_matchstar_inputs.add(inputs[1])

            cc_loads, basis_loads = _compute_load_model_for_kernel(
                ordered_instrs, matchstar_inputs, dependent_matchstar_inputs, mem_ctx_local
            )
            # If basis has no mapping, keep CC preload for safety.
            if basis_loads == 0:
                store_cc_kernel_ids.append(group_idx)
                # default_logger.info(
                #     f"[CodeGenShiftRewriteNoCC][Adaptive] kernel={group_idx} "
                #     f"cc_loads={cc_loads} basis_loads={basis_loads} -> cc preload (no basis mapping)"
                # )
                continue
            if cc_loads >= basis_loads * cc_basis_load_threshold:
                # default_logger.info(
                #     f"[CodeGenShiftRewriteNoCC][Adaptive] kernel={group_idx} "
                #     f"cc_loads={cc_loads} basis_loads={basis_loads} "
                #     f"threshold={cc_basis_load_threshold} -> basis preload"
                # )
                continue
            store_cc_kernel_ids.append(group_idx)
            default_logger.info(
                f"[CodeGenShiftRewriteNoCC][Adaptive] kernel={group_idx} "
                f"cc_loads={cc_loads} basis_loads={basis_loads} "
                f"threshold={cc_basis_load_threshold} -> cc preload"
            )
    else:
        store_cc_kernel_ids = None
        # default_logger.info(
        #     f"[CodeGenShiftRewriteNoCC][Adaptive] mode={adaptive_mode} (fallback to none)"
        # )
    has_cc_preload = store_cc_kernel_ids is not None and len(kernel_groups) > 1
    skip_kernel0 = not has_cc_preload
    if use_fusion_all_test:
        skip_kernel0 = False
    warm_up_idx = 0 if not skip_kernel0 else 1
    cc_used_after_kernel0: Set[str] = set()
    kernel0_code: Optional[str] = None
    kernel0_meta: Optional[Dict[str, Any]] = None
    # start_idx = 0 if not skip_kernel0 else 1
    # for group_idx in range(start_idx, len(kernel_groups)):
    generated_dependent_matchstar = set()
    for group_idx in range(1, len(kernel_groups)):
        instrs = kernel_groups[group_idx]
        use_cc_preload = store_cc_kernel_ids is not None and group_idx in store_cc_kernel_ids
        instrs_to_emit = instrs
        if group_idx == 1 and kernel0_extra_instrs:
            instrs_to_emit = kernel0_extra_instrs + instrs
        if use_cc_preload:
            kernel_code, meta = _emit_kernel_cc_preload(
                group_idx,
                instrs_to_emit,
                len(kernel_groups),
                warm_up_idx,
                None,
                kernel0_defer_cc_store,
                mem_ctx_local,
                kernel0_log,
                use_mem_reuse,
                use_zero_skip,
                _order_instrs_by_deps,
                _collect_cc_names_used,
                _expand_cc_chain,
                _collect_cc_offsets,
                load_model_log,
                load_model_stats,
                generated_dependent_matchstar=generated_dependent_matchstar
            )
        else:
            kernel_code, meta = _emit_kernel_basis_preload(
                group_idx,
                instrs_to_emit,
                len(kernel_groups),
                warm_up_idx,
                None,
                kernel0_defer_cc_store,
                mem_ctx_local,
                kernel0_log,
                use_mem_reuse,
                use_zero_skip,
                _order_instrs_by_deps,
                _collect_cc_names_used,
                _expand_cc_chain,
                _collect_cc_offsets,
                load_model_log,
                load_model_stats,
                generated_dependent_matchstar=generated_dependent_matchstar
            )
        parts.append(kernel_code)
        kernels_meta.append(meta)
        # print(f"[CodeGenShiftRewriteNoCC] emitted kernel{group_idx} {meta['cc_params']=}")
        # Collect CC params from per-kernel param_list (via meta["cc_params"]).
        if not use_fusion_all_test:
            for name in meta.get("cc_params", []):
                if isinstance(name, str) and name.startswith("CC__"):
                    cc_used_after_kernel0.add(name)

    if not skip_kernel0 and not use_fusion_all_test:
        default_logger.info(f"[CodeGenShiftRewriteNoCC] kernel0 target CC count={len(cc_used_after_kernel0)}, ")
        if len(cc_used_after_kernel0) < 50:
            default_logger.info(
                f"cc_used_after_kernel0={sorted(cc_used_after_kernel0)}"
            )
        group_idx = 0
        instrs = kernel_groups[0]
        instrs_to_emit = instrs
        kernel_code, meta = _emit_kernel0(
            group_idx,
            instrs_to_emit,
            len(kernel_groups),
            warm_up_idx,
            cc_used_after_kernel0,
            kernel0_defer_cc_store,
            mem_ctx_local,
            kernel0_log,
            use_mem_reuse,
            use_zero_skip,
            _order_instrs_by_deps,
            _collect_cc_names_used,
            _expand_cc_chain,
            _collect_cc_offsets,
            load_model_log,
            load_model_stats,
        )
        kernel0_code = kernel_code
        kernel0_meta = meta

    if kernel0_code and kernel0_meta:
        parts.append(kernel0_code)
        kernels_meta.insert(0, kernel0_meta)
    parts.append('} // extern "C"\n')
    parts.append("#endif\n")
    cuda_source = '\n'.join(parts)
    result = {
        'cuda_source': cuda_source,
        'kernels': kernels_meta,
    }
    return result


def generate_fused_rewrite_kernels_with_no_cc_store_memreuse(
    codegen_obj: object,
    kernel_groups: List[List[object]],
    blocksize: int = 128,
    append_store_kernel_ids: List[int] | None = None,
    use_zero_skip: bool = False,
    memory_ctx: Optional[Dict[str, Any]] = None,
    adaptive: str = "None",
    kernel0_defer_cc_store: bool = False,
) -> Dict:
    return generate_fused_rewrite_kernels_with_no_cc_store(
        codegen_obj=codegen_obj,
        kernel_groups=kernel_groups,
        blocksize=blocksize,
        use_mem_reuse=True,
        append_store_kernel_ids=append_store_kernel_ids,
        use_zero_skip=use_zero_skip,
        memory_ctx=memory_ctx,
        adaptive=adaptive,
        kernel0_defer_cc_store=kernel0_defer_cc_store,
    )

def _emit_kernel0(
    group_idx: int,
    instrs_to_emit: List[object],
    kernel_groups_len: int,
    warm_up_idx: int,
    cc_kernel0_targets: Optional[Set[str]],
    kernel0_defer_cc_store: bool,
    mem_ctx_local: Dict[str, Any],
    kernel0_log: Path,
    use_mem_reuse: bool,
    use_zero_skip: bool,
    order_instrs_fn,
    collect_cc_names_used_fn,
    expand_cc_chain_fn,
    collect_cc_offsets_fn,
    load_model_log: Path,
    load_model_stats: List[Dict[str, Any]],
) -> tuple[str, Dict[str, Any]]:
    return _emit_kernel_common(
        group_idx,
        instrs_to_emit,
        False,
        kernel_groups_len,
        warm_up_idx,
        cc_kernel0_targets,
        kernel0_defer_cc_store,
        mem_ctx_local,
        kernel0_log,
        use_mem_reuse,
        use_zero_skip,
        order_instrs_fn,
        collect_cc_names_used_fn,
        expand_cc_chain_fn,
        collect_cc_offsets_fn,
        load_model_log,
        load_model_stats,
    )


def _emit_kernel_basis_preload(
    group_idx: int,
    instrs_to_emit: List[object],
    kernel_groups_len: int,
    warm_up_idx: int,
    cc_kernel0_targets: Optional[Set[str]],
    kernel0_defer_cc_store: bool,
    mem_ctx_local: Dict[str, Any],
    kernel0_log: Path,
    use_mem_reuse: bool,
    use_zero_skip: bool,
    order_instrs_fn,
    collect_cc_names_used_fn,
    expand_cc_chain_fn,
    collect_cc_offsets_fn,
    load_model_log: Path,
    load_model_stats: List[Dict[str, Any]],
    generated_dependent_matchstar: Set()
) -> tuple[str, Dict[str, Any]]:
    return _emit_kernel_common(
        group_idx,
        instrs_to_emit,
        False,
        kernel_groups_len,
        warm_up_idx,
        cc_kernel0_targets,
        kernel0_defer_cc_store,
        mem_ctx_local,
        kernel0_log,
        use_mem_reuse,
        use_zero_skip,
        order_instrs_fn,
        collect_cc_names_used_fn,
        expand_cc_chain_fn,
        collect_cc_offsets_fn,
        load_model_log,
        load_model_stats,
        generated_dependent_matchstar=generated_dependent_matchstar
    )


def _emit_kernel_cc_preload(
    group_idx: int,
    instrs_to_emit: List[object],
    kernel_groups_len: int,
    warm_up_idx: int,
    cc_kernel0_targets: Optional[Set[str]],
    kernel0_defer_cc_store: bool,
    mem_ctx_local: Dict[str, Any],
    kernel0_log: Path,
    use_mem_reuse: bool,
    use_zero_skip: bool,
    order_instrs_fn,
    collect_cc_names_used_fn,
    expand_cc_chain_fn,
    collect_cc_offsets_fn,
    load_model_log: Path,
    load_model_stats: List[Dict[str, Any]],
    generated_dependent_matchstar: Set()
) -> tuple[str, Dict[str, Any]]:
    return _emit_kernel_common(
        group_idx,
        instrs_to_emit,
        True,
        kernel_groups_len,
        warm_up_idx,
        cc_kernel0_targets,
        kernel0_defer_cc_store,
        mem_ctx_local,
        kernel0_log,
        use_mem_reuse,
        use_zero_skip,
        order_instrs_fn,
        collect_cc_names_used_fn,
        expand_cc_chain_fn,
        collect_cc_offsets_fn,
        load_model_log,
        load_model_stats,
        generated_dependent_matchstar=generated_dependent_matchstar
    )


def _emit_kernel_fusion_all_test(
    group_idx: int,
    instrs_to_emit: List[object],
    kernel_groups_len: int,
    warm_up_idx: int,
    kernel0_log: Path,
    kernel0_defer_cc_store: bool,
    mem_ctx_local: Dict[str, Any],
    use_mem_reuse: bool,
    use_zero_skip: bool,
    order_instrs_fn,
    collect_cc_names_used_fn,
    expand_cc_chain_fn,
    collect_cc_offsets_fn,
    load_model_log: Path,
    load_model_stats: List[Dict[str, Any]],
) -> tuple[str, Dict[str, Any]]:
    rebuild_kernel_io_old_style(instrs_to_emit)
    return _emit_kernel_basis_preload(
        group_idx,
        instrs_to_emit,
        kernel_groups_len,
        warm_up_idx,
        None,
        kernel0_defer_cc_store,
        mem_ctx_local,
        kernel0_log,
        use_mem_reuse,
        use_zero_skip,
        order_instrs_fn,
        collect_cc_names_used_fn,
        expand_cc_chain_fn,
        collect_cc_offsets_fn,
        load_model_log,
        load_model_stats,
    )
