"""
Opt3 parameter defaults (centralized for easy tuning).
"""
from __future__ import annotations

import re
import os
import subprocess
from functools import lru_cache
from typing import Optional

# Threshold multiplier: max_globals_per_kernel = avg_chain_len * OPT3_CHAIN_ETA_DEFAULT
OPT3_CHAIN_ETA_DEFAULT = 0.0
# Kernel target weighting: K_target = ceil(K_dp + alpha * (K_opt2 - K_dp))
OPT3_K_TARGET_ALPHA_DEFAULT = 0.2

# Enable stage2 split (partial-chain-aware split) by default.
OPT3_ENABLE_STAGE2_DEFAULT = True # False # 

# Phase2 policy:
# True  -> original behavior: if full-chain length exceeds threshold, split in phase2.
# False -> defer to phase3 when partial-chain pressure dominates (full_len < partial_len).
OPT3_PHASE2_ALWAYS_SPLIT_DEFAULT = True

# When OPT3_PHASE2_ALWAYS_SPLIT_DEFAULT is False, defer phase2 split if:
#   full_chain_total_len < partial_chain_total_len * OPT3_PHASE2_PARTIAL_DOMINANCE_COEFF
OPT3_PHASE2_PARTIAL_DOMINANCE_COEFF = 0.6

# Non-chain split policy in opt3 final adjustment stage:
# False -> existing behavior: create one new sub-kernel and move non-chain with legality rollback.
# True  -> create m sub-kernels and average-split non-chain across them (m = ceil(non_chain/threshold)).
OPT3_NON_CHAIN_MULTI_SPLIT_DEFAULT = True # False # 

# Per-app default eta when no pct-specific profile is available.
# Add or tune values here by app.
_OPT3_CHAIN_ETA_BY_APP = {
    "Brill": 2.0,
    "CAV": 2.5,
    "DS": 2.0,
    "Pro": 2.0,
    "Snort": 2.0,
    "Yara": 2.0,
    "Bro": 2.0,
    "EM": 2.0,
    "Ran1": 2.0,
    "TCP": 2.0,
}

_OPT3_CHAIN_ETA_BY_APP_PCT_BKUP = {
    "Brill": {
        10: 0.0, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "CAV": {
        10: 3.5, 20: 0.1, 30: 3.0, 40: 0.5, 50: 1.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "DS": {
        10: 1.5, 20: 2.0, 30: 1.0, 40: 1.5, 50: 1.5,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "Pro": {
        10: 2.5, 20: 3.5, 30: 3.0, 40: 3.0, 50: 3.0,
        # 10: 2.5, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 3.0, 70: 3.0, 80: 3.0, 90: 3.0, 100: 3.0,
    },
    "Snort": {
        10: 4.5, 20: 4.5, 30: 10.0, 40: 8.0, 50: 6.0,
        60: 0.0, 70: 4.0, 80: 4.0, 90: 3.0, 100: 3.0,
    },
    "Yara": {
        10: 2.5, 20: 3.0, 30: 2.5, 40: 2.5, 50: 3.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "Bro": {
        10: 0.0, 20: 5.0, 30: 3.0, 40: 4.0, 50: 4.0,
        60: 2.5, 70: 3.5, 80: 3.5, 90: 4.0, 100: 3.0,
    },
    "EM": {
        10: 1.0, 20: 2.0, 30: 0.0, 40: 2.0, 50: 2.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "Ran1": {
        10: 0.0, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "TCP": {
        10: 0.5, 20: 0.0, 30: 1.5, 40: 0.1, 50: 0.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
}

'''
# Per-app pct overrides (10pct/20pct/...).
# Keys are integer pct values. Fill in app-specific tuned values as needed.
_OPT3_CHAIN_ETA_BY_APP_PCT = {
    "Brill": {
        10: 0.0, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "CAV": {
        10: 50, 20: 10, 30: 20, 40: 10, 50: 10,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 10.0, 70: 10.0, 80: 30.0, 90: 10.0, 100: 20.0,
    },
    "DS": {
        10: 20, 20: 20, 30: 10, 40: 10, 50: 20,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
    "Pro": {
        10: 20, 20: 20, 30: 20, 40: 20, 50: 20,
        # 10: 2.5, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
    "Snort": {
        10: 20, 20: 20, 30: 50, 40: 50, 50: 50,
        # 60: 0.0, 70: 4.0, 80: 4.0, 90: 3.0, 100: 3.0,
        60: 50.0, 70: 30.0, 80: 20.0, 90: 30.0, 100: 30.0,
    },
    "Yara": {
        10: 20, 20: 20, 30: 20, 40: 20, 50: 20,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
    "Bro": {
        10: 40, 20: 20, 30: 40, 40: 30, 50: 30,
        # 60: 2.5, 70: 3.5, 80: 3.5, 90: 4.0, 100: 3.0,
        60: 40.0, 70: 40.0, 80: 30.0, 90: 20.0, 100: 30.0,
    },
    "EM": {
        10: 40, 20: 40, 30: 40, 40: 40, 50: 40,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 40.0, 70: 30.0, 80: 30.0, 90: 40.0, 100: 30.0,
    },
    "Ran1": {
        10: 10, 20: 20, 30: 40, 40: 20, 50: 40,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 40.0, 70: 30.0, 80: 30.0, 90: 20.0, 100: 20.0,
    },
    "TCP": {
        10: 20, 20: 20, 30: 20, 40: 20, 50: 20,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
}

'''

_OPT3_CHAIN_ETA_BY_APP_PCT = {
    "Brill": {
        10: 0.0, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "CAV": {
        10: 50, 20: 10, 30: 20, 40: 10, 50: 10,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 10.0, 70: 10.0, 80: 30.0, 90: 20.0, 100: 20.0,
    },
    "DS": {
        10: 20, 20: 20, 30: 20, 40: 10, 50: 20,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
    "Pro": {
        10: 20, 20: 20, 30: 20, 40: 20, 50: 20,
        # 10: 2.5, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
    "Snort": {
        10: 30, 20: 30, 30: 50, 40: 50, 50: 50,
        # 60: 0.0, 70: 4.0, 80: 4.0, 90: 3.0, 100: 3.0,
        60: 50.0, 70: 30.0, 80: 20.0, 90: 30.0, 100: 30.0,
    },
    "Yara": {
        10: 20, 20: 30, 30: 20, 40: 20, 50: 30,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 30.0, 70: 30.0, 80: 30.0, 90: 20.0, 100: 30.0,
    },
    "Bro": {
        10: 40, 20: 20, 30: 40, 40: 30, 50: 30,
        # 60: 2.5, 70: 3.5, 80: 3.5, 90: 4.0, 100: 3.0,
        60: 40.0, 70: 40.0, 80: 30.0, 90: 20.0, 100: 30.0,
    },
    "EM": {
        10: 40, 20: 40, 30: 40, 40: 40, 50: 40,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 40.0, 70: 40.0, 80: 40.0, 90: 40.0, 100: 40.0,
    },
    "Ran1": {
        10: 30, 20: 20, 30: 40, 40: 30, 50: 40,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 40.0, 70: 30.0, 80: 30.0, 90: 30.0, 100: 30.0,
    },
    "TCP": {
        10: 20, 20: 20, 30: 30, 40: 20, 50: 20,
        # 60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
}


_OPT3_CHAIN_ETA_BY_APP_PCT_PRO5000 = {
    "Brill": {
        10: 0.0, 20: 0.0, 30: 0.0, 40: 0.0, 50: 0.0,
        60: 0.0, 70: 0.0, 80: 0.0, 90: 0.0, 100: 0.0,
    },
    "CAV": {
        10: 50, 20: 10, 30: 20, 40: 10, 50: 20,
        60: 10.0, 70: 10.0, 80: 30.0, 90: 20.0, 100: 20.0,
    },
    "DS": {
        10: 20, 20: 20, 30: 20, 40: 20, 50: 20,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
    "Pro": {
        10: 30, 20: 30, 30: 30, 40: 30, 50: 30,
        60: 20.0, 70: 30.0, 80: 30.0, 90: 30.0, 100: 30.0,
    },
    "Snort": {
        10: 30, 20: 30, 30: 50, 40: 50, 50: 50,
        60: 50.0, 70: 30.0, 80: 20.0, 90: 30.0, 100: 30.0,
    },
    "Yara": {
        10: 20, 20: 30, 30: 20, 40: 20, 50: 30,
        60: 30.0, 70: 30.0, 80: 30.0, 90: 20.0, 100: 30.0,
    },
    "Bro": {
        10: 40, 20: 20, 30: 40, 40: 30, 50: 30,
        60: 40.0, 70: 40.0, 80: 30.0, 90: 20.0, 100: 30.0,
    },
    "EM": {
        10: 40, 20: 40, 30: 40, 40: 40, 50: 40,
        60: 40.0, 70: 40.0, 80: 40.0, 90: 40.0, 100: 40.0,
    },
    "Ran1": {
        10: 30, 20: 20, 30: 40, 40: 30, 50: 40,
        60: 40.0, 70: 30.0, 80: 30.0, 90: 30.0, 100: 30.0,
    },
    "TCP": {
        10: 20, 20: 20, 30: 30, 40: 20, 50: 20,
        60: 20.0, 70: 20.0, 80: 20.0, 90: 20.0, 100: 20.0,
    },
}



_APP_ALIAS = {
    # Canonical keys follow app_abbrev / samples dir names.
    "BRILL": "Brill",
    "CAV": "CAV",
    "DOTSTAR": "DS",
    "DS": "DS",
    "PROTOMATA": "Pro",
    "PRO": "Pro",
    "SNORT": "Snort",
    "YARA": "Yara",
    "BRO": "Bro",
    "BRO217": "Bro",
    "EXACTMATCH": "EM",
    "EM": "EM",
    "RANGES1": "Ran1",
    "RAN1": "Ran1",
    "TCP": "TCP",
}


def _norm_app_name(app_name: Optional[str]) -> str:
    if not app_name:
        return ""
    key = str(app_name).strip().upper()
    return _APP_ALIAS.get(key, key)


def _extract_pct_from_pablo_path(pablo_path: Optional[str]) -> Optional[int]:
    if not pablo_path:
        return None
    text = str(pablo_path)
    # Supports both "...10pct..." and "...sample_10_pct...".
    m = re.search(r"(\d+)\s*pct", text, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    m = re.search(r"sample_(\d+)_pct", text, flags=re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None


@lru_cache(maxsize=1)
def _detect_gpu_name() -> str:
    full_name = ""
    try:
        cmd = ["nvidia-smi"]
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible_devices:
            cmd.extend(["-i", visible_devices.split(",", 1)[0].strip()])
        cmd.extend(["--query-gpu=name", "--format=csv,noheader"])
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            encoding="utf-8",
        )
        full_name = result.stdout.strip().split("\n")[0].strip()
        if not full_name:
            return ""
        cleaned_name = re.sub(r"NVIDIA\s+GeForce\s+RTX\s*", "", full_name, flags=re.IGNORECASE).strip()
        return cleaned_name if cleaned_name else full_name
    except Exception:
        return ""


def resolve_opt3_chain_eta(
    app_name: Optional[str],
    pablo_path: Optional[str],
    default: float = OPT3_CHAIN_ETA_DEFAULT,
) -> float:
    def _to_eta_or_zero(v: object, fallback: float) -> float:
        if v is None:
            return float(fallback)
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return float(fallback)
            if s.upper() in {"N/A", "NA", "NONE", "NULL"}:
                return 0.0
            try:
                return float(s)
            except Exception:
                return 0.0
        try:
            return float(v)
        except Exception:
            return 0.0

    app_key = _norm_app_name(app_name)
    pct = _extract_pct_from_pablo_path(pablo_path)
    gpu_name = _detect_gpu_name()
    profile = (_OPT3_CHAIN_ETA_BY_APP_PCT_PRO5000
               if re.search(r"\bPRO\s*5000\b", gpu_name, flags=re.IGNORECASE)
               else _OPT3_CHAIN_ETA_BY_APP_PCT)
    if app_key:
        pct_map = profile.get(app_key, {})
        if pct is not None and pct in pct_map:
            return _to_eta_or_zero(pct_map[pct], default)
        if app_key in _OPT3_CHAIN_ETA_BY_APP:
            return _to_eta_or_zero(_OPT3_CHAIN_ETA_BY_APP[app_key], default)
    return _to_eta_or_zero(default, OPT3_CHAIN_ETA_DEFAULT)
