#!/usr/bin/env bash
# Source this file before running a component manually.
ae_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export OMNIBIT_AE_ROOT="${ae_root}"
export BITGEN_ROOT="${ae_root}/baseline/BitGen"
export PYTHONPATH="${ae_root}:${ae_root}/src:${ae_root}/src/omnibit:${BITGEN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${BITGEN_ROOT}/parabix-devel/build:${BITGEN_ROOT}/hscompile/build:${BITGEN_ROOT}/hyperscan/build/bin:${BITGEN_ROOT}/ngAP/code/build/bin:${BITGEN_ROOT}/VASim:${PATH}"
if command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}" 
fi
unset ae_root
