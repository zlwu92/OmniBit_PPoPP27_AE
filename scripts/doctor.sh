#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "${root}/scripts/env.sh"

failed=0
check() {
  local name="$1"
  shift
  if "$@" >/dev/null 2>&1; then
    printf '[ok]      %s\n' "${name}"
  else
    printf '[missing] %s\n' "${name}"
    failed=1
  fi
}

check "Python >= 3.10" python -c 'import sys; raise SystemExit(sys.version_info < (3, 10))'
check "CMake" command -v cmake
check "C++ compiler" command -v g++
check "CUDA compiler" python -c \
  'from scripts.portability_runner import _cuda_home; assert (_cuda_home()/"bin/nvcc").is_file()'
check "NVIDIA driver" command -v nvidia-smi
check "PyTorch + CUDA" python -c 'import torch; raise SystemExit(not torch.cuda.is_available())'
check "OmniBit compatible CUDA (12.3 preferred)" python -c \
  'from scripts.portability_runner import _cuda_home; assert (_cuda_home()/"bin/nvcc").is_file()'
check "Python packages" python -c 'import numpy, yaml, torch'
check "OmniBit sources" test -f "${root}/src/omnibit/scripts/run_omnibit.py"
check "BitGen sources" test -f "${root}/baseline/BitGen/setup.py"
check "workload metadata" test -f "${root}/configs/workloads.yaml"
check "Brill 100 MB input" test -s "${root}/baseline/BitGen/datasets/ANMLZoo/Brill/inputs/output100MB.input"
check "Brill basis streams" test -s "${root}/data/omnibit/basis/Brill/basic_stream_3125000_0.in"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
fi
exit "${failed}"
