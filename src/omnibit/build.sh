#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
install_python="${1:-1}"

command -v nvcc >/dev/null || { echo "nvcc is required" >&2; exit 1; }
if [[ "${install_python}" == 1 ]]; then
  python -m pip install -e "${root}" --no-build-isolation
fi
if [[ "${AE_BUILD_ONLY:-0}" == 1 ]]; then
  dependency_check='import torch, numpy, yaml, pulp, pybind11, pycuda; print("OmniBit build dependencies: OK")'
else
  dependency_check='import torch, numpy, yaml, pulp, pybind11, pycuda; assert torch.cuda.is_available(); print("OmniBit Python/CUDA dependencies: OK")'
fi
PYTHONPATH="${root}/src/omnibit:${PYTHONPATH:-}" python -c "${dependency_check}"
echo "OmniBit kernels are compiled per workload by the original source entry point."
