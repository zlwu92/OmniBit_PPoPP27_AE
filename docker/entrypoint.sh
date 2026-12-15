#!/usr/bin/env bash
set -euo pipefail

root=/opt/omnibit-ae
cuda_home=/usr/local/cuda-12.8

if command -v nvidia-smi >/dev/null 2>&1 && \
   nvidia-smi --query-gpu=compute_cap --format=csv,noheader >/dev/null 2>&1; then
  capability="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' ')"
  major="${capability%%.*}"
  if [[ "${major}" =~ ^[0-9]+$ ]] && (( major < 12 )); then
    cuda_home=/usr/local/cuda-12.3
  fi
fi

export CUDA_HOME="${cuda_home}"
export CUDA_PATH="${cuda_home}"
export CUDACXX="${cuda_home}/bin/nvcc"
export OMNIBIT_CUDA_RUNTIME_HOME=/usr/local/cuda-12.8
# Preserve the native producer environment's lazy CUDA module loading. Eager
# loading consumes enough additional VRAM to make valid 24 GB runs fail.
export CUDA_MODULE_LOADING=LAZY
export PATH="${cuda_home}/bin:${PATH}"
# PyTorch is the cu128 build. Keep its CUDA runtime libraries first even when
# generated kernels are compiled with nvcc 12.3 on pre-Blackwell GPUs.
export LD_LIBRARY_PATH="${OMNIBIT_CUDA_RUNTIME_HOME}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${root}:${root}/src:${root}/src/omnibit:${root}/baseline/BitGen${PYTHONPATH:+:${PYTHONPATH}}"

exec "$@"
