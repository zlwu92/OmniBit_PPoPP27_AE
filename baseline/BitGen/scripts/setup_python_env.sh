#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_NAME=${1:-depenbit-py310}

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: conda was not found in PATH." >&2
    exit 1
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "Error: nvcc was not found. Install CUDA Toolkit 12.8 first." >&2
    exit 1
fi

CUDA_ROOT=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
CUDA_VERSION=$(nvcc --version | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)
if [[ ${CUDA_VERSION} != 12.8* ]]; then
    echo "Error: CUDA Toolkit 12.8 is required; found ${CUDA_VERSION:-unknown}." >&2
    exit 1
fi

if ! conda env list | awk '{print $1}' | grep -Fxq "${ENV_NAME}"; then
    conda create -n "${ENV_NAME}" --override-channels -c conda-forge \
        python=3.10 -y
fi

conda run -n "${ENV_NAME}" python -m pip install --upgrade pip
conda run -n "${ENV_NAME}" python -m pip install -r "${ROOT_DIR}/requirements.txt"

CUDA_HOME="${CUDA_ROOT}" \
LD_LIBRARY_PATH="${CUDA_ROOT}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}" \
BITGEN_CUDA_ARCHS="${BITGEN_CUDA_ARCHS:-86;120}" \
conda run -n "${ENV_NAME}" python -m pip install -e "${ROOT_DIR}" \
    --no-build-isolation

CUDA_HOME="${CUDA_ROOT}" \
LD_LIBRARY_PATH="${CUDA_ROOT}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}" \
conda run -n "${ENV_NAME}" python -c '
import torch
import bitgen.cuda
from cuda.bindings import driver, nvjitlink

major, minor = torch.cuda.get_device_capability()
handle = nvjitlink.create(2, [f"-arch=sm_{major}{minor}", "-O3"])
nvjitlink.destroy(handle)

print("BitGen environment verification passed")
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("Driver API:", driver.cuDriverGetVersion())
print("nvJitLink:", nvjitlink.version())
print("GPU:", torch.cuda.get_device_name())
'

conda run -n "${ENV_NAME}" python -m pip check

echo
echo "Installation complete. Activate it with:"
echo "  conda activate ${ENV_NAME}"
echo "  source ${ROOT_DIR}/env.sh"
