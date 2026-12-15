#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
env_name="depenbit-py310"
jobs="$(nproc)"
while (($#)); do
  case "$1" in
    --env) env_name="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--env NAME] [--jobs N]"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null || { echo "conda is required" >&2; exit 1; }
"${root}/baseline/BitGen/scripts/setup_python_env.sh" "${env_name}"
conda install -n "${env_name}" --override-channels -c conda-forge -y \
  cmake ninja boost-cpp tbb-devel ragel nasm zlib sqlite pkg-config \
  gcc_linux-64=12 gxx_linux-64=12
conda run -n "${env_name}" python -m pip install -e "${root}" --no-build-isolation
conda run -n "${env_name}" "${root}/scripts/build.sh" --component all --jobs "${jobs}" --no-python-install
conda run -n "${env_name}" "${root}/scripts/doctor.sh"
echo "Activate with: conda activate ${env_name}"
