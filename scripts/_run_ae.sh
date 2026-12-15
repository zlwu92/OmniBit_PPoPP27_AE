#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/env.sh"

if [[ -n "${PYTHON:-}" ]]; then
  exec "${PYTHON}" -m scripts.cli "$@"
fi

if python3 -c 'import sys; assert sys.version_info >= (3, 10); import yaml, matplotlib' \
  >/dev/null 2>&1; then
  exec python3 -m scripts.cli "$@"
fi

conda_cmd=""
if command -v conda >/dev/null 2>&1; then
  conda_cmd="$(command -v conda)"
elif [[ -x "${HOME}/miniconda3/bin/conda" ]]; then
  conda_cmd="${HOME}/miniconda3/bin/conda"
elif [[ -x "${HOME}/miniforge3/bin/conda" ]]; then
  conda_cmd="${HOME}/miniforge3/bin/conda"
fi

if [[ -n "${conda_cmd}" ]]; then
  profile_env="$(python3 - "${OMNIBIT_AE_ROOT}/configs/hosts.yaml" <<'PY'
import json
import socket
import sys

profiles = json.load(open(sys.argv[1], encoding="utf-8"))["profiles"]
hostname = socket.gethostname().split(".", 1)[0]
selected = next((value for value in profiles.values()
                 if hostname in value.get("hostnames", [])), profiles["default"])
print(selected.get("python_env", ""))
PY
)"
  env_name="${OMNIBIT_AE_ENV:-${profile_env}}"
  if [[ -n "${env_name}" ]] && \
     "${conda_cmd}" run -n "${env_name}" python -c \
       'import sys; assert sys.version_info >= (3, 10); import yaml, matplotlib' \
       >/dev/null 2>&1; then
    exec "${conda_cmd}" run --no-capture-output -n "${env_name}" python -m scripts.cli "$@"
  fi
fi

echo "ERROR: no usable AE Python environment found; run ./scripts/setup.sh first" >&2
exit 2
