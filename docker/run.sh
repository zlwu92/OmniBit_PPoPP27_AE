#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image="${OMNIBIT_IMAGE:-omnibit-ppopp27-ae:latest}"
host_name="$(hostname -s)"
run_dir="${OMNIBIT_RUN_DIR:-${root}/build/ae_runs}"
results_dir="${OMNIBIT_RESULTS_DIR:-${root}/results}"
figures_dir="${OMNIBIT_FIGURES_DIR:-${root}/figures}"

mkdir -p "${results_dir}" "${figures_dir}" "${run_dir}"
run_dir="$(cd -- "${run_dir}" && pwd -P)"
results_dir="$(cd -- "${results_dir}" && pwd -P)"
figures_dir="$(cd -- "${figures_dir}" && pwd -P)"

tty_args=()
if [[ -t 0 && -t 1 ]]; then
  tty_args=(-it)
fi

command=("$@")
if (( ${#command[@]} == 0 )); then
  command=(bash)
elif [[ "${command[0]}" != "bash" && "${command[0]}" != "./run_ae.sh" ]]; then
  command=(./run_ae.sh "${command[@]}")
fi

exec docker run --rm "${tty_args[@]}" --runtime=nvidia \
  --hostname "${host_name}" -e NVIDIA_VISIBLE_DEVICES=all --shm-size=16g \
  -v "${root}/data:/opt/omnibit-ae/data:ro" \
  -v "${root}/baseline/BitGen/datasets:/opt/omnibit-ae/baseline/BitGen/datasets:ro" \
  -v "${root}/reference:/opt/omnibit-ae/reference:ro" \
  -v "${results_dir}:/opt/omnibit-ae/results" \
  -v "${figures_dir}:/opt/omnibit-ae/figures" \
  -v "${run_dir}:/opt/omnibit-ae/build/ae_runs" \
  "${image}" "${command[@]}"
