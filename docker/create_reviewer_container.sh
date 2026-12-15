#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image="${OMNIBIT_IMAGE:-omnibit-ppopp27-ae:latest}"
container="${OMNIBIT_REVIEWER_CONTAINER:-omnibit-ae-reviewer}"
host_name="$(hostname -s)"
state="${root}/build/reviewer-container-state"

mkdir -p \
  "${root}/results/reviewer-container" \
  "${root}/figures/reviewer-container" \
  "${state}/ae_runs" \
  "${state}/home" \
  "${state}/bitgen-cache"/{.cache_bitgen,.tmp,generated_code,log,raw_results}

if docker container inspect "${container}" >/dev/null 2>&1; then
  echo "Container ${container} already exists; refusing to replace it." >&2
  echo "Stop and rename the old container first, then rerun this command." >&2
  exit 1
fi

exec docker run -d \
  --name "${container}" \
  --restart unless-stopped \
  --runtime=nvidia \
  --hostname "${host_name}" \
  --read-only \
  --tmpfs /tmp:rw,nosuid,nodev,exec,size=16g \
  --shm-size=16g \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "${root}/data:/opt/omnibit-ae/data:ro" \
  -v "${root}/baseline/BitGen/datasets:/opt/omnibit-ae/baseline/BitGen/datasets:ro" \
  -v "${root}/reference:/opt/omnibit-ae/reference:ro" \
  -v "${state}/home:/home/artifact" \
  -v "${root}/results/reviewer-container:/opt/omnibit-ae/results" \
  -v "${root}/figures/reviewer-container:/opt/omnibit-ae/figures" \
  -v "${state}/ae_runs:/opt/omnibit-ae/build/ae_runs" \
  -v "${state}/bitgen-cache/.cache_bitgen:/opt/omnibit-ae/baseline/BitGen/.cache_bitgen" \
  -v "${state}/bitgen-cache/.tmp:/opt/omnibit-ae/baseline/BitGen/.tmp" \
  -v "${state}/bitgen-cache/generated_code:/opt/omnibit-ae/baseline/BitGen/generated_code" \
  -v "${state}/bitgen-cache/log:/opt/omnibit-ae/baseline/BitGen/log" \
  -v "${state}/bitgen-cache/raw_results:/opt/omnibit-ae/baseline/BitGen/raw_results" \
  "${image}" sleep infinity
