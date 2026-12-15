#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
image="${OMNIBIT_IMAGE:-omnibit-ppopp27-ae:latest}"
jobs="${OMNIBIT_BUILD_JOBS:-$(nproc)}"
progress="${OMNIBIT_DOCKER_PROGRESS:-plain}"

build_args=(
  --network host
  --build-arg "USER_ID=$(id -u)"
  --build-arg "GROUP_ID=$(id -g)"
  --build-arg "JOBS=${jobs}"
  -f "${root}/docker/Dockerfile"
  -t "${image}"
)

# Docker's predefined proxy build arguments are not persisted in the image,
# but must be forwarded explicitly on installations whose BuildKit client does
# not inherit the shell environment.  This keeps dependency downloads usable
# on both direct-connect and proxy-only hosts without hard-coding an address.
for proxy_var in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY \
                 http_proxy https_proxy all_proxy no_proxy; do
  if [[ -n "${!proxy_var:-}" ]]; then
    build_args+=(--build-arg "${proxy_var}=${!proxy_var}")
  fi
done

if docker buildx version >/dev/null 2>&1; then
  exec docker buildx build --load --progress "${progress}" \
    "${build_args[@]}" "${root}"
fi

# Docker 24 installations may provide only the classic builder.  The image
# does not require BuildKit-specific Dockerfile features.
exec docker build "${build_args[@]}" "${root}"
