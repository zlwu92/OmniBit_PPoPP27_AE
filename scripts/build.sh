#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
component="all"
profile=""
jobs="$(nproc)"
install_python=1

usage() {
  echo "Usage: $0 [--profile omnibit-gpu|legacy-baselines] [--component all|omnibit|bitgen|icgrep|hyperscan|ngap] [--jobs N] [--no-python-install]"
}
while (($#)); do
  case "$1" in
    --component) component="$2"; shift 2 ;;
    --profile) profile="$2"; shift 2 ;;
    --jobs) jobs="$2"; shift 2 ;;
    --no-python-install) install_python=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

source "${root}/scripts/env.sh"
case "${profile}" in
  "") components=("${component}") ;;
  omnibit-gpu) components=(omnibit bitgen ngap) ;;
  legacy-baselines) components=(icgrep hyperscan ngap) ;;
  *) echo "Unknown profile: ${profile}" >&2; exit 2 ;;
esac

if [[ "${components[0]}" == all ]]; then
  components=(omnibit bitgen icgrep hyperscan ngap)
fi
for item in "${components[@]}"; do
  case "${item}" in
    omnibit) "${root}/src/omnibit/build.sh" "${install_python}" ;;
    bitgen|icgrep|hyperscan|ngap)
      "${root}/baseline/BitGen/build_ae.sh" "${item}" "${jobs}" "${install_python}"
      ;;
    *) echo "Unknown component: ${item}" >&2; exit 2 ;;
  esac
done

echo "Build completed: ${profile:-${component}}"
