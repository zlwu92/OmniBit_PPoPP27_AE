#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
command_name="${1:-}"
if [[ -z "${command_name}" ]]; then
  echo "usage: ./run_ae.sh {bash|smoke|single-batch|multi-batch|overall|breakdown|sensitivity|scalability|portability|main|all} [debug filters]" >&2
  exit 2
fi
shift

case "${command_name}" in
  bash)
    exec bash "$@"
    ;;
  smoke)
    exec "${root}/scripts/run_smoke.sh" "$@"
    ;;
  single-batch)
    exec "${root}/scripts/run_single_batch.sh" "$@"
    ;;
  overall|breakdown|sensitivity|scalability|portability)
    exec "${root}/scripts/run_${command_name}.sh" "$@"
    ;;
  multi-batch)
    exec "${root}/scripts/run_multi_batch.sh" "$@"
    ;;
  main)
    # All primary-GPU experiments. The Python CLI selects the paper GPU when
    # present and otherwise a compatible non-portability GPU.
    exec "${root}/scripts/run_main.sh" "$@"
    ;;
  all)
    if (( $# )); then
      echo "ERROR: ./run_ae.sh all deliberately has no debug filters; use an individual experiment for debugging" >&2
      exit 2
    fi
    suffix="$(hostname -s)"
    "${root}/scripts/run_main.sh" --systems omnibit,bitgen,ngap,hyperscan,icgrep \
      --result-suffix "${suffix}-primary"
    "${root}/scripts/run_portability.sh" --systems omnibit \
      --result-suffix "${suffix}-pro5000"
    ;;
  *)
    echo "ERROR: unknown AE command: ${command_name}" >&2
    exit 2
    ;;
esac
