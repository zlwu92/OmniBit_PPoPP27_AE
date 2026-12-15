#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
jobs="${JOBS:-$(nproc)}"
component="${1:-all}"
downloads="${root}/.deps-src"
mkdir -p "${downloads}"

download_archive() {
  local url="$1"
  local destination="$2"
  local archive="${destination}.tar.gz"
  local partial="${destination}.partial"
  rm -rf -- "${destination}" "${partial}" "${archive}"
  mkdir -p "${partial}"
  curl -fL --retry 5 --retry-connrefused --connect-timeout 20 \
    -o "${archive}" "${url}"
  tar -xzf "${archive}" -C "${partial}" --strip-components=1
  rm -f -- "${archive}"
  mv -- "${partial}" "${destination}"
}

if [[ "${component}" == all || "${component}" == icgrep ]] && \
   [[ ! -d "${root}/parabix-devel/libllvm" ]]; then
  if [[ ! -d "${downloads}/llvm-project/llvm" ]]; then
    download_archive \
      https://codeload.github.com/llvm/llvm-project/tar.gz/refs/tags/llvmorg-3.5.0 \
      "${downloads}/llvm-project"
  fi
  cmake -S "${downloads}/llvm-project/llvm" -B "${downloads}/llvm-build" \
    -DCMAKE_INSTALL_PREFIX="${root}/parabix-devel/libllvm" \
    -DLLVM_TARGETS_TO_BUILD=X86 -DLLVM_BUILD_TOOLS=OFF -DLLVM_BUILD_EXAMPLES=OFF \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "${downloads}/llvm-build" -j "${jobs}"
  cmake --install "${downloads}/llvm-build"
fi

if [[ "${component}" == all || "${component}" == hyperscan ]] && \
   [[ ! -d "${root}/hscompile/lib/hyperscan" ]]; then
  mkdir -p "${root}/hscompile/lib"
  download_archive \
    https://codeload.github.com/intel/hyperscan/tar.gz/7aff6f6136e659f9dab48f2d383baa0fcb08bbc0 \
    "${root}/hscompile/lib/hyperscan"
  sed -i \
    's/if (GNUCXX_VERSION VERSION_LESS ${GNUCXX_MINVER})/if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS GNUCXX_MINVER)/' \
    "${root}/hscompile/lib/hyperscan/CMakeLists.txt"
  sed -i 's/\[\^ \]/[^ @]/' \
    "${root}/hscompile/lib/hyperscan/cmake/build_wrapper.sh"
  sed -i '/#include <mutex>/a #include <stdexcept>' \
    "${root}/hscompile/lib/hyperscan/tools/hsbench/thread_barrier.h"
fi

if [[ "${component}" == all || "${component}" == hyperscan ]] && \
   [[ ! -d "${root}/hscompile/lib/mnrl/C++" ]]; then
  mkdir -p "${root}/hscompile/lib"
  download_archive \
    https://codeload.github.com/kevinaangstadt/mnrl/tar.gz/refs/tags/v1.0 \
    "${root}/hscompile/lib/mnrl"
fi

if [[ "${component}" == all || "${component}" == hyperscan ]] && \
   [[ ! -f "${root}/hscompile/lib/mnrl/C++/lib/json11/json11.hpp" ]]; then
  download_archive \
    https://codeload.github.com/dropbox/json11/tar.gz/bb0e389ffd1e994df9580bf9801a1e78b8c83862 \
    "${root}/hscompile/lib/mnrl/C++/lib/json11"
fi

if [[ "${component}" == all || "${component}" == hyperscan ]] && \
   [[ ! -d "${root}/hscompile/lib/mnrl/C++/lib/valijson/include" ]]; then
  download_archive \
    https://codeload.github.com/tristanpenman/valijson/tar.gz/e8b88cfdf7de1ebab81414893dac273d6e1102f2 \
    "${root}/hscompile/lib/mnrl/C++/lib/valijson"
fi
