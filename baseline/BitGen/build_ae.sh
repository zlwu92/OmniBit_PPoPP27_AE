#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
component="${1:-bitgen}"
jobs="${2:-$(nproc)}"
install_python="${3:-1}"
export BITGEN_ROOT="${root}"
cmake_prefix="${CONDA_PREFIX:-}"

case "${component}" in
  bitgen)
    command -v nvcc >/dev/null || { echo "nvcc is required" >&2; exit 1; }
    if [[ "${install_python}" == 1 ]]; then
      (cd "${root}" && BITGEN_CUDA_ARCHS="${BITGEN_CUDA_ARCHS:-86}" \
        python setup.py build_ext --inplace)
    fi
    if [[ "${AE_BUILD_ONLY:-0}" == 1 ]]; then
      python -c 'import torch, bitgen.cuda; print("BitGen extension build: OK")'
    else
      python -c 'import torch, bitgen.cuda; assert torch.cuda.is_available(); print("BitGen extension: OK")'
    fi
    ;;
  icgrep)
    test -d "${root}/parabix-devel/libllvm" || "${root}/bootstrap_deps.sh" icgrep
    icgrep_cc="${ICGREP_CC:-$(command -v gcc-13 || command -v gcc-12 || command -v gcc-9 || command -v gcc || true)}"
    icgrep_cxx="${ICGREP_CXX:-$(command -v g++-13 || command -v g++-12 || command -v g++-9 || command -v g++ || true)}"
    if [[ -z "${icgrep_cc}" || -z "${icgrep_cxx}" ]]; then
      echo "icgrep needs a C/C++ compiler. Set ICGREP_CC and ICGREP_CXX." >&2
      exit 1
    fi
    cmake_library_path=""
    if ! ldconfig -p 2>/dev/null | grep -q 'libz\.so '; then
      mkdir -p "${root}/.deps-lib"
      zlib_runtime="$(find /lib /usr/lib -path '*/libz.so.1' -print -quit 2>/dev/null)"
      test -n "${zlib_runtime}" || { echo "zlib runtime/development library is required" >&2; exit 1; }
      ln -sfn "${zlib_runtime}" "${root}/.deps-lib/libz.so"
      cmake_library_path="${root}/.deps-lib"
    fi
    cmake -S "${root}/parabix-devel/icgrep-1.00" -B "${root}/parabix-devel/build" \
      -DLLVM_ROOT="${root}/parabix-devel/libllvm" \
      -DCMAKE_LIBRARY_PATH="${cmake_library_path}" \
      -DCMAKE_PREFIX_PATH="${root}/parabix-devel/libllvm" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="${icgrep_cc}" -DCMAKE_CXX_COMPILER="${icgrep_cxx}"
    LIBRARY_PATH="${cmake_library_path}${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
      cmake --build "${root}/parabix-devel/build" -j "${jobs}"
    ;;
  hyperscan)
    hs_cmake="${HS_CMAKE:-$(command -v cmake || true)}"
    hs_cc="${HS_CC:-$(command -v gcc-9 || command -v gcc-13 || command -v gcc-12 || command -v gcc || true)}"
    hs_cxx="${HS_CXX:-$(command -v g++-9 || command -v g++-13 || command -v g++-12 || command -v g++ || true)}"
    mnrl_cxx="${MNRL_CXX:-$(command -v g++-5 || true)}"
    if [[ -z "${hs_cmake}" || -z "${hs_cc}" || -z "${hs_cxx}" || -z "${mnrl_cxx}" ]]; then
      echo "Hyperscan/hscompile need GCC 9 and MNRL needs G++ 5." >&2
      echo "Set HS_CMAKE, HS_CC, HS_CXX, and MNRL_CXX when they are not on PATH." >&2
      exit 1
    fi
    hs_cmake_version="$(${hs_cmake} --version | awk 'NR == 1 {print $3}')"
    if [[ "${hs_cmake_version}" != 3.24.* ]]; then
      echo "Hyperscan requires the original CMake 3.24.x toolchain; found ${hs_cmake_version}." >&2
      echo "Set HS_CMAKE to a CMake 3.24.x executable." >&2
      exit 1
    fi
    test -d "${root}/hscompile/lib/mnrl/C++" || "${root}/bootstrap_deps.sh" hyperscan
    test -d "${root}/hscompile/lib/hyperscan" || "${root}/bootstrap_deps.sh" hyperscan
    "${hs_cmake}" -S "${root}/hscompile/lib/hyperscan" -B "${root}/hscompile/lib/hyperscan/build" \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_PREFIX_PATH="${cmake_prefix}" \
      -DCMAKE_C_COMPILER="${hs_cc}" -DCMAKE_CXX_COMPILER="${hs_cxx}"
    "${hs_cmake}" --build "${root}/hscompile/lib/hyperscan/build" -j "${jobs}"
    if [[ -d "${root}/hscompile/lib/mnrl/C++" ]]; then
      if [[ -d "${root}/hscompile/lib/mnrl/.git" ]]; then
        git -C "${root}/hscompile/lib/mnrl" submodule update --init \
          C++/lib/json11 C++/lib/valijson
      fi
      make -C "${root}/hscompile/lib/mnrl/C++" CC="${mnrl_cxx}"
      "${hs_cmake}" -S "${root}/hscompile" -B "${root}/hscompile/build" \
        -DHS_SOURCE_DIR="${root}/hscompile/lib/hyperscan" \
        -DHS_BUILD_DIR="${root}/hscompile/lib/hyperscan/build" \
        -DMNRL_SOURCE_DIR="${root}/hscompile/lib/mnrl/C++" \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_PREFIX_PATH="${cmake_prefix}" \
        -DCMAKE_C_COMPILER="${hs_cc}" -DCMAKE_CXX_COMPILER="${hs_cxx}"
      "${hs_cmake}" --build "${root}/hscompile/build" -j "${jobs}"
    else
      echo "Hyperscan built; hscompile needs hscompile/lib/mnrl/C++ from the dependency bundle." >&2
    fi
    ;;
  ngap)
    vasim_cxx="${VASIM_CXX:-g++-13}"
    if ! command -v "${vasim_cxx}" >/dev/null 2>&1; then
      vasim_cxx="${CXX:-g++}"
    fi
    pugi_obj="build/make-${vasim_cxx}-release-standard-c++11/src/pugixml.cpp.o"
    mkdir -p "${root}/VASim/src/obj" "${root}/VASim/libs/MNRL/C++/src/obj"
    # VASim's default target initializes Git submodules and links the pugixml
    # unit-test binary.  The artifact vendors those sources and only needs the
    # pugixml object, MNRL library, VASim library, and executable.
    make -C "${root}/VASim/libs/pugixml" "${pugi_obj}" \
      CXX="${vasim_cxx}" config=release CXXFLAGS+=" -Wno-self-move"
    make -C "${root}/VASim/libs/MNRL/C++" -j "${jobs}" CC="${vasim_cxx}"
    make -C "${root}/VASim" -j "${jobs}" CC="${vasim_cxx}" libvasim.a
    make -C "${root}/VASim" -j "${jobs}" CC="${vasim_cxx}" vasim
    cmake -S "${root}/ngAP/code" -B "${root}/ngAP/code/build" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
      -DCMAKE_PREFIX_PATH="${cmake_prefix}"
    cmake --build "${root}/ngAP/code/build" --target ngap -j "${jobs}"
    ;;
  *) echo "Unknown BitGen component: ${component}" >&2; exit 2 ;;
esac
