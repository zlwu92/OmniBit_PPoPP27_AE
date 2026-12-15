ARG CUDA_BASE=nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu20.04
FROM ${CUDA_BASE}

ARG DEBIAN_FRONTEND=noninteractive
ARG USER_ID=1000
ARG GROUP_ID=1000
ARG JOBS=8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Native toolchains follow the upstream BitGen artifact environment. CUDA 12.8
# is supplied by the base image; the versioned 12.3 compiler is installed for
# the RTX 3090 producer path.
RUN apt-get update && apt-get install -y --no-install-recommends \
      software-properties-common ca-certificates gnupg wget curl git sudo time \
      less vim-tiny nano ripgrep tree \
      build-essential gcc-9 g++-9 autoconf automake libtool make ninja-build \
      libtbb-dev ragel nasm libsqlite3-dev pkg-config libgraphviz-dev graphviz \
      libboost-all-dev zlib1g-dev libpcre3-dev flex bison xz-utils \
    && printf '%s\n' \
      'deb [trusted=yes] https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu focal main' \
      > /etc/apt/sources.list.d/ubuntu-toolchain-r-test.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends gcc-12 g++-12 gcc-13 g++-13 \
      cuda-nvcc-12-3 cuda-cudart-dev-12-3 cuda-nvrtc-dev-12-3 \
      libnvjitlink-dev-12-3 \
    && printf '%s\n' \
      'deb [trusted=yes] http://archive.ubuntu.com/ubuntu xenial main universe' \
      > /etc/apt/sources.list.d/xenial.list \
    && apt-get -o Acquire::Check-Valid-Until=false update \
    && apt-get install -y --no-install-recommends gcc-5 g++-5 \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 120 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 120 \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb

ENV PATH=/opt/conda/envs/omnibit/bin:/opt/conda/bin:/usr/local/cuda-12.8/bin:${PATH}
ENV PIP_NO_CACHE_DIR=1
RUN curl -fL --retry 5 --connect-timeout 20 \
      https://repo.anaconda.com/miniconda/Miniconda3-py310_25.7.0-2-Linux-x86_64.sh \
      -o /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh \
    && conda config --system --set channel_priority strict \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && conda create -y -p /opt/conda/envs/omnibit python=3.10 pip \
    && /opt/conda/envs/omnibit/bin/python -m pip install 'cmake==3.24.1' \
    && conda clean -afy

COPY baseline/BitGen/requirements.txt /tmp/bitgen-requirements.txt
# figurePlotter is used only by BitGen's upstream plotting scripts, which are
# replaced by the artifact's unified plots/ framework.
RUN python -m pip install --upgrade pip setuptools wheel \
    && grep -v '^git+.*figurePlotter' /tmp/bitgen-requirements.txt \
       > /tmp/bitgen-runtime-requirements.txt \
    && python -m pip install -r /tmp/bitgen-runtime-requirements.txt \
    && rm /tmp/bitgen-requirements.txt /tmp/bitgen-runtime-requirements.txt

WORKDIR /opt/omnibit-ae
ENV CUDA_HOME=/usr/local/cuda-12.8
ENV CUDACXX=/usr/local/cuda-12.8/bin/nvcc
ENV BITGEN_CUDA_ARCHS=86;120
ENV ICGREP_CC=/usr/bin/gcc-13
ENV ICGREP_CXX=/usr/bin/g++-13
ENV HS_CC=/usr/bin/gcc-9
ENV HS_CXX=/usr/bin/g++-9
ENV MNRL_CXX=/usr/bin/g++-5
ENV AE_BUILD_ONLY=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/opt/omnibit-ae:/opt/omnibit-ae/src:/opt/omnibit-ae/src/omnibit:/opt/omnibit-ae/baseline/BitGen
ENV PATH=/opt/omnibit-ae/baseline/BitGen/parabix-devel/build:/opt/omnibit-ae/baseline/BitGen/hscompile/build:/opt/omnibit-ae/baseline/BitGen/hyperscan/build/bin:/opt/omnibit-ae/baseline/BitGen/ngAP/code/build/bin:/opt/omnibit-ae/baseline/BitGen/VASim:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda-12.8/targets/x86_64-linux/lib:${LD_LIBRARY_PATH}

COPY baseline/BitGen/bootstrap_deps.sh baseline/BitGen/bootstrap_deps.sh
RUN JOBS=${JOBS} baseline/BitGen/bootstrap_deps.sh icgrep
RUN JOBS=${JOBS} baseline/BitGen/bootstrap_deps.sh hyperscan
RUN python -m pip install --no-build-isolation \
    'pulp>=2.7' 'pybind11>=2.11' 'pycuda>=2024.1'

COPY . /opt/omnibit-ae
RUN python -m pip install -e . --no-build-isolation --no-deps \
    && python -m pip install -e baseline/BitGen --no-build-isolation --no-deps

RUN scripts/build.sh --component all --jobs ${JOBS} --no-python-install

RUN groupadd --gid "${GROUP_ID}" artifact \
    && useradd --uid "${USER_ID}" --gid "${GROUP_ID}" --create-home \
      --shell /bin/bash artifact \
    && mkdir -p /opt/omnibit-ae/build/ae_runs \
      /opt/omnibit-ae/results /opt/omnibit-ae/figures \
      /opt/omnibit-ae/baseline/BitGen/.cache_bitgen \
      /opt/omnibit-ae/baseline/BitGen/.tmp \
      /opt/omnibit-ae/baseline/BitGen/log \
      /opt/omnibit-ae/baseline/BitGen/raw_results/ac \
    && chown artifact:artifact /opt/omnibit-ae/baseline/BitGen \
    && chown -R artifact:artifact \
      /opt/omnibit-ae/build /opt/omnibit-ae/results /opt/omnibit-ae/figures \
      /opt/omnibit-ae/baseline/BitGen/.cache_bitgen \
      /opt/omnibit-ae/baseline/BitGen/.tmp \
      /opt/omnibit-ae/baseline/BitGen/log \
      /opt/omnibit-ae/baseline/BitGen/raw_results \
    && chmod 755 /opt/omnibit-ae/baseline/BitGen \
    && ln -s /opt/omnibit-ae /opt/OmniBit_PPoPP27_AE

COPY docker/entrypoint.sh /usr/local/bin/omnibit-entrypoint
RUN chmod +x /usr/local/bin/omnibit-entrypoint

ENV AE_BUILD_ONLY=0
USER artifact
WORKDIR /opt/omnibit-ae
ENTRYPOINT ["/usr/local/bin/omnibit-entrypoint"]
CMD ["bash"]
