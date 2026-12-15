<p align="center">
  <img src="figures/omnibit-logo.png" width="720" alt="OmniBit">
</p>

# OmniBit PPoPP 2027 Artifact

This repository contains OmniBit, the evaluated baselines, and the scripts used
to reproduce the main experimental results and figures in the paper.

## Requirements

- A machine with a 24-core x86-64 CPU, 64 GB RAM, 100 GB free SSD space, and
  an NVIDIA GPU with at least 24 GB VRAM
- Linux x86-64 (validated on Ubuntu 20.04 and 22.04)
- NVIDIA GPU and driver; an RTX 3090 with 24 GB is used for the paper's main
  results, while another compatible GPU such as an RTX A6000 can execute them
- Exclusive access to the selected GPU during measurement; close display or
  compute workloads that reserve VRAM before starting the 24 GB experiments
- RTX PRO 5000 Blackwell with 48 GB VRAM for portability results
- Docker Engine and the NVIDIA Container Toolkit

### Docker and NVIDIA runtime setup

The host must already have a working NVIDIA driver (`nvidia-smi`) that supports
CUDA 12.8. On Ubuntu/Debian, install Docker Engine and the NVIDIA Container
Toolkit as follows. These steps follow the setup used by BitGen and the current
[NVIDIA Container Toolkit guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
The host does not need a separate CUDA Toolkit; the image contains the required
CUDA 12.3 and 12.8 toolchains. If `nvidia-smi` fails, install a compatible host
driver and reboot before continuing.

```bash
curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
sudo sh /tmp/get-docker.sh
sudo systemctl enable --now docker

sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

sudo usermod -aG docker "$USER"
# Log out and back in once, then verify GPU access from Docker:
docker run --rm --runtime=nvidia --gpus all \
  nvidia/cuda:12.8.1-base-ubuntu22.04 nvidia-smi
```

If Docker is already installed, start at the NVIDIA repository commands. For
other distributions, use the linked NVIDIA installation guide.

## Data

OmniBit basis streams, generated IR programs, reference values, and sampled
regexes are included in this repository. If a checkout does not include the
large BitGen dataset archive, download the current archive from the artifact
mirror and extract it at the repository root:

```bash
tar -xzf omnibit-ppopp27-ae-datasets.tar.gz -C .
```

[Download the dataset from Google Drive](https://drive.google.com/file/d/1mJwfOjm0Y5GTGurQIGw7YM65LKvFQ9GL/view?usp=sharing).

Extraction restores `baseline/BitGen/datasets/` in the required layout. The
OmniBit artifact code is released under the MIT License; third-party baselines
retain the licenses shipped in their respective directories.

## Docker quick start

The image build installs CUDA 12.3/12.8 toolchains, Python packages, native
libraries, and prebuilds OmniBit, BitGen, ngAP, Hyperscan, and icgrep. No
additional installation or component build is needed inside the container.

```bash
./docker/build.sh
```

Open an interactive shell in the ready-to-run environment with:

```bash
./docker/run.sh bash
```

Use the same experiment names inside Docker:

```bash
./docker/run.sh single-batch
./docker/run.sh main
./docker/run.sh portability
```

### Preconfigured reviewer server

If you received SSH access to the preconfigured evaluation server, the login
session already opens inside the ready-to-run container at
`/opt/OmniBit_PPoPP27_AE`. Run the artifact directly:

```bash
./run_ae.sh single-batch
./run_ae.sh multi-batch
./run_ae.sh breakdown
./run_ae.sh sensitivity
./run_ae.sh scalability
./run_ae.sh portability
```

Add `--verbose` to display the underlying compiler and runtime logs.

Run `single-batch` before `multi-batch`. The latter reuses the measured OmniBit
shard timings and executes only the cumulative BitGen, ngAP, Hyperscan, and
icgrep baselines.

## Optional: native installation

Docker is the recommended artifact path. To run directly on the host instead,
install the native environment and components with:

```bash
./scripts/setup.sh
conda activate depenbit-py310
./scripts/doctor.sh
```

Individual native components can be rebuilt with:

```bash
./scripts/build.sh --profile omnibit-gpu
./scripts/build.sh --profile legacy-baselines --no-python-install
```

## Run

Each command runs one complete experiment, writes its CSV results, and produces
the corresponding PDF figure:

```bash
./run_ae.sh single-batch
./run_ae.sh multi-batch
./run_ae.sh breakdown
./run_ae.sh sensitivity
./run_ae.sh scalability
./run_ae.sh portability
```

Run all primary-GPU experiments with:

```bash
./run_ae.sh main
```

GPU selection is automatic. The primary experiments prefer an RTX 3090 when
present and otherwise select the largest compatible non-portability GPU; on the
provided dual-GPU host this is the RTX A6000. The portability experiment selects
the RTX PRO 5000. `--gpu INDEX` remains available as an optional debugging
override. Measurements on a different GPU are expected to differ from the
paper's RTX 3090 values.

When both required GPU models are installed on one host, run the full artifact
with:

```bash
./run_ae.sh all
```

The default interface shows a compact progress display. Add `--verbose` to an
individual experiment command to show the underlying compiler and runtime logs.

## Expected runtime and claims to reproduce

The artifact reproduces the paper's overall performance (Figure 13),
optimization breakdown and kernel counts (Figure 14 and Table 2), parameter
sensitivity (Figures 15 and 16), input scalability (Figure 17), and GPU
portability (Figure 18). Each experiment command includes data collection,
aggregation, validation, and figure generation.

Approximate wall-clock times on the paper hardware are:

| Command | Expected time |
|---|---:|
| `./run_ae.sh single-batch` | 9 h |
| `./run_ae.sh multi-batch` | 5 h |
| `./run_ae.sh breakdown` | 1 h |
| `./run_ae.sh sensitivity` | 2 h |
| `./run_ae.sh scalability` | 3--5 h |
| `./run_ae.sh portability` | 1.5 h |
| `./run_ae.sh main` | 20--24 h |

The first Docker build is expected to take 1--2 hours. Times include workload
specific kernel compilation and can vary with CPU, storage, network, driver,
and GPU. Running the RTX 3090 and PRO 5000 portions on separate hosts reduces
the full artifact's elapsed time.

## Outputs

- Per-application CSV: `results/<experiment>/<host>.csv`
- Per-shard CSV: `results/<experiment>/<host>-details.csv`
- Final plot-data CSV: `results/<experiment>/<mode>/<figure-name>.csv`
- PDF figures: `figures/<experiment>/`

Both CSV files are updated during execution, so completed applications and
shards are visible before a long experiment finishes.

For `single-batch` and `multi-batch`, the runner also writes
`results/<experiment>/<run>-match-counts.csv`, comparing the final OmniBit and
icgrep match counts for every application and target percentage. A mismatch is
reported for inspection without hiding the performance results.

Reference CSV files and paper figures are stored under `reference/`.
