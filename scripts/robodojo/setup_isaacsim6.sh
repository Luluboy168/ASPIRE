#!/bin/bash
# Install the ASPIRE x RoboDojo stack on Isaac Sim 6.2 next to this ASPIRE checkout.
#
#   bash scripts/robodojo/setup_isaacsim6.sh
#
# Isaac Sim 5.1 (RoboDojo's pinned version) crashes in its RTX renderer on NVIDIA drivers >= 590;
# this installs Isaac Sim 6.2 with RoboDojo's Isaac Lab 2.3 fork instead (see docs/robodojo.md).
# Everything comes from the official indexes:
#   Miniforge (github.com/conda-forge), CUDA 13.0 toolkit and compilers (conda-forge),
#   torch 2.11 cu130 (download.pytorch.org), isaacsim 6.2.0.0 (pypi.nvidia.com),
#   the remaining packages at the versions in requirements-isaacsim6.lock (PyPI / pypi.nvidia.com),
#   RoboDojo branch isaacsim6 and its submodules (GitHub), insert_tubes assets (Hugging Face).
# The SAM3 model weights are gated on Hugging Face: log in with `hf auth login` (in the SAM3 venv,
# or any huggingface_hub CLI) with an account that accepted the SAM3 license before starting SAM3.
#
# Re-running is safe: finished steps are skipped or reuse the caches.
# Put UV_CACHE_DIR / CONDA_PKGS_DIRS on fast local disk when the project lives on NFS.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASPIRE_ROOT="$(cd "$HERE/../.." && pwd)"
PROJ="${PROJ:-$(dirname "$ASPIRE_ROOT")}"
R="${ROBODOJO_ROOT:-$PROJ/RoboDojo}"
CONDA_ROOT="${CONDA_ROOT:-$PROJ/miniforge3}"
ENV_NAME="${ROBODOJO_CONDA_ENV:-RoboDojo6}"
ROBODOJO_REPO="${ROBODOJO_REPO:-https://github.com/Luluboy168/RoboDojo.git}"
ROBODOJO_BRANCH="${ROBODOJO_BRANCH:-isaacsim6}"
mkdir -p "$PROJ/bin" "$PROJ/cache/tmp"
export TMPDIR="${TMPDIR:-$PROJ/cache/tmp}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJ/cache/uv}" CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$PROJ/cache/conda-pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PROJ/cache/pip}" HF_HOME="${HF_HOME:-$PROJ/cache/huggingface}"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 OMNI_KIT_ACCEPT_EULA=YES TERM=xterm-256color
T0=$(date +%s); last=$T0
step() { now=$(date +%s); echo "--- previous step $((now-last))s (total $((now-T0))s)"; last=$now; echo; echo "=== $(date '+%T') $*"; }

step "uv and Miniforge"
[ -x "$PROJ/bin/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$PROJ/bin" INSTALLER_NO_MODIFY_PATH=1 sh >/dev/null
[ -x "$CONDA_ROOT/bin/conda" ] || {
  curl -fsSL -o "$TMPDIR/miniforge.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$TMPDIR/miniforge.sh" -b -p "$CONDA_ROOT" >/dev/null; rm -f "$TMPDIR/miniforge.sh"; }
source "$CONDA_ROOT/etc/profile.d/conda.sh"

step "RoboDojo ($ROBODOJO_REPO, branch $ROBODOJO_BRANCH) with submodules; ASPIRE sam3 submodule"
[ -d "$R/.git" ] || git clone -q --branch "$ROBODOJO_BRANCH" "$ROBODOJO_REPO" "$R"
git -C "$R" submodule update --init -q third_party/IsaacLab third_party/curobo XPolicyLab
git -C "$ASPIRE_ROOT" submodule update --init -q third_party/sam3
for s in third_party/IsaacLab third_party/curobo XPolicyLab; do echo "$s $(git -C "$R/$s" rev-parse --short HEAD)"; done

step "conda env $ENV_NAME: Python 3.12, CUDA 13.0 toolkit, gcc 14, git-lfs"
conda env list | grep -q "^$ENV_NAME " || conda create -y -q -n "$ENV_NAME" python=3.12 >/dev/null
conda activate "$ENV_NAME"
conda install -y -q -c conda-forge "cuda-version=13.0" cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvrtc-dev cuda-profiler-api \
  libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cmake ffmpeg libglu xorg-libxt git-lfs "gxx_linux-64=14" >/dev/null
U() { "$PROJ/bin/uv" pip install --python "$CONDA_PREFIX/bin/python" --index-strategy unsafe-best-match "$@"; }
IDX=(--extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu130)

step "insert_tubes assets (Hugging Face dataset RoboDojo-Benchmark/RoboDojo, sparse + LFS)"
C="$R/.cache/robodojo_assets_repo"
PATHS="Assets/Robots Assets/Sensor Assets/Background Assets/Traj Assets/Material/Base Assets/Material/material_0122 Assets/Material/material_0564 Assets/Room/Simple_Room_nolight Assets/Object/RoboDojo/Rigid/test_tube Assets/Object/RoboDojo/Geometry/test_tube_slot Assets/Object/RoboDojo/Geometry/camera_stand"
LAYOUTS="Assets/Eval_Layout/RoboDojo/arx_x5/*/insert_tubes_*"
mkdir -p "$R/.cache"
[ -d "$C/.git" ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 --sparse https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo "$C"
SPARSE=""; INCLUDE=""
for p in $PATHS; do SPARSE="$SPARSE /$p/"; INCLUDE="$INCLUDE$p/**,"; done
GIT_LFS_SKIP_SMUDGE=1 git -C "$C" sparse-checkout set --no-cone $SPARSE "/$LAYOUTS"
git -C "$C" lfs install --local >/dev/null
git -C "$C" lfs pull --include="$INCLUDE$LAYOUTS" --exclude=""
[ -e "$R/Assets" ] || ln -s "$C/Assets" "$R/Assets"

step "torch 2.11 cu130 and Isaac Sim 6.2.0.0"
U -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
U -q "isaacsim[all,extscache]==6.2.0.0" "${IDX[@]}"

step "packages pinned in requirements-isaacsim6.lock"
U -q --no-deps -r "$HERE/requirements-isaacsim6.lock" "${IDX[@]}"

step "Isaac Lab 2.3 fork, editable in compat mode (uv's import-hook editables break under Kit)"
for pkg in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic isaaclab_contrib; do
  pip install -q --no-deps --no-build-isolation -e "$R/third_party/IsaacLab/source/$pkg" --config-settings editable_mode=compat
done

step "cuRobo (cu13; kernels for sm_86 and sm_89 -- set TORCH_CUDA_ARCH_LIST for other GPUs)"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6;8.9}" MAX_JOBS="${MAX_JOBS:-8}" CUDA_HOME="$CONDA_PREFIX"
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"; export CUDAHOSTCXX="$CXX"
(cd "$R/third_party/curobo" && U -q -e ".[cu13]" --no-build-isolation)

step "RoboDojo embodiment config paths and ASPIRE (editable)"
(cd "$R" && python utils/update_embodiment_config_path.py | tail -1)
U -q -e "$ASPIRE_ROOT" --no-deps

step "numpy back to Isaac Sim 6.2's pin (Isaac Lab 2.3's requirements pull 1.26, which breaks SciPy/OpenCV)"
pip install -q --force-reinstall --no-deps numpy==2.3.1
python -c "import numpy, scipy.special, cv2, torch, omegaconf, h5py; from curobo.motion_planner import MotionPlanner; import cap_harness; print('numpy', numpy.__version__, 'torch', torch.__version__)"

step "SAM3 provider venv (scripts/bootstrap_sam3.sh)"
(cd "$ASPIRE_ROOT" && PATH="$PROJ/bin:$PATH" CAP_HARNESS_PROVIDER_CACHE="$UV_CACHE_DIR" bash scripts/bootstrap_sam3.sh --profile "${CAP_HARNESS_PROFILE:-rtx4090}")

step "done"
echo "source $HERE/env.sh   # in every shell; SAM3 weights need a Hugging Face login (see the header)"
