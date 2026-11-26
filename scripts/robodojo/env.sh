# Shell environment for ASPIRE x RoboDojo on Isaac Sim 6.2. Source it in every shell that runs
# cap-harness, the SAM3 service or Claude Code:
#
#   source /abs/path/to/ASPIRE/scripts/robodojo/env.sh
#
# Use an absolute path: on clusters $HOME can differ between nodes.
#
# Layout (everything overridable through the variable of the same name):
#   PROJ/                  parent directory of this ASPIRE checkout
#   PROJ/RoboDojo          RoboDojo checkout, branch isaacsim6 (ROBODOJO_ROOT)
#   PROJ/miniforge3        conda installation (CONDA_ROOT); env RoboDojo6 (ROBODOJO_CONDA_ENV)
#   PROJ/cache             Hugging Face (SAM3 weights) and other caches
_robodojo_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ASPIRE_ROOT="${ASPIRE_ROOT:-$(cd "$_robodojo_here/../.." && pwd)}"
export PROJ="${PROJ:-$(dirname "$ASPIRE_ROOT")}"
export ROBODOJO_ROOT="${ROBODOJO_ROOT:-$PROJ/RoboDojo}"
export CONDA_ROOT="${CONDA_ROOT:-$PROJ/miniforge3}"
export ROBODOJO_CONDA_ENV="${ROBODOJO_CONDA_ENV:-RoboDojo6}"
export PATH="$PROJ/bin:$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-$PROJ/cache/huggingface}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJ/cache/xdg}"
export CAP_HARNESS_ROBODOJO_CACHE="${CAP_HARNESS_ROBODOJO_CACHE:-$PROJ/cache/cap-harness/robodojo}"
export CAP_HARNESS_PROFILE="${CAP_HARNESS_PROFILE:-rtx4090}"
# Accepts the NVIDIA Omniverse EULA non-interactively (Isaac Sim asks on first start).
export OMNI_KIT_ACCEPT_EULA=YES
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "$ROBODOJO_CONDA_ENV" 2>/dev/null || echo "env.sh: conda env $ROBODOJO_CONDA_ENV not found under $CONDA_ROOT" >&2
# cuRobo builds against the CUDA toolkit installed into the conda env.
if [ -n "$CONDA_PREFIX" ] && [ -x "$CONDA_PREFIX/bin/nvcc" ]; then export CUDA_HOME="$CONDA_PREFIX"; fi
# glibc >= 2.41: room in the static TLS block for torch's libgomp loaded after Kit.
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=16384
# Node-local temp per user (shared nodes may have /tmp/isaaclab owned by another user).
export TMPDIR="${TMPDIR_OVERRIDE:-/tmp/$USER}"; mkdir -p "$TMPDIR"
unset _robodojo_here
cd "$ASPIRE_ROOT" 2>/dev/null || true
