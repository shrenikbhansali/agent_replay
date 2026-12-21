# Source from any directory. Keep existing shared conda environments read-only.
export RESEARCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export RESEARCH_ENV=${RESEARCH_ENV:-"$HOME/.conda/envs/specbench2"}
export PATH="$RESEARCH_ENV/bin:$PATH"
export PYTHONPATH="$RESEARCH_ROOT/.vendor:$RESEARCH_ROOT/src"
export HF_HOME="$RESEARCH_ROOT/.cache/huggingface" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export PIP_CACHE_DIR="$RESEARCH_ROOT/.cache/pip"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/$USER-triton-${SLURM_JOB_ID:-local}"
export TORCH_HOME="$RESEARCH_ROOT/.cache/torch" TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/$USER-ti-${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
