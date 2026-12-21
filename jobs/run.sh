#!/usr/bin/env bash
#SBATCH --job-name=ed-lm
#SBATCH --partition=coe-gpu
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
source env/activate.sh
hostname; date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export PYTHONUNBUFFERED=1
if [[ -f .cache/runtime.tar && "${NODE_LOCAL:-yes}" = yes ]]; then
    local_env=$(mktemp -d "${TMPDIR:-/tmp}/correctable.${SLURM_JOB_ID}.XXXXXX")
    trap 'rm -rf -- "$local_env"' EXIT
    tar xf .cache/runtime.tar -C "$local_env"
    export PATH="$local_env/bin:$PATH"
    export PYTHONPATH="$local_env/.vendor:$RESEARCH_ROOT/src"
fi
echo "Python $(command -v python3)"
date -u
printf '%q ' python3 "$@"
echo
sha256sum "$1"
python3 "$@"
date -u
