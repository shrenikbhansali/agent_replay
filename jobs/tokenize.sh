#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
source env/activate.sh
local_env=$(mktemp -d "${TMPDIR:-/tmp}/blind.${SLURM_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$local_env"' EXIT
tar xf .cache/runtime.tar -C "$local_env"
export PATH="$local_env/bin:$PATH" PYTHONPATH="$local_env/.vendor:$RESEARCH_ROOT/src"
export RAYON_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true PYTHONUNBUFFERED=1
date -u; hostname
printf '%q ' python3 "$@"
echo
sha256sum "$1"
python3 "$@"
date -u
