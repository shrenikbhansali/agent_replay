#!/usr/bin/env bash
#SBATCH --account=ece
#SBATCH --partition=ice-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=00:42:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
umask 027
D=$(mktemp -d "${TMPDIR:-/tmp}/shop.$SLURM_JOB_ID.XXXXXX")
trap 'rm -rf -- "$D"' EXIT
export TMPDIR="$D" PYTHONPATH="$D/env:$PWD/src:$PWD/external/cl-code/princeton-nlp--WebShop" PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=3
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
sha256sum -c env/shop-7798824.sha256
mkdir -p "$D/env"
tar xf .bench/shop/runtime7798824.tar -C "$D/env"
date -u; hostname
printf '%q ' python3 -S "$@"
echo
sha256sum "$1"
python3 -S "$@"
date -u
