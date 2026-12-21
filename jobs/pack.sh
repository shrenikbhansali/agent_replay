#!/usr/bin/env bash
#SBATCH --job-name=ed-pack
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/pack-%j.log
set -euo pipefail
source env/activate.sh
date -u; hostname
# Bundle only the Python runtime, libraries, and a separately scoped overlay.
# Reduce metadata accesses on the shared filesystem for repeated experiments.
d="$RESEARCH_ROOT/.cache"
tar cf "$d/runtime-$SLURM_JOB_ID.tmp" --exclude=__pycache__ --exclude='*/include' --exclude='*/tests' --exclude='*/test' --exclude='*.a' --exclude='*/site-packages/transformers*' --exclude='*/site-packages/huggingface_hub*' --exclude='*/site-packages/pip*' --exclude='*/site-packages/setuptools/tests' -C "$RESEARCH_ENV" bin/python bin/python3 bin/python3.12 lib -C "$RESEARCH_ROOT" .vendor
mv "$d/runtime-$SLURM_JOB_ID.tmp" "$d/runtime.tar"
date -u; du -h "$d/runtime.tar"
