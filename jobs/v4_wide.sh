#!/usr/bin/env bash
# One CPU task. Each step reads verified artifacts of the preceding steps.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cache="$root/.bench/oral/lineage/wide"
out="$root/results/v4/history/wide"
cd "$root/demo/preference"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1 USE_TORCH=0 USE_TF=0
case "$1" in
    index|overlap|count)
        phase=$1
        shift
        python3 wide_data.py "$cache" "$out" "$phase" "$@" ;;
    reference)
        python3 unigram.py "$root/.bench/oral/lineage/cache" "$root/results/v4/history" tulu ;;
    policy)
        staging="$(mktemp -d -t wide.XXXXXXX)"
        trap 'rm -rf -- "$staging"' EXIT
        python3 wide_score.py "$cache" "$out" "$2" --local "$root/../research/models" --fetch --keep "$staging"
        python3 wide_confirm.py "$cache" "$out" "$2" --folder "$staging"
        python3 unigram.py "$cache" "$out" "$2" --folder "$staging" ;;
    combine)
        python3 wide_score.py "$cache" "$out" combine
        python3 wide_confirm.py "$cache" "$out" combine
        python3 unigram.py "$cache" "$out" combine ;;
    *) echo "Use index, overlap, count, reference, policy, or combine" >&2
       exit 2 ;;
esac
