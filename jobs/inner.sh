#!/usr/bin/env bash
#SBATCH --partition=ice-cpu
#SBATCH --job-name=ed-i119
#SBATCH --account=ece
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:26:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
date -u
hostname
sha256sum src/inner.cpp .bin/inner
printf '%q ' "$@";echo
b=$1
threshold=$2
folder=$3
lo=$4
hi=$5
mid=$(((lo+hi)/2))
run_part(){
    local output="$folder/b${b}_$1.csv"
    test ! -f "$output"
    .bin/inner "$1" "$2" "$output" "$b" 15360 384 "$threshold" 2> "logs/inner_${SLURM_JOB_ID}_$1.stderr"
    test "$(wc -l < "$output")" -eq "$(($2-$1+2))"
}
run_part "$lo" "$mid" &
first=$!
run_part "$((mid+1))" "$hi" &
second=$!
ok=0
wait "$first" || ok=1
wait "$second" || ok=1
date -u
exit "$ok"
