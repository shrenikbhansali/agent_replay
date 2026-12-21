#!/usr/bin/env bash
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
date -u; hostname
out="results/insertion/$1"
src="src/$2.cpp"
mkdir "$out"
shift 2
cp "$src" "$out/source.cpp"
sha256sum "$out/source.cpp"
g++ -O3 -std=c++17 -Wall -Wextra -Wconversion -fno-fast-math "$out/source.cpp" -lgmpxx -lgmp -o "$out/main"
time "$out/main" "$@" "$out/check.csv"
sha256sum "$out/check.csv"
date -u
