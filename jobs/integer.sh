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
compiler=g++
"$compiler" --version
folder="results/rounds/$1"
mkdir "$folder"
cp src/panel_bound.cpp "$folder/source.cpp"
sha256sum "$folder/source.cpp"
"$compiler" -O3 -std=c++17 -Wall -Wextra -Wconversion -fno-fast-math "$folder/source.cpp" -o "$folder/bound"
time "$folder/bound" "$folder"
sha256sum "$folder"/*.csv
date -u
