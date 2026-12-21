#!/usr/bin/env bash
set -euo pipefail
case "$1" in
  p) cells="p00 p01 p10 p11 p20 p21" ;;
  w) cells="w0 w1 w2" ;;
esac
for key in $cells; do
  sbatch --parsable --job-name=ed-tb-"$key" jobs/cpu.sh src/transfer_binary.py "$key" --reps 65536 |tee -a logs/transfer_"$1"_ids.txt
done
