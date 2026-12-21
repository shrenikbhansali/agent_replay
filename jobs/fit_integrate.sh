#!/usr/bin/env bash
#SBATCH --partition=ice-cpu
#SBATCH --account=ece
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:23:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
date -u;hostname
sha256sum src/fit_integrate.cpp .bin/fit_integrate
printf '%q ' "$@"; echo
do_integrate(){
    local target=results/assist/integrals/"$1"_"$2"_"$3".csv
    test ! -f "$target"
    .bin/fit_integrate "$1" "$2" "$3" "$target"
}
do_integrate "$1" "$3" "$4" &
id1=$!
do_integrate "$2" "$3" "$4" &
id2=$!
ok=0
wait "$id1" || ok=1
wait "$id2" || ok=1
date -u
exit "$ok"
