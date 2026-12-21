#!/usr/bin/env bash
# CPU-only post-validation batches, six independent chains.
set -euo pipefail
test -e external/xnli-v1/validated.json
log=logs/xnli_report_ids.txt
test ! -e "$log"
declare -a laws replays
for sid in {0..5};do
  a=$(sbatch --parsable --job-name="ed-xlaws$sid" jobs/cpu.sh src/point_report.py fresh "$sid")
  laws+=("$a")
  echo "$a"|tee -a "$log"
  b=$(sbatch --parsable --dependency="afterok:$a" --job-name="ed-xsim$sid" jobs/cpu.sh src/xn_replay.py "$sid")
  replays+=("$b")
  echo "$b"|tee -a "$log"
done
dep=$(IFS=:;echo "${laws[*]}")
c=$(sbatch --parsable --dependency="afterok:$dep" --job-name=ed-xsum jobs/cpu.sh src/point_report.py collect fresh)
echo "$c"|tee -a "$log"
d=$(sbatch --parsable --dependency="afterok:$c" --job-name=ed-xreport jobs/cpu.sh src/updates.py fresh)
echo "$d"|tee -a "$log"
e=$(sbatch --parsable --dependency="afterok:$c" --job-name=ed-xcrit jobs/cpu.sh src/dense.py fresh)
echo "$e"|tee -a "$log"
dep=$(IFS=:;echo "${replays[*]}")
sbatch --parsable --dependency="afterok:$dep:$d" --job-name=ed-xcollect jobs/cpu.sh src/updates.py replays |tee -a "$log"

