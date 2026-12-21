#!/bin/bash
set -eu
submit_report() {
  local corpus=$1 model=$2 seed=$3 children=$4
  sbatch --parsable --time=00:20:00 --job-name="ed-report-${corpus:0:3}-$model-$seed" --dependency="afterok:$children" --kill-on-invalid-dep=yes jobs/cpu.sh src/human.py "$corpus" "$model" "$seed" --full
}
submit_report rubric olmo1 23 7758702:7758703
submit_report rubric olmo1 47 7758704:7758705
submit_report rubric olmo7 11 7758768:7758769
submit_report judgment olmo1 11 7758752:7758753:7758754:7758755
submit_report judgment olmo1 23 7758756:7758757:7758758:7758759
submit_report judgment olmo1 47 7758760:7758761:7758762:7758763
submit_report judgment olmo7 11 7758764:7758765:7758766:7758767
