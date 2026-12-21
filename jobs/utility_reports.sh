#!/bin/bash
set -eu
submit_utility() {
  sbatch --parsable --time=00:15:00 --job-name="ed-report-ut-$1-$2" --dependency="afterok:$3" --kill-on-invalid-dep=yes jobs/cpu.sh src/human.py utility "$1" "$2" --full
}
submit_utility olmo1 11 7758885:7758886:7758887:7758888
submit_utility olmo1 23 7758889:7758890:7758891:7758892
submit_utility olmo1 47 7758893:7758894:7758895:7758896
submit_utility olmo7 11 7758897:7758898:7758899:7758900
