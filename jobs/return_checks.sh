#!/usr/bin/env bash
set -eu
if ! test -s logs/cl_rtc_eval_ids.txt && [ $(squeue -h -u $USER|wc -l) -lt 49 ];then echo 'sbatch --parsable --job-name=ed-rtc --time=00:19:00 jobs/tokenize.sh src/cl_return_check.py'>>logs/cl_eval_commands.txt;sbatch --parsable --job-name=ed-rtc --time=00:19:00 jobs/tokenize.sh src/cl_return_check.py |tee logs/cl_rtc_eval_ids.txt;fi
test -e logs/cl_dur3s_eval_ids.txt ||python3 jobs/report_batch.py dur3s 25 'cl_duration_train.py smol17 .* 3 (warm|other)$' src/cl_duration_report.py smol17 3
test -e logs/cl_dur3o_eval_ids.txt ||python3 jobs/report_batch.py dur3o 25 'cl_duration_train.py olmo1 .* 3 (warm|other)$' src/cl_duration_report.py olmo1 3
