set -eu
for c in 'ifswx 28 cl_interface_report' 'rbswx 28 cl_rebuild_report' 'fbswx 20 cl_feedback_report'; do
  set -- $c
  op=""
  if [ "$3" = cl_feedback_report ];then op="--wide";fi
  test -e "logs/cl_$1"_eval_ids.txt ||python3 jobs/report_batch.py "$1" "$2" 'cl_interface_read.py smol17' src/"$3".py smol17 $op
done
