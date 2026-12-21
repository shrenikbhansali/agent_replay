set -eu
for c in 'if7wx 28 cl_interface_report' 'rb7wx 28 cl_rebuild_report' 'fb7wx 20 cl_feedback_report'; do
  set -- $c
  op=""
  if [ "$3" = cl_feedback_report ];then op="--wide";fi
  test -e "logs/cl_$1"_eval_ids.txt ||python3 jobs/report_batch.py "$1" "$2" 'cl_interface_read.py olmo7' src/"$3".py olmo7 $op
done
