#!/bin/bash
# Single GPU or CPU job in the isolated ACL v4 worktree. coe-gpu contains H100/H200.
set -eo pipefail
source env/activate.sh
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
umask 077
printf 'v4 job %s at %s on %s, commit %s\n' "$SLURM_JOB_ID" "$(date -u -Iseconds)" "$(hostname)" "$(git rev-parse HEAD)"
printf '%q ' "$@"; printf '\n'
if [[ -n "$SLURM_JOB_GPUS" ]]; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
exec "$@"
