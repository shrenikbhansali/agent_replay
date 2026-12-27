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
bundle="${V3_INPUT_ROOT:-$RESEARCH_ROOT/../research}/.cache/runtime.tar"
if [[ -r "$bundle" && "${V4_LOCAL:-yes}" = yes ]]; then
    local_env=$(mktemp -d "${TMPDIR:-/tmp}/v4.${SLURM_JOB_ID}.XXXXXX")
    trap 'rm -rf -- "$local_env"' EXIT
    tar xf "$bundle" -C "$local_env"
    export PATH="$local_env/bin:$PATH"
    export LD_PRELOAD="$local_env/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    export PYTHONPATH="$local_env/.vendor:$RESEARCH_ROOT/src"
    echo "Staged runtime on node $(date -u -Iseconds)"
fi
"$@"
