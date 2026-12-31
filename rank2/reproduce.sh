#!/usr/bin/env bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/demo/matching:$PWD/paper/extensions"
store="$PWD/.bench/oral/ppe"
out="$PWD/.bench/rank2/$SLURM_JOB_ID"
mkdir "$out"
echo "$SLURM_JOB_ID" "$1"; date -u
case "$1" in
gpqa)
    python3 demo/matching/find_gpqa.py "$store" "$out/witnesses.npz"
    python3 demo/matching/audit_gpqa.py "$store" --certificate "$out/witnesses.npz" --summary "$out/gpqa.json"
    ;;
crossfit)
    python3 demo/matching/ppe.py "$store"
    python3 paper/extensions/crossfit.py --raw
    python3 reviews/v4/extensions/prompt_control.py > "$out/control.json"
    python3 - "$out/control.json" <<'PY'
import json,sys
a,b=(json.load(open(p)) for p in [sys.argv[1],"reviews/v4/extensions/prompt-control.json"])
assert a==b
print(a)
PY
    python3 paper/extensions/practice.py --raw
    ;;
joint)
    python3 demo/matching/audit_joint.py --folder results/v4/matching/swap/incumbents --negative --cache "$store"
    python3 - "$out" <<'PY'
import numpy as np, sys
from v4 import swap_score as s, swap_data as d
from pathlib import Path
for task in ['gpqa','ifeval']:
    grids=[]
    for who in d.PRIMARY:
        x,ok,key = s.check(who,task)
        assert ok.all()
        grids.append(x)
        print(task,who,key)
    values=np.stack(grids,-1)*np.array([1.,-1.])[None,None,None,:,None]
    np.save(Path(sys.argv[1])/(task+'.npy'),(1+np.sign(values))/2)
PY
    python3 demo/matching/audit_joint.py --folder results/v4/matching/swap/incumbents --negative --cache "$store" --grids "$out" --selections .bench/oral/swap/margins6
    ;;
*) exit 2 ;;
esac
date -u
echo "COMPLETE $1"
