"""Localize the change from evidence and its interaction with width.

Use only already verified panels and their historical fits. No new solves.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from rank2 import solve_archive as a, solve_decision as d

SEED=2026123247


def payoff(y,pick):
    assert (pick>=0).all() and (pick<y.shape[1]).all()
    ix=pick.reshape(len(pick),-1)
    return np.take_along_axis(y,ix,axis=1).mean(1)


def split(y,actions):
    n,k=y.shape
    assert np.isin(y,[0,1]).all() and k>4
    old=y[:,:4].max(axis=1).astype(bool)
    any_hit=y.max(axis=1).astype(bool)
    out={"covered4":old,"covered":any_hit,"new":any_hit&~old}
    levels={}
    for key in ("max/e","max/q","max/b","full/e","full/q","full/b","learned"):
        short=payoff(y,actions[4][key])
        full=payoff(y,actions[k][key])
        assert np.all(short<=old) and np.all(full<=any_hit)
        by_model=lambda size:np.take_along_axis(y,actions[size][key].reshape(n,-1),axis=1)
        repairs=((1-by_model(4))*by_model(k)).mean(1)
        damage=(by_model(4)*(1-by_model(k))).mean(1)
        assert np.allclose(full-short,repairs-damage)
        levels[key]=dict(short=short,full=full,delta=full-short)
        for measure,v in dict(**levels[key],repairs=repairs,damage=damage).items():
            out[key+"/"+measure]=v
            out[key+"/"+measure+"/previously_covered"]=v*old
            out[key+"/"+measure+"/previously_uncovered"]=v*~old
    for kind in ("max","full"):
        e=kind+"/e"
        for alt in ([kind+"/q",kind+"/b"]+(["learned"] if kind=="full" else [])):
            for measure in ("short","full","delta"):
                key=e+"-"+alt+"/"+measure
                v=levels[e][measure]-levels[alt][measure]
                out[key]=v
                out[key+"/previously_covered"]=v*old
                out[key+"/previously_uncovered"]=v*~old
                assert np.all(v*~old<=out[e+"/repairs"]+1.e-15)
                assert np.all(v*~old>=-out[alt+"/repairs"]-1.e-15)
                if measure=="delta":
                    assert np.allclose(v*~old,out[e+"-"+alt+"/full/previously_uncovered"])
    return out


def main(task):
    assert __debug__ and task in ("nq","span")
    job=os.environ["SLURM_JOB_ID"]
    root=a.ROOT
    target=Path(os.environ["RANK_PRIVATE"])/("where_"+task+".json")
    files=[root/"rank2"/(f+".py") for f in ("where","solve_archive","solve_decision")]
    files+=[root/"prereg/rank2_where.md"]
    files+=[a.DIR/(s+".json") for s in (("span_assessment","span_calibrate","check_span_calibrate")
                          if task=="span" else ("nq_calibrate","check_solve_nq","solve_nq_assess"))]
    hashes={str(p.relative_to(root)):a.sha(p) for p in files}
    _,panel,picks,seq=(a._span() if task=="span" else a._nq())
    keep=panel["mask"]
    groups=panel["groups"][keep]
    y=panel["grades"][a.PRIMARY[task]][keep]
    assert y.shape==((6543,10) if task=="span" else (667,31))
    choices={w:{s:col[keep] for s,col in row.items()} for w,row in picks.items()}
    values=split(y,choices)
    stats=d.historical_intervals(values,groups,SEED,resample=task=="nq")
    for key,x in stats.items():
        if key.endswith("/previously_covered"):
            t=key[:-len("/previously_covered")]
            assert abs(x["mean"]+stats[t+"/previously_uncovered"]["mean"]-stats[t]["mean"])<1e-12
    record=dict(job=job,pins=hashes,n=len(groups),groups=len(set(groups)),order=seq.tolist(),
                metric=a.PRIMARY[task],seed=SEED,results=stats)
    assert not target.exists()
    a.new.atomic(target,record)
    assert record==json.loads(target.read_bytes())
    print("PASS",target.name,a.sha(target),len(stats),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
