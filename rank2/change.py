"""Cost in rows/prompts of overturning the sign of every released gap.

Analyze a fully observed finite panel. Synthetic tests need only numpy.
"""
from pathlib import Path
import json
import os

import numpy as np

ROW=("rematch","delete","replace")
GROUP=("prompt","drop_prompt","copy_prompt")
ALL=ROW+GROUP
PCT=(5,10,25,100)


def benefits(delta):
    """Maximum gains from each extra repetition, with weights in {0,1,2}."""
    ordered=np.sort(delta)
    k=len(delta)//2
    return ordered[::-1][:k]-ordered[:k]


def threshold(gain,gap):
    assert gap>0
    curve=np.sort(np.maximum(0,gain))[::-1].cumsum(dtype=np.int64)
    def first(h):
        k=int(np.searchsorted(curve,h))
        return k+1 if k<len(curve) else None
    return {"weak":first(gap),"strict":first(gap+1)}


def compute(values,baseline,groups):
    n,m=baseline.shape
    names,inverse,counts=np.unique(groups,return_inverse=True,return_counts=True)
    g=len(names)
    assert n>=g>0 and len(values)==n==len(groups)
    assert baseline.dtype.kind in "iu"
    b=baseline.astype(np.int64)
    z=np.concatenate(values,axis=0).astype(np.int64)
    first=np.cumsum([0]+list(map(len,values)))[:-1]
    assert np.array_equal(np.logical_or.reduceat(np.all(z==np.repeat(b,list(map(len,values)),0),axis=1),first),np.ones(n,bool))
    pairs=[]
    total=b.sum(0)
    for a in range(m):
        for k in range(m):
            gap=int(total[a]-total[k])
            if gap<=0:
                continue
            diff=b[:,a]-b[:,k]
            gain=diff-np.minimum.reduceat(z[:,a]-z[:,k],first)
            assert (gain>=0).all()
            bygroup=np.zeros((g,2),dtype=np.int64)
            np.add.at(bygroup,inverse,np.column_stack([diff,gain]))
            d,e=bygroup.T
            repeated=np.concatenate([benefits(d[counts==j]) for j in np.unique(counts)])
            improvements=dict(rematch=gain,delete=np.sort(diff)[1:],replace=benefits(diff),
                        prompt=e,drop_prompt=np.sort(d)[1:],copy_prompt=repeated)
            row=dict(a=a,b=k,gap=gap)
            for name,benefit in improvements.items():
                row[name]=threshold(benefit,gap)
            pairs.append(row)
    return dict(rows=n,models=m,prompts=g,pairs=pairs)


def verify(computed,check):
    fields=("models","rows","prompts")
    assert all(computed[k]==check[k] for k in fields)
    assert len(computed["pairs"])==len(check["pairs"])
    for direct,other in zip(computed["pairs"],check["pairs"],strict=True):
        assert all(direct[k]==other[k] for k in ("a","b","gap"))
        for method in (*ROW,"prompt"):
            for key in ("weak","strict"):
                assert direct[method][key]==other[method][key]
            cost=other[method]
            available=[v for v in (cost["tie"],cost["strict"]) if v is not None]
            assert cost["weak"]==(min(available) if available else None)
            direct[method]["tie"]=cost["tie"]
    return len(computed["pairs"])*8


def summarize(table,total):
    """Leader at release, runner-up(s) and all strictly ordered comparisons."""
    leader=np.flatnonzero(total==total.max())
    lower=total[total<total.max()]
    assert len(lower)>0
    runner=np.flatnonzero(total==lower.max())
    assert len(leader)==1
    def measures(pairs):
        out={}
        for name in (*ALL,"replace_both","copy_prompt_both"):
            key=name.removesuffix("_both")
            maximum=table["rows" if key in ROW else "prompts"]
            cost=np.array([p[key]["strict"] or maximum+1 for p in pairs])*(2 if name!=key else 1)
            attainable=cost<=maximum
            out[name]=dict(minimum=int(cost.min()) if attainable.any() else None,
                           count={str(q):int((100*cost<=maximum*q).sum()) for q in PCT})
        return dict(pairs=len(pairs),changes=out)
    leaders=[p for p in table["pairs"] if p["a"] in leader]
    rows=[p for p in leaders if p["b"] in runner]
    return dict(leader=leader.tolist(),runner=runner.tolist(),totals=total.tolist(),
            top=measures(leaders),all=measures(table["pairs"]),runner_up=measures(rows))


def run():
    import crossfit as c, ppe, match
    from v4 import leader_transfer
    from rank2 import change_check, verify_gpqa
    from rank2.acquire import ROOT,sha
    if not __debug__:
        raise RuntimeError("assertions required")
    sources=[Path(x.__file__) for x in (c,ppe,match,leader_transfer,change_check,verify_gpqa)]
    sources.extend((Path(__file__),ROOT/"prereg/rank2_change.md",
                    ROOT/"rank2/evidence/ppe_dev.json",ROOT/"rank2/evidence/gpqa_replay.json"))
    pins={str(x.resolve().relative_to(ROOT)):sha(x) for x in sources}
    verify_gpqa.pinned(c.DATA)
    previous=json.loads((ROOT/"rank2/evidence/ppe_dev.json").read_bytes())
    gpqa=json.loads((ROOT/"rank2/evidence/gpqa_replay.json").read_bytes())
    extra=leader_transfer.scores()
    out={}
    checked=0
    for task in c.TASKS:
        x,meta=ppe.load(c.DATA,task)
        scores=np.concatenate([x["scores"][:,:,:13],extra[task]],axis=2)
        names=meta["models"][:13]+extra["names"]
        assert previous[task]["models"]==names and scores.shape==(len(x["y"]),32,16)
        layout=match.support(x["y"],x["original"])
        bank=match.alternatives(scores,x["length"],layout)
        values=np.split(bank["count"],bank["starts"][1:])
        baseline=bank["released"]
        block=out[task]={}
        for m in (13,16):
            base=baseline[:,:m].astype(np.int64)
            total=base.sum(0)
            np.testing.assert_allclose(total/(5*len(base)),previous[task][str(m)]["full_scores"][0],rtol=0,atol=1e-12)
            v=[u[:,:m] for u in values]
            table=compute(v,base,x["groups"])
            alt=change_check.check(v,base,x["groups"])
            checked+=verify(table,alt)
            summary=summarize(table,total)
            if task=="gpqa" and m==13:
                assert len(values)==512 and sum(map(len,v))==9550
                assert names[summary["leader"][0]]==gpqa["leader"]
                assert names[summary["runner"][0]]==gpqa["runner_up"]
                for row in table["pairs"]:
                    if row["a"]==summary["leader"][0]:
                        entry=gpqa["competitors"][names[row["b"]]]
                        assert row["gap"]==entry["released"]
                        assert bool(row["rematch"]["strict"])==(entry["range"][0]<0)
            print(task,m,"leader",[(k,s["minimum"]) for k,s in summary["top"]["changes"].items()],flush=True)
            block[str(m)]=dict(table=table,summary=summary)
    private=Path(os.environ["RANK_PRIVATE"])
    result=dict(job=os.environ["SLURM_JOB_ID"],pins=pins,verified=checked,panels=out)
    target=private/"change.json"
    assert not target.exists() and checked>5000
    with target.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    assert json.loads(target.read_bytes())==result
    print("PASS",target.name,sha(target),checked,flush=True)


if __name__=="__main__":
    run()
