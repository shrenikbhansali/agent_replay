"""Cost of one simultaneous reversal by deleting or duplicating released GPQA rows.

The optimization provides a proposed witness. Only integer arithmetic in
certify and realize is used to decide exactness. Publish aggregate dual vectors,
bounds and histogram hash. Keep selected row records private.
"""
import json
import os
from pathlib import Path
import warnings

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,linprog,milp

from rank2 import verify_gpqa as gp
from rank2.acquire import ROOT,sha

SCALE=10**10
VER=ROOT/"rank2/evidence/gpqa_replay.json"


def release():
    panel,target=gp.public_panel(ROOT/".bench/oral/ppe")
    rows=[gp.row_table(*r) for r in panel]
    raw=[options[original] for original,options in rows]
    y=np.array(sorted(raw),dtype=np.int64)
    assert y.shape==(512,13)
    ref=json.loads(VER.read_bytes())
    result=y.sum(0)
    assert result.tolist()==ref["released"] and np.allclose(result/2560,target)
    order=np.argsort(-result,kind="stable")[::-1]
    return y[:,order],order


def gains(y):
    return y[:,:-1]-y[:,1:]


def certify(y,w,den,name):
    """Linear score in total adjacent differences must be at least sum(w)."""
    assert name in ("delete","replace") and min(w)>=0 and sum(w)>0 and den>0
    assert all(isinstance(a,int) for a in w) and len(w)==y.shape[1]-1
    price=sorted(sum(int(v)*int(x) for v,x in zip(w,row)) for row in gains(y))
    need=sum(w)-sum(price)
    assert need>0
    if name=="delete":
        inc=[-x for x in price[:-1]]
    else:
        inc=[price[~j]-price[j] for j in range(len(price)//2)]
    remaining=need
    budget=0
    for x in inc:
        if x<=0 or remaining<=0:
            break
        remaining-=x
        budget+=1
    return dict(weights=w,scale=den,target=need,
                lower=budget if remaining<=0 else None,
                last_shortfall=remaining+(inc[budget-1] if budget else 0) if remaining<=0 else remaining)


def realize(y,weights,name):
    assert len(weights)==len(y) and np.issubdtype(weights.dtype,np.integer)
    assert int(weights.min())>=0
    if name=="replace":
        assert int(weights.max())<=2 and int(weights.sum())==len(y)
    else:
        assert name=="delete" and int(weights.max())==1
    scores=[sum(int(k)*int(x) for k,x in zip(weights,vec)) for vec in y.T]
    gaps=[x-z for x,z in zip(scores,scores[1:])]
    assert min(gaps)>=1
    return dict(edits=int((weights==0).sum()),retained=int(weights.sum()),scores=scores,gaps=gaps)


def propose(y,name,limit):
    n=len(y)
    replace=name=="replace"
    d=gains(y)
    # x = rows deleted. The next n variables (if present) add copies.
    A=d.T if not replace else np.column_stack([d.T,-d.T])
    rhs=d.sum(0)-1
    cost=np.r_[np.ones(n),np.zeros(n)] if replace else np.ones(n)
    extra=np.r_[np.ones(n),-np.ones(n)][None] if replace else None
    lp=linprog(cost,A_ub=A,b_ub=rhs,A_eq=extra,b_eq=[0] if replace else None,
               bounds=(0,1),method="highs-ds")
    assert lp.success
    w=np.rint(-lp.ineqlin.marginals*SCALE).astype(np.int64).tolist()
    dual=certify(y,w,SCALE,name)
    assert dual["lower"] is not None and dual["last_shortfall"]>0
    lower=int(dual["lower"])
    constraints=[LinearConstraint(A,-np.inf,rhs),LinearConstraint(cost,lower,np.inf)]
    if replace:
        constraints.append(LinearConstraint(extra,0,0))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected")
        mip=milp(cost,integrality=1,bounds=Bounds(0,1),constraints=constraints,
             options=dict(threads=1,presolve=True,time_limit=limit,mip_rel_gap=0.))
    record=dict(dual=dual,lp=float(lp.fun),status=int(mip.status),certified=False)
    if mip.x is None:
        return record,None
    bits=np.rint(mip.x).astype(np.int64)
    weight=1-bits[:n]
    if replace:
        weight+=bits[n:]
    record["witness"]=primal=realize(y,weight,name)
    assert primal["edits"]>=lower
    record["certified"]=bool(primal["edits"]==lower)
    return record,weight


def main():
    job=os.environ["SLURM_JOB_ID"]
    folder=Path(os.environ["RANK_PRIVATE"])
    assert __debug__ and not (folder/"reverse_cost.json").exists()
    y,order=release()
    out=dict(job=job,order=order.tolist(),release=y.sum(0).tolist(),panels={},
             pins={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(gp.__file__),VER]})
    for name in ("delete","replace"):
        record,weight=propose(y,name,190.)
        if weight is not None:
            f=folder/(name+".npy")
            np.save(f,weight,allow_pickle=False)
            record["private"]=sha(f)
            assert realize(y,np.load(f,allow_pickle=False),name)==record["witness"]
        out["panels"][name]=record
        print(name,record["lp"],record["dual"]["lower"],record.get("witness",{}).get("edits"),flush=True)
    with (folder/"reverse_cost.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print("PASS computation",job,[v["certified"] for v in out["panels"].values()],flush=True)


if __name__=="__main__":
    main()
