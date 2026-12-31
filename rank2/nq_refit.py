"""Does expansion still help with separate four-answer fits? NQ exploration only."""
import json,os
from pathlib import Path
import numpy as np
from rank2 import nq_calibrate as c
from rank2.nq_calibrate import ROOT,p,v,ha,sha,save

CAL=c.DIR/"nq_calibrate.json"
RIDGE=(.25,1.,4.,16.,64.)
ARMS="qebu"


def fit(a,y,b,tags,ridge):
    """Score masks at four using historical four-way features, at full using full."""
    assert not set(a.groups)&set(b.groups)
    seq,mu=v.reliability(y,a.groups)
    w=v.weights(a.groups)*len(y)
    out={}
    for size in [4,len(seq)]:
        menu=seq[:size]
        xa,_=v.features(a,menu,mu)
        xb,_=v.features(b,menu,mu)
        def arg(i,j):
            pred=v.logistic(i,y[:,menu],w,ridge=ridge)
            return menu[pred(j).argmax(1)]
        picks={"learned":arg(xa,xb)}
        for arm in ARMS:
            for tag in tags:
                k=arm+"/"+tag
                ax=v.richer(a,menu,xa,k)
                bx=v.richer(b,menu,xb,k)
                picks["full/"+k]=arg(ax,bx)
                picks["verdict/"+k]=arg(ax[:,:,28:],bx[:,:,28:])
                picks["point/"+k]=arg(ax[:,:,:32],bx[:,:,:32])
        out[size]=picks
    return out


def report(y,actions,tags):
    small,large=[v.pooled({k:v.take(y,j) for k,j in picks.items()},tags)
                 for _,picks in sorted(actions.items())]
    delta={k:large[k]-x for k,x in small.items()}
    out={}
    for label,vals in [("four",small),("all",large),("D",delta)]:
        out.update({label+"/"+k:x for k,x in vals.items()})
        for k in ("learned","full/q","full/b","full/u","verdict/e","point/e"):
            out[label+"/full/e-"+k]=vals["full/e"]-vals[k]
    return out


def main():
    src={**c.pins(),**{str(k.resolve().relative_to(ROOT)):sha(k) for k in [CAL,Path(c.__file__),Path(__file__)]}}
    ref=json.loads(CAL.read_bytes())
    assert ref["pins"]==c.pins()
    a,b,digest,_=p.assess()
    assert digest==sha(p.LOCK)
    x,t=c.aligned(a,b)
    w,d=ha.weights(b.groups)
    panels={}
    for ridge in RIDGE:
        act=fit(x,a.y["c"],t,p.DIRECT,ridge)
        y=b.grades["c"]
        keys=list(y) if ridge==4 else [p.METRIC]
        reports={k:ha.columns(report(y[k],act,p.DIRECT),w,d) for k in keys}
        if ridge==4:
            for k,z in act[31].items():
                if k=="learned" or k.startswith("full/"):
                    assert c.token(z)==ref["actions"]["31"][k]
            for k in keys:
                assert abs(reports[k]["all/full/e"]["point"]-ref["metrics"][k]["all/full/e"]["point"])<1.e-9
        panels[str(ridge)]=reports
        print(ridge,reports[p.METRIC]["D/full/e"],flush=True)
    assert all(sha(ROOT/k)==q for k,q in src.items())
    save(Path(os.environ["RANK_PRIVATE"])/"nq_refit.json",
         dict(job=os.environ["SLURM_JOB_ID"],pins=src,seed=ha.SEED,draws=ha.DRAWS,penalties=panels))
    print("PASS",len(panels))


if __name__=="__main__":
    main()
