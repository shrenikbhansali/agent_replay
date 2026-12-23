"""Prospective conditional transfer tests and paired shifts at the same parent."""
import sys,json
from pathlib import Path
import numpy as np
import cxstats as st
import fit949 as f
import parent938 as ap
import dialog942 as sd

def rounded(v):
    return np.round(np.asarray(v,dtype=float),7).tolist()

def estimate(point,dist):
    valid=dist[np.isfinite(dist)]
    q=dict(mean=rounded(point),usable=len(valid))
    if len(valid):q.update(lo=rounded(np.quantile(valid,.025)),hi=rounded(np.quantile(valid,.975)))
    return q

class Grouped:
    # Within a group, each fit may have a different number of eligible calls.
    def __init__(self,ids,seed=9492026,n=10000):
        keys,ix=np.unique(ids,return_inverse=True)
        self.group=(ix[:,None]==np.arange(len(keys))).astype(float)
        self.w=np.random.default_rng(seed).multinomial(len(keys),np.ones(len(keys))/len(keys),size=n).astype(float)
        self.info=dict(n=len(ids),clusters=len(keys),draws=n,seed=seed)

    def agg(self,x):
        return (x@self.group)@self.w.T

    def conditional(self,z,use):
        n=use.sum(1)
        valid=n>0
        y=z[valid]*use[valid]
        per_fit=y.sum(1)/n[valid]
        den=self.agg(use[valid])
        v=(den>0).all(0)
        sample=np.full(len(v),np.nan)
        if len(per_fit)==0:return None,sample
        sample[v]=(self.agg(y)[:,v]/den[:,v]).mean(0)
        result=estimate(per_fit.mean(),sample)
        result.update(per_fit=rounded(per_fit),pooled=rounded(y.sum()/n.sum()),net=rounded(y.sum()/100))
        return result,sample

def data(task,models,seeds,arms,pins):
    if task=="api":
        a,b=938,939
        xs=ap.benchmark(seeds[0])["dev_eval"]
        groups={"tool":[x["action"] for x in xs]}
    elif task=="sgd":
        a,b=943,944
        xs=sd.verified()["dev_eval"]
        groups={v:[x[v] for x in xs] for v in ("dialogue","service")}
    else:raise ValueError(task)
    y={arm:[] for arm in arms}
    for m in models:
        for seed in seeds:
            identity=None
            for arm in y:
                z=st.check(a if arm=="B" else b,m,seed,arm,pins)
                assert str(z["seed"])==str(seed)
                if arm=="B":
                    z=z["dev_eval"]
                else:
                    assert z["rule"]==arm
                    sig=(z["info"]["common"],z["info"]["collect"],z["info"]["eval_hash"])
                    if identity is not None:assert identity==sig
                    identity=sig
                y[arm].append(z["grades"]["strict"])
    y={k:np.asarray(v,float) for k,v in y.items()}
    assert all(z.shape==(len(models)*len(seeds),len(xs),4) for z in y.values())
    return y,xs,groups

def outcomes(y):
    return dict(D=y[:,:,0],any=y.max(2),none=1.-y.max(2),all=y.min(2),avg=y.mean(2),
                mixed=(y.max(2)-y.min(2)),F=y[:,:,1],R=y[:,:,2],L=y[:,:,3])

def subgroup(y,boot):
    b=y["B"];n=b.sum(2);d=b[:,:,0]
    v={a:outcomes(z) for a,z in y.items()}
    masks=dict(all=n>=0,stable=n==4,unsolved=n==0,mixed=(n>0)&(n<4),
               recoverable=(n>0)&(d==0),at_risk=(n<4)&(d==1))
    stats={};draws={}
    for group,use in masks.items():
        panel=stats[group]=dict(counts=use.sum(1).tolist(),n=int(use.sum()),levels={})
        for a,z in v.items():
            info={}
            for k,x in z.items():
                if group!="all" and k not in ("D","all","none","avg"):continue
                t=(x*use).sum(1);size=use.sum(1)
                if not size.sum():continue
                info[k]=dict(mean=rounded(100*(t[size>0]/size[size>0]).mean()),
                             pooled=rounded(100*t.sum()/size.sum()))
            panel["levels"][a]=info
        for a,k in [("U","T"),("I","T"),("U","B"),("T","B")]:
            if a not in v or k not in v:continue
            label=a+"-"+k
            info=panel["levels"][label]={}
            for field,x in v[a].items():
                if group!="all" and field not in ("D","all","none","avg"):continue
                if group!="all" and a+"-"+k not in ("U-T","I-T"):continue
                res,s=boot.conditional(100*(x-v[k][field]),use)
                if res is None:continue
                info[field]=res
                if field=="D" and group in ("recoverable","at_risk"):draws[(group,label)]=s
    comp={}
    for pair in ("U-T","I-T"):
        if ("recoverable",pair) not in draws or ("at_risk",pair) not in draws:continue
        comp[pair]=estimate(stats["recoverable"]["levels"][pair]["D"]["mean"]-
                        stats["at_risk"]["levels"][pair]["D"]["mean"],
                        draws["recoverable",pair]-draws["at_risk",pair])
    return dict(info=boot.info,panel=stats,recoverable_minus_risk=comp)

def test(y,coefs,boot):
    predictions=f.forecast(y["B"],coefs)
    results={}
    for a in "UI":
        if a not in y:continue
        delta=f.center(y[a]-y["T"])
        scores={k:np.square(pred-delta).mean(2) for k,pred in predictions[a].items()}
        fits={};interval={}
        for k,x in scores.items():
            val=x.mean(1)
            fits[k]=dict(mean=rounded(val.mean()),per_fit=rounded(val))
            if k==a:continue
            diff=x-scores[a] # positive favors corresponding predictor
            den=boot.agg(np.ones_like(diff[:1]))
            row=estimate(diff.mean(),(boot.agg(diff)/den).mean(0))
            row.update(per_fit=rounded(diff.mean(1)),relative=rounded(100*diff.mean()/x.mean()))
            interval[k]=row
        results[a]=dict(mse=fits,rival_minus_own=interval)
    return results

def main(task,modelstring,seedstring,dst,arms="BTIU"):
    models=modelstring.split(",");seeds=[int(s) for s in seedstring.split(",")]
    cal=f.OUT/"fit.json"
    assert st.sha(cal)=="a6ad525140b5b80e2aabfd7f878688a85b3499d149bfe1d309de6c775fd72795"
    coefs=json.loads(cal.read_bytes())["slope"]
    pins={str(p.relative_to(st.ROOT)):st.sha(p) for p in
          (Path(__file__),Path(st.__file__),Path(f.__file__),f.DOC,cal)}
    y,xs,groups=data(task,models,seeds,arms,pins)
    reports={}
    for k,labels in groups.items():
        boot=Grouped(labels)
        r=reports[k]=subgroup(y,boot)
        r["prediction"]=test(y,coefs,boot)
        print(k,"D recovery and risk",*[r["panel"][j]["levels"]["U-T"]["D"]["mean"] for j in ("recoverable","at_risk")])
        print("rival minus own",[(a,ks["rival_minus_own"]["I" if a=="U" else "U"]["mean"]) for a,ks in r["prediction"].items()])
    st.export(dst,dict(task=task,models=models,seeds=seeds,arms=arms,pins=pins,reports=reports))
if __name__=="__main__":main(*sys.argv[1:])

