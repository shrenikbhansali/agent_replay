"""Matched history, display, diagnostic and cost summaries for Studies 938 and 939."""
import sqlite3
from pathlib import Path
import json,sys
import numpy as np
import cxstats as st
import replay939 as r
from cxlearn938 import ap,VIEWS
FIELDS=("strict","joint","method","keyset","valid","stopped","bag")
MAIN=("B","T","I","U")

def check_history(model,seed,arms,pins):
    base=st.check(938,model,seed,"B",pins)
    b=r.p.benchmark(str(seed))
    assert base["training_steps"]==112
    y=np.array(base["wave1"]["grades"]["strict"])
    sign=r.orient(b["wave1"],y)
    accepted=(y.sum(1)>0)
    assert base["support"]["covered"]==accepted.sum()
    a={"B":base["dev_eval"]}
    common={};cost={}
    evaluation=None
    for arm in arms:
        if arm=="B":continue
        z=a[arm]=st.check(939,model,seed,arm,pins)
        assert z["rule"]==arm and str(z["seed"])==str(seed) and z["model"]==model
        info=z["info"]
        if arm in r.ALL:assert sign==info["orientation"]
        views=info["collect"]
        should=np.array([[(int(v in r.observed(x,seed,arm))) for v in range(4)] for x in b["wave1"]])
        assert int(should.sum())==views["observed"]
        assert int((y*should).sum())==views["accepted"]
        assert int(((y*should).sum(1)>0).sum())==views["covered"]
        assert abs(z["cost"]["mass"]-views["accepted"])<1e-6
        if evaluation is not None:assert evaluation==info["eval_hash"]
        evaluation=info["eval_hash"]
        group="4" if arm in r.ALL and arm!="Rep" else arm[0] if arm in r.ONE else "rep"
        same=(info["common"],views,{k:v for k,v in z["cost"].items() if k not in ("mass","nonzero")})
        if group in common:assert same==common[group],(model,seed,arm)
        common[group]=same
        cost[arm]=dict(covered=views["covered"],accepted=views["accepted"],attempts=views["observed"],
               collected=views["inputs"]+views["outputs"],train=z["cost"]["inp"]+z["cost"]["out"],
               nonzero=z["nonzero_tokens"],seconds=z["seconds"],steps=z["cost"]["steps"],
               mass=z["cost"]["mass"],**info["changes"])
    x=np.array([sign[i["action"]] for i in b["dev_eval"]],float)
    return a,x,cost,base["support"]

def signed_boot(data,sign,clusters,n=10000,seed=9392026):
    # A different set of tools can be tied in each fit. Form the ratio separately
    # per fit in each shared draw, then take the arithmetic mean across fits.
    use=sign!=0
    assert np.all(use.sum(1)>0)
    labels,idx=np.unique(clusters,return_inverse=True)
    cluster=(idx[:,None]==np.arange(len(labels))).astype(float)
    draws=np.random.default_rng(seed).multinomial(len(labels),np.ones(len(labels))/len(labels),size=n)
    den=(use@cluster)@draws.T
    ok=(den>0).all(0)
    def evaluate(v):
        x=100*v*sign
        ratios=x.sum(1)/use.sum(1)
        estimate=(((x@cluster)@draws[ok].T)/den[:,ok]).mean(0)
        return dict(mean=st.rounded(ratios.mean()),by_fit=st.rounded(ratios),usable=int(ok.sum()),
                    lo=st.rounded(np.quantile(estimate,.025)),hi=st.rounded(np.quantile(estimate,.975)))
    return dict(reps=n,seed=seed,requests=use.sum(1).tolist(),results={k:evaluate(v) for k,v in data.items()})

def predictions(fit,arm):
    gs=fit[arm]["grades"]
    g={k:np.asarray(gs[k],float) for k in FIELDS}
    y=g["strict"]
    assert y.shape==(256,4) and np.all(y<=g["joint"]) and np.all(g["joint"]<=g["keyset"])
    out={v:y[:,j] for j,v in enumerate(VIEWS)}
    out.update(intersection=y.min(1),union=y.max(1),mean=y.mean(1),withdrawal=y[:,3]-y[:,0],
               interaction=(y[:,0]-y[:,1]-y[:,2]+y[:,3])/2)
    out.update({"D_"+k:x[:,0] for k,x in g.items() if k!="strict"})
    out.update(D_missing_tool=1-g["method"][:,0],D_badkeys=g["method"][:,0]-g["keyset"][:,0],
               D_badpayload=g["keyset"][:,0]-g["joint"][:,0],D_syntax=g["joint"][:,0]-y[:,0],
               D_right_values_wrong_keys=g["bag"][:,0]*(1-g["keyset"][:,0]))
    assert np.allclose(out["D"]+sum(out[k] for k in ("D_missing_tool","D_badkeys","D_badpayload","D_syntax")),1)
    return out

def estimates(hists,arms,pairs,boot):
    tables={}
    for arm in arms:
        a=[predictions(d,arm) for d,x,c,u in hists]
        tables[arm]={k:np.stack([v[k] for v in a]) for k in a[0]}
    for a,b in pairs:
        tables[a+"-"+b]={k:val-tables[b][k] for k,val in tables[a].items()}
        tables[a+"-"+b].update(wins=tables[a]["D"]*(1-tables[b]["D"]),
                                losses=tables[b]["D"]*(1-tables[a]["D"]))
    sign=np.stack([x for d,x,c,u in hists])
    out={}
    for name,p in boot.items():
        rows={}
        for label,mat in tables.items():
            a=rows[label]={k:p(vals) for k,vals in mat.items()}
            if "-" not in label:
                a["payload_given_keys"]=p.ratio(mat["D_joint"],mat["D_keyset"])
                scores=np.stack([a[v]["by_fit"] for v in VIEWS])
                a["min_view_mean"]=st.rounded(scores.mean(1).min())
                a["per_fit_min"]=st.rounded(scores.min(0))
        out[name]=dict(info=p.info,levels=rows)
        out[name]["signed"]=signed_boot({k:v["interaction"][:,p.mask] for k,v in tables.items()},
                                           sign[:,p.mask],tools[p.mask])
    return out

ev=ap.build_apigen_stream()["dev_eval"]
tools=np.array([x["action"] for x in ev])
novel=np.array([x["novel_strict"] for x in ev],bool)
multi=np.array([len(x["args"])>1 for x in ev],bool)
assert len(ev)==256 and novel.sum()==162 and (multi&novel).sum()==74

def main(dst,modellist,seedlist,armlist,contrasts):
    models=modellist.split(",");seeds=list(map(int,seedlist.split(",")))
    arms=armlist.split(",");pairs=[tuple(p.split("-")) for p in contrasts.split(",")]
    assert len(set(arms))==len(arms) and arms[0]=="B" and len(models)==len(set(models)) and len(set(seeds))==len(seeds)
    assert all(a!=b and a in arms and b in arms for a,b in pairs)
    pins={}
    res=dict(models=models,seeds=seeds,arms=arms,pairs=pairs,pins=pins,
             analysis={f.name:st.sha(f) for f in [Path(__file__),Path(st.__file__),Path(r.__file__)]},
             costs={},support={},reports={})
    boot={"all":st.Paired(tools),"novel":st.Paired(tools,novel),"novel_multi":st.Paired(tools,novel&multi)}
    pooled=[]
    for m in models:
        hist=[check_history(m,s,arms,pins) for s in seeds]
        res["costs"][m]=[cost for a,x,cost,u in hist]
        res["support"][m]=[u for a,x,cost,u in hist]
        pooled.extend(hist)
        res["reports"][m]=estimates(hist,arms,pairs,boot)
    res["reports"]["equal_model"]=estimates(pooled,arms,pairs,boot)
    for k,panel in res["reports"].items():
        print(k,"all",*[a+"-"+b+" %.2f"%panel["all"]["levels"][a+"-"+b]["D"]["mean"] for a,b in pairs],flush=True)
    st.export(dst,res)
if __name__=="__main__":main(*sys.argv[1:])

