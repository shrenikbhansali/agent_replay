"""Paired analyses of matched replays on SGD. See notes/944_pre.md."""
from pathlib import Path
import os,sys
import numpy as np
import cxstats as st
import cxpanel as panel
import replay944 as w

def history(m,s,arms,pins,b):
    q=st.check(943,m,s,"B",pins)
    assert q["release"]==b["release"]
    assert int(q["seed"])==s and q["model"]==m
    y=np.asarray(q["wave1"]["grades"]["strict"])
    assert y.shape==(733,4) and q["support"]["covered"]==int((y.sum(1)>0).sum())
    sign=w.r.orient(b["wave1"],y)
    cost={};common={};data={"B":q["dev_eval"]};ev=None
    for a in arms:
        if a=="B":continue
        z=data[a]=st.check(944,m,s,a,pins)
        assert z["rule"]==a and z["model"]==m and int(z["seed"])==s
        info=z["info"];v=info["collect"]
        if a in w.r.ALL:assert info["orientation"]==sign
        obs=np.array([[j in w.view_indices(x,s,a) for j in range(4)] for x in b["wave1"]])
        credit=y*obs
        assert obs.sum()==v["observed"] and credit.sum()==v["accepted"]
        assert (credit.sum(1)>0).sum()==v["covered"] and abs(z["cost"]["mass"]-credit.sum())<1e-6
        assert [v["by_view"][name] for name in "DFRL"]==credit.sum(0).tolist()
        if ev is not None:assert info["eval_hash"]==ev
        ev=info["eval_hash"]
        group="all" if a in w.r.ALL and a!="Rep" else ("Rep" if a=="Rep" else a[0])
        shared=(info["common"],v,{k:u for k,u in z["cost"].items() if k not in ("mass","nonzero")})
        if group in common:assert shared==common[group],(m,s,a)
        common[group]=shared
        cost[a]=dict(accepted=v["accepted"],covered=v["covered"],attempts=v["observed"],
            collection_tokens=v["inputs"]+v["outputs"],collected=v["by_view"],steps=z["cost"]["steps"],
            training_tokens=z["cost"]["inp"]+z["cost"]["out"],nonzero=z["nonzero_tokens"],
            seconds=z["seconds"],**info["changes"])
    return data,dict(cost=cost,orientation=sign,support=q["support"],elapsed=q["elapsed"],steps=q["steps"],
             practice=q["wave1"]["levels"]["all"]["strict"])

def stats(z):
    g={k:np.asarray(v,float) for k,v in z["grades"].items()}
    raw=g["strict"]
    assert raw.shape==(730,4) and (raw<=g["joint"]).all() and (g["joint"]<=g["keyset"]).all()
    h=panel.viewstats(raw)
    h.update({"D_"+k:v[:,0] for k,v in g.items() if k!="strict"})
    diffs=[np.ones(len(raw)),h["D_method"],h["D_keyset"],h["D_joint"],h["D"]]
    for i,name in enumerate(["wrong_method","wrong_keys","wrong_values","wrong_form"]):
        h[name]=diffs[i]-diffs[i+1]
        assert np.min(h[name])>=0
    h["right_values_bad_keys"]=h["D_bag"]*(1-h["D_keyset"])
    return h

def metrics(data,arms,pairs):
    ys={}
    for a in arms:
        y=stats(data[a])
        ys.update({a+"/"+k:v for k,v in y.items()})
    for a,b in pairs:
        name=a+"-"+b+"/"
        for k in y:ys[name+k]=ys[a+"/"+k]-ys[b+"/"+k]
        for k in ["D","intersection","union","L"]:
            ys[name+k+"_wins"]=ys[a+"/"+k]*(1-ys[b+"/"+k])
            ys[name+k+"_losses"]=ys[b+"/"+k]*(1-ys[a+"/"+k])
    return ys

def main(tag,modellist,seedlist="94301",armlist="B,T,I,U",contrasts="T-B,I-T,U-T,U-B,U-I"):
    models=modellist.split(",");seeds=list(map(int,seedlist.split(",")));arms=armlist.split(",")
    pairs=[tuple(x.split("-")) for x in contrasts.split(",")]
    for a in (models,seeds,arms,pairs):assert len(a)==len(set(a))
    assert arms[0]=="B" and all(a!=b and a in arms and b in arms for a,b in pairs)
    src={str(p.relative_to(st.ROOT)):st.sha(p) for p in [Path(__file__),Path(st.__file__),
        Path(w.__file__),w.DOC,Path(panel.__file__),w.p.data.OUT/"checked.json"]}
    bench={s:w.p.benchmark(s) for s in seeds};xs=bench[seeds[0]]["dev_eval"]
    for b in bench.values():assert [x["key"] for x in b["dev_eval"]]==[x["key"] for x in xs]
    fits={};reports={};vals=[]
    for m in models:
        current=[]
        for s in seeds:
            data,meta=history(m,s,arms,src,bench[s])
            fits[f"{m}_{s}"]=meta
            current.append(metrics(data,arms,pairs))
        stubs=[k for k in current[0] if k.split("/")[1] in ("D","F","R","L","intersection","union","average","D_method","D_keyset","D_joint","withdrawal")]
        reports[m]=panel.all_panels(xs,panel.combine(current),subset=stubs)
        vals.extend(current)
    reports["equal_model"]=panel.all_panels(xs,panel.combine(vals))
    for key,c in reports.items():
        print(key," ".join(a+"-"+b+" = %.2f"%c["all"]["levels"][a+"-"+b+"/D"]["mean"] for a,b in pairs),flush=True)
    st.export(st.RESULTS/"944"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],models=models,seeds=seeds,
            pairs=pairs,arms=arms,pins=src,fits=fits,reports=reports))
if __name__=="__main__":main(*sys.argv[1:])
