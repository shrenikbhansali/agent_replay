"""Prospective transfer forecast scoring, matched by model, history and service.
No parameter fitting on the transfer set. See notes/946_pre.md.
"""
import json,sys,os,subprocess
from pathlib import Path
import numpy as np
import cxstats as st
import forecast946 as f
import effects949 as e

def timing(cells):
    """Check forecast completed BEFORE the first matching treatment submission."""
    ids=sorted(set(i for v in cells.values() for i in v.values()))
    assert all(i.isdigit() for i in ids)
    cmd=["sacct","-X","-nP","-j",",".join(ids),"-o","JobID,JobName%100,State,Submit,Start,End"]
    r=subprocess.run(cmd,text=True,check=True,capture_output=True)
    times={}
    for line in r.stdout.splitlines():
        j,name,state,submit,start,end=line.split("|")
        if j not in ids:continue
        assert state=="COMPLETED" and submit<=start<=end and j not in times,(line,times.get(j))
        times[j]=dict(name=name,start=start,end=end,submit=submit)
    assert set(times)==set(ids)
    for k,d in cells.items():
        t=times[d["forecast"]]
        assert times[d["fit"]]["end"]<=t["submit"] and times[d["parent_check"]]["end"]<=t["start"]
        assert all(t["end"]<times[d[a]]["submit"] for a in "TIU"),(k,d,t)
    return dict(ids=cells,times=times,timezone="cluster local")

def rank(x):
    return (x[:,None]>x[None,:]).sum(1)+.5*(x[:,None]==x[None,:]).sum(1)

def cor(x,y):
    a,b=(z-z.mean() for z in (x,y))
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return st.rounded(a@b/den) if den>1e-10 else None

def metric(x,y):
    assert x.ndim==1 and x.shape==y.shape
    return dict(pred=st.rounded(x),observed=st.rounded(y),mae=st.rounded(abs(x-y).mean()),
        correct_sign=int((np.sign(x)==np.sign(y)).sum()),spearman=cor(rank(x),rank(y)))

def centered(x,y,w):
    """Each model centered within each draw of services, then pooled slope."""
    xx,xy,yy=(w@(a*b).mean(0)-((w@a.T)*(w@b.T)).mean(1) for a,b in ((x,x),(x,y),(y,y)))
    usable=(xx>1e-10)&(yy>1e-10)
    if not usable[0]:return None
    def ci(a):
        return dict(estimate=st.rounded(a[0]),ci=st.rounded(np.quantile(a[1:],[.025,.975])),draws=len(a)-1)
    return dict(slope=ci(xy[usable]/xx[usable]),r=ci(xy[usable]/np.sqrt(xx[usable]*yy[usable])),
                covariance=ci(xy),spearman=[cor(rank(a),rank(b)) for a,b in zip(x,y)])

def main(tag,modelstring,seedstring):
    models=modelstring.split(",")
    seeds=[int(s) for s in seedstring.split(",")]
    assert len(models)==len(set(models)) and set(models)<=set(f.PANEL)
    assert len(seeds)==len(set(seeds))
    assert st.sha(f.SLOPES)=="f053778593fadc935497542c242b586e93956f92e90bdaf3d3289260e6d51b75"
    src=f.pins()
    for p in (f.SLOPES,Path(__file__),Path(e.__file__)):
        src[str(p.relative_to(st.ROOT))]=st.sha(p)
    cal=json.loads(f.SLOPES.read_bytes())
    pred=[];ids={}
    for m in models:
        for s in seeds:
            p=f.OUT/m/f"{s}.json"
            z=json.loads(p.read_bytes())
            assert z["model"]==m and int(z["seed"])==s
            for name,h in z["inputs"].items():
                assert st.sha(st.ROOT/name)==h,name
                src[name]=h
            src[str(p.relative_to(st.ROOT))]=st.sha(p)
            j={"forecast":z["job"],"fit":cal["job"]}
            for a in "BTIU":
                meta=json.loads((st.RESULTS/("943" if a=="B" else "944")/m/str(s)/a/"checked.json").read_bytes())
                if a=="B":j["parent_check"]=meta["cpu"]
                else:j[a]=meta["gpu"]
            ids[f"{m}_{s}"]=j
            pred.append(z["estimates"])
    clock=timing(ids)
    y,_,groups=e.data("sgd",models,seeds,"BTIU",src)
    labels=np.asarray(groups["service"])
    sv=f.dialogue.SERVICES
    assert len(sv)==10 and set(sv)==set(labels)
    w=np.vstack([np.ones(10),np.random.default_rng(9462026).multinomial(10,[.1]*10,size=10000)])/10.
    results={}
    for pair in f.CONTRASTS:
        a,b=pair.split("-")
        change=100*(y[a][:,:,0]-y[b][:,:,0])
        D=np.column_stack([change.mean(1)]+[change[:,labels==k].mean(1) for k in sv])
        v={}
        for name in cal["slopes"][pair]:
            X=np.array([[z[pair][k]["predictions"][name] for k in ["all"]+sv] for z in pred])
            def bymodel(x):
                return x.reshape(len(models),len(seeds),-1).mean(1)
            q=bymodel(X);d=bymodel(D)
            v[name]=dict(models=metric(q[:,0],d[:,0]),histories=metric(X[:,0],D[:,0]),
              service=dict(pred=st.rounded(q[:,1:]),observed=st.rounded(d[:,1:]),
                 mae=st.rounded(abs(q[:,1:]-d[:,1:]).mean()),
                 mae_history=st.rounded(abs(X[:,1:]-D[:,1:]).mean()),
                 centered=centered(q[:,1:],d[:,1:],w)))
        obs=np.array(v["added"]["service"]["observed"])
        error=lambda name:abs(np.array(v[name]["service"]["pred"])-obs).mean(0)
        for name in v:
            delta=w@(error("added")-error(name))
            v[name]["service"]["added_minus_this_mae"]=[st.rounded(delta[0]),*st.rounded(np.quantile(delta[1:],[.025,.975]))]
        print(pair,{name:[d["models"]["mae"],d["service"]["mae"]] for name,d in v.items()})
        print(v["added"]["models"])
        results[pair]=v
    st.export(f.OUT/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],models=models,seeds=seeds,
        services=sv,N=[int((labels==k).sum()) for k in sv],inputs=src,chronology=clock,targets=results,bootstrap_seed=9462026))
if __name__=="__main__":main(*sys.argv[1:])
