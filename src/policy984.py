"""Paired, label-free fallback policies on the complete grid of checked calls.
Use of 'Repair' and 'Compile' requires the registry crosswalk. All others just use the signatures.
"""
from pathlib import Path
import sys,os,itertools
import numpy as np
import match974 as q
import report974 as ref
from report974 import data,p,st
DOC=st.ROOT/"notes/984_pre.md"
VIEWS="CXEAM"
SHARES=[0,.01,.05,.10,.20,.50,1.]
RULES=("Direct","None","Filter","Retry","Repair","Compile")

def load(a,m,s,src):
    if a.startswith("tok-"):d=982;a=a[4:]
    elif a.count("_")==2:d=979
    elif "_" in a or a in ref.BASE:d=974
    else:d=976
    return st.check(d,m,"94301" if a=="Cold" else s,a,src)

def detector(b):
    _,info,shows=q.render(b)
    flags={v:[] for v in VIEWS}
    for i,x in enumerate(info):
        legal={row["action"] for row in b["books"][x["version"]].values()}
        assert len(legal)==23
        for v in VIEWS:
            # Read only the printed method identifiers. No oracle role or request label.
            actions=[e["action"] for e in shows[len(q.VIEWS)*i+q.VIEWS.index(v)]]
            assert len(actions)==2
            flags[v].append(any(nm not in legal for nm in actions))
    assert not any(flags["C"]) and all(all(flags[t]) for t in VIEWS[1:])
    return info,{v:np.array(z) for v,z in flags.items()}

def cells(t,flags):
    out={}
    for v in VIEWS:
        bad=1-t["valid"+v]
        assert not np.any(bad*t[v])
        y=out[v]=dict(Direct=t[v],None_=t["F"],Filter=np.where(flags[v],t["F"],t[v]),
               Retry=t[v]+bad*t["F"],Repair=t["aligned"+v],Compile=t["C"],extra=bad)
        y["None"]=y.pop("None_")
        assert np.all(y["Retry"]>=y["Direct"]) and np.all(y["Repair"]>=y["Direct"])
        assert all(np.isin(z,[0,1]).all() for z in y.values())
    return out

def crossover(a,b,boot,domains):
    # a and b are paired policy differences on clean and mismatched traffic.
    ca,cb=(x.mean(axis=0) for x in [a,b])
    da,db=(boot.w@(boot.group.T@np.stack([ca,cb]).T)).T
    def point(x,y):
        return float(x/(x-y)) if x*y<0 else None
    inside=(da*db)<0
    dist=da[inside]/(da[inside]-db[inside])
    bounded=np.array([[ca[domains==d].sum(),cb[domains==d].sum()] for d in np.unique(domains)])
    def diff(z):return dict(mean=st.rounded(z.mean()*100),by_fit=st.rounded(z.mean(1)*100))
    mix={}
    for r in SHARES:
        q=(1-r)*da+r*db
        lo,hi=st.rounded(100*np.quantile(q,[.025,.975]))
        mix[str(r)]={**diff((1-r)*a+r*b),"lo":lo,"hi":hi}
    return dict(delta=mix,threshold=point(ca.mean(),cb.mean()),by_fit=[point(x,y) for x,y in zip(a.mean(1),b.mean(1))],
             crossing=st.rounded(inside.mean()),clean_negative=st.rounded((da<0).mean()),
             stale_positive=st.rounded((db>0).mean()),
             conditional=st.rounded(np.quantile(dist,[.025,.975])) if len(dist) else None,
             by_service_bounds=st.rounded([f(bounded,axis=1).sum()*100/len(domains) for f in (np.min,np.max)]))

def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement",high="Auto_Conflict",low="Auto_Agreement"):
    models,seeds,arms=[q0.split(",") for q0 in [ms,ss,aa]]
    assert all(len(set(q0))==len(q0) for q0 in (models,seeds,arms)) and high!=low and {high,low}<=set(arms)
    files=[Path(__file__),DOC,Path(ref.__file__),Path(q.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"]
    src={str(x.relative_to(st.ROOT)):st.sha(x) for x in files}
    d=q.p.benchmark(seeds[0]);xs=d["dev_eval"]
    info,flags=detector(d)
    fits=[];reports=[]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);ev=None;report={}
        for a in arms:
            z=load(a,m,s,src)
            t=ref.metrics(z)
            assert z["current"]["info"]==info
            if ev is None:ev=z["details"]["eval_hash"]["current"]
            assert ev==z["details"]["eval_hash"]["current"]
            for v,item in cells(t,flags).items():
                for k,x in item.items():report[a+"/"+k+"/"+v]=x
            for v in "DL":report[a+"/legacy/"+v]=t[v]
        for v in VIEWS:
            for rule in ("Direct","Retry","extra"):
                key="Route/"+rule+"/"+v
                report[key]=np.where(flags[v],report[high+"/"+rule+"/"+v],report[low+"/"+rule+"/"+v])
        reports.append(report)
    y=p.combine(reports)
    groups=[row["dialogue"] for row in xs];domains=np.array([row["service"] for row in xs])
    mask=np.ones(len(groups),bool)
    boot=st.Paired(groups,seed=9842026)
    level=p.batch(groups,mask,y,seed=9842026)
    comps=[]
    for rule in RULES:comps.append((high+"/"+rule,low+"/"+rule))
    for a in arms:
        for rule in ("None","Filter","Retry","Repair","Compile"):
            comps.append((a+"/"+rule,a+"/Direct"))
            comps.append((high+"/Direct",a+"/"+rule))
        comps.append(("Route/Direct",a+"/Filter"))
        comps.append(("Route/Direct",a+"/Direct"))
        comps.append(("Route/Retry",a+"/Retry"))
        if a!=high:comps.append((high+"/Direct",a+"/Direct"))
    cross={}
    for a,b in dict.fromkeys(comps):
        def delta(v):return y[a+"/"+v]-y[b+"/"+v]
        cross[a+"-"+b]={v:crossover(delta("C"),delta(v),boot,domains) for v in VIEWS[1:]}
    for k in [high+"/Direct",low+"/Direct",high+"/Filter",low+"/Filter","Route/Direct",high+"/Retry",low+"/Retry"]:
        print(k,{v:round(level["levels"][k+"/"+v]["mean"],2) for v in VIEWS},flush=True)
    q0=cross[high+"/Direct-"+low+"/Direct"]["X"]
    print("X crossing",q0["threshold"],q0["conditional"],q0["crossing"],flush=True)
    st.export(st.RESULTS/"984"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,arms=arms,fits=fits,
             detectors={k:int(v.sum()) for k,v in flags.items()},high=high,low=low,level=level,cross=cross))
if __name__=="__main__":main(*sys.argv[1:])
