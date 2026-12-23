"""Study 1055. Analyze the three inputs and paired performance under two authorities."""
import sys,os,itertools,sqlite3
from pathlib import Path
import numpy as np
import condition1055 as w
import report1054 as base
from report1054 import st,p,data
def verify(m,s,a,z,cache,meta):
    assert (z["model"],z["seed"],z["arm"])==(m,s,a)
    j=z["details"];g=np.asarray(j["grid"]).reshape(2,2,2)
    n=j["n"]
    assert g.sum()==32*n and n<=j["double"]<=j["acquired"]<=733
    for k in ("n","double","acquired","history","keys","answers","physical","length","weighted","evaluation"):
        assert cache.setdefault(k,j[k])==j[k]
    for k in ("steps","n","inp","out","mass"):
        assert cache.setdefault("bill_"+k,z["cost"][k])==z["cost"][k]
    assert cache.setdefault("padded",z["padded"])==z["padded"]
    assert j["weighted"]==[z["cost"][k]/8 for k in ("inp","out")]
    assert j["evaluation"]["parts"]==w.hx(meta)
    assert (z["cost"]["steps"],z["cost"]["n"],z["cost"]["mass"])==((n+3)//4,8*n,n)
    for axis in range(3):
        if a not in ("Agree","Cross") or axis!=2:assert np.all(g.sum(axis)==8*n)
    assert all(g.sum(axis=tuple(j for j in range(3) if j!=i)).tolist()==[16*n,16*n] for i in range(3))
    assert sum(g[i,k,u] for i,k,u in w.GRID if (k if u else i))==16*n
    if a!="Split":assert np.array_equal(g.reshape(-1),np.array(w.amount(a,"_",s))*n)
    npos=n*(8 if a in ("SoftExample","SoftList","Uniform") else 4)
    assert z["cost"]["nonzero"]==npos
    return dict(**j,bill=z["cost"],padded=z["padded"],seconds=z["seconds"],train=z["prep_train_s"],peak=z["peak"])
def features(table):
    v=base.values(table)
    for spec in ("","swap_","early_"):
        for stem,category in (("choiceM","prefer"),("choiceE","example"),("targetM","target")):
            v[spec+category]=(v[spec+stem+"_M"]+v[spec+stem+"_E"])/2
        v[spec+"worst_indicator"]=np.minimum(v[spec+"M"],v[spec+"E"])
        assert np.array_equal(v[spec+"worst_indicator"],v[spec+"paired"])
        del v[spec+"worst_indicator"]
        v[spec+"either"]=1-v[spec+"neither"]
    v["allforms"]=v["paired"]*v["swap_paired"]*v["early_paired"]
    v["average"]=(v["paired"]+v["swap_paired"]+v["early_paired"])/3
    return v
def contrasts(vals):
    for k,x,y in [("Ends","List","Example"),("Soft","SoftList","SoftExample")]:
        if x in vals and y in vals:vals[k]={n:(u+vals[y][n])/2 for n,u in vals[x].items()}
    pairs=[("List","Example"),("SoftList","SoftExample"),("Uniform","Ends"),("Uniform","Soft"),
           ("Uniform","List"),("Uniform","Example"),("Uniform","Split"),("Uniform","Agree"),
           ("Uniform","Cross"),("Cross","Agree"),("Split","Ends"),("Split","List"),("Split","Example"),
           ("SoftList","List"),("SoftExample","Example"),("Soft","Ends")]
    for a,b in pairs:
        if a in vals and b in vals:vals[a+"-"+b]={k:u-vals[b][k] for k,u in vals[a].items()}
    return vals
def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms)) and len(seeds)==1
    assert set(arms)<=set(w.ARMS)
    src=w.c.pins([Path(__file__),Path(w.__file__),w.DOC,Path(w.ask.__file__),w.ask.DOC,
                  Path(base.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
    b=w.p.benchmark(seeds[0]);xs=b["dev_eval"];_,meta=w.ask.render(b)
    masks={k:np.asarray([u[k] for u in meta],bool) for k in ("covered","shown","both")}
    masks.update(all=np.ones(730,bool),uncovered=~masks["covered"])
    fits=[];bills={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);cache={};labels={};bill=bills[m+"_"+s]={}
        grid=st.check(1000,m,s,"Grid",src)["tables"]["Four"]
        for a in arms:
            z=st.check(1055,m,s,a,src)
            bill[a]=verify(m,s,a,z,cache,meta)
            assert bill[a]["history"]==w.hx(grid)
            assert bill[a]["double"]==sum(g[0]*g[3] for g in grid["grades"])
            labels[a]=features(z["grades"])
        for key,t in contrasts(labels).items():bins.setdefault(key,[]).append(t)
    cluster=[x["dialogue"] for x in xs]
    assert len(cluster)==730 and len(set(cluster))==320
    report={}
    for name,hist in bins.items():
        t=p.combine(hist)
        core={k:v for k,v in t.items() if k.split("_")[-1] in
               ("prefer","paired","methods","M","E","respond","mixture","repairs","allforms","average","follow","either")}
        entry=report[name]={k:p.batch(cluster,v,t if k=="covered" else core,seed=10552026)
                             for k,v in masks.items() if v.any()}
        y=entry["covered"]["levels"]
        print(name,{k:round(y[k]["mean"],2) for k in ("prefer","M","E","paired","methods","respond","allforms")},flush=True)
    st.export(st.RESULTS/"1055"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
