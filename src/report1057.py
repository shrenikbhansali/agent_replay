"""Matched changes to real approvals under a switched client request."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import reassign1057 as w
import report1055 as prev
from report1055 import st,p,data
def truth(table,meta,panel):
    states=[];eligible=[];k=0
    for g,x in zip(table["rows"],meta,strict=True):
        a=w.w.identify(g["grades"])
        s=a["sign"] if x["covered"] else 0
        if s:eligible.append(s);k+=a["missing"]
        states.append(s)
    return dict(eligible=len(eligible),predicted=int(np.sign(sum(eligible))),
          list_count=eligible.count(1),example_count=eligible.count(-1),panel=panel,
          admitted=table["approved"] if panel=="All" else len(eligible)*4),k
def check(cache,z,rule,expected,failed,meta):
    j=z["details"];bill=z["cost"];n=expected["admitted"];k=expected["eligible"]
    assert all(j[key]==v for key,v in expected.items())
    for key in ("panel","requests","admitted","coverage","table","eligible","list_count","example_count","k",
              "predicted","order","answers","inputs","initial","pairwise","weighted_in","weighted_out","evaluation"):
        assert cache.setdefault(key,j[key])==j[key]
    assert j["evaluation"]["parts"]==w.hx(meta)
    assert (bill["steps"],bill["n"],bill["mass"])==((j["requests"]+3)//4,2*n,n)
    assert bill["nonzero"]==j["positive"]
    assert sum(j["histogram"].values())==bill["n"]
    for name in ("inp","out"):assert cache.setdefault("bill_"+name,bill[name])==bill[name]
    assert cache.setdefault("padded",z["padded"])==z["padded"]
    if rule in ("Recorded","Exchange","Split"):
        assert j["positive"]==n and j["histogram"].get("0")==n
        if j["panel"]=="Only":assert j["unique"]==n
    if rule in ("Low","High"):
        assert j["positive"]==n+4*k and cache.setdefault("smooth_hist",j["histogram"])==j["histogram"]
        assert cache.setdefault("smooth_unique",j["unique"])==j["unique"]
    if rule not in ("Equal","Split"):
        t={"Recorded":0,"Exchange":1,"Low":.25,"Half":.5,"High":.75}[rule]
        assert j["moved"]==4*k*t
        assert j["parity"]==j["initial"]-8*t*(j["list_count"]-j["example_count"])
        assert j["new_weight"]==(k*4 if j["panel"]=="Only" else failed)*t
    if rule=="Equal":assert j["moved"]==failed/2
    return dict(**j,cost=bill,padded=z["padded"],seconds=z["seconds"],train=z["prep_train_s"],peak=z["peak"])
def contrasts(vals,direction):
    for v in vals.values():
        for form in ("","swap_","early_"):
            v[form+"oriented"]=v[form+"prefer"]*direction
            v[form+"oriented_target"]=v[form+"target"]*direction
    for a,b in [("Recorded","Exchange"),("Half","Recorded"),("Half","Exchange"),("Equal","Recorded"),
                ("Low","High"),("Split","Recorded"),("Split","Exchange"),("Half","Split"),("Equal","Half"),
                ("Half","Low"),("Half","High"),("Low","Recorded"),("High","Exchange")]:
        if a in vals and b in vals:vals[a+"-"+b]={k:u-vals[b][k] for k,u in vals[a].items()}
    return vals
def main(tag,panel,mm,ss,aa):
    models,seeds,rules=[q.split(",") for q in (mm,ss,aa)]
    assert all(len(set(t))==len(t) and t for t in (models,seeds,rules)) and len(seeds)==1
    src=w.c.pins([Path(__file__),Path(w.__file__),w.DOC,Path(w.ask.__file__),w.ask.DOC,Path(w.w.__file__),
            w.w.DOC,Path(prev.__file__),Path(prev.base.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
    b=w.p.benchmark(seeds[0]);xs=b["dev_eval"];_,meta=w.ask.render(b)
    _,earlier=w.w.design(b,b["books"]["1"])
    masks={k:np.asarray([u[k] for u in meta],bool) for k in ("covered","shown","both")}
    masks.update(all=np.ones(730,bool),uncovered=~masks["covered"])
    fits=[];bills={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);cache={};labels={};bill=bills[m+"_"+s]={}
        grid=st.check(1056,m,s,"Grid",src)["table"]
        assert grid["alignments"]==w.hx(earlier)
        expected,failed=truth(grid,earlier,panel)
        for rule in rules:
            a=panel+"_"+rule
            assert w.split(a)==(panel,rule)
            z=st.check(1057,m,s,a,src)
            assert (z["model"],z["seed"],z["arm"])==(m,s,a)
            bill[rule]=check(cache,z,rule,expected,failed,meta)
            assert z["details"]["table"]==w.hx(grid)
            labels[rule]=prev.features(z["grades"])
        for key,t in contrasts(labels,expected["predicted"]).items():bins.setdefault(key,[]).append(t)
    clusters=[x["dialogue"] for x in xs]
    assert len(clusters)==730 and len(set(clusters))==320
    report={}
    for name,hist in bins.items():
        t=p.combine(hist)
        core={k:v for k,v in t.items() if k.split("_")[-1] in
               ("prefer","paired","methods","M","E","respond","mixture","repairs","allforms","average","follow","either","oriented")}
        entry=report[name]={k:p.batch(clusters,v,t if k=="covered" else core,seed=10572026)
                             for k,v in masks.items() if v.any()}
        y=entry["covered"]["levels"]
        print(name,{k:round(y[k]["mean"],2) for k in ("prefer","oriented","M","E","paired","methods","respond","allforms")},flush=True)
    st.export(st.RESULTS/"1057"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              panel=panel,rules=rules,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
