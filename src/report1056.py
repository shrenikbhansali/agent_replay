"""Selection and feasible within-request changes at fixed pairwise exposure."""
import sys,os,itertools,sqlite3
from pathlib import Path
from collections import Counter
import numpy as np
import select1056 as w
from report974 import st,p,data
def transform(tab):
    rows=tab["rows"]
    y=np.array([t["grades"] for t in rows],int)
    methods=np.array([t["method"] for t in rows],int)
    old=np.array([t["other"] for t in rows],int)
    loc=np.array([t["locations"] for t in rows],int)
    assert y.shape==methods.shape==old.shape==loc.shape==(733,8)
    assert np.isin(y,[0,1]).all() and np.all(y+old<=1) and np.all(y<=methods)
    assert tab["approved"]==int(y.sum())
    for t in rows:assert all(t[k]==v for k,v in w.identify(t["grades"]).items())
    m=y[:,[1,2,4,7]].sum(1);e=y[:,[0,3,5,6]].sum(1)
    total=y.sum(1);assert np.array_equal(m+e,total)
    signed=m-e;ls=(m==4)&(e!=4);ex=(e==4)&(m!=4);change=ls|ex
    missing=np.where(change,abs(signed),0)
    agree=y[:,[0,1,6,7]].sum(1)
    list_cross=y[:,[2,4]].mean(1);demo_cross=y[:,[3,5]].mean(1)
    assert np.array_equal(signed,y@w.K)
    v=dict(average=total/8,any=(total>0),all=(total==8),
           list_only=ls,example_only=ex,unique=change,fixed=(m<4)&(e<4),
           aligned=agree/4,conflict=(total-agree)/4,agreement_adv=(2*agree-total)/4,
           M=list_cross,E=demo_cross,advantage=list_cross-demo_cross,
           paired=(y[:,2]*y[:,3]+y[:,4]*y[:,5])/2,
           both=(y[:,2]*y[:,3]*y[:,4]*y[:,5]),
           paired_methods=(methods[:,2]*methods[:,3]+methods[:,4]*methods[:,5])/2,
           paired_reconciled=((y[:,2]+old[:,2])*(y[:,3]+old[:,3])+(y[:,4]+old[:,4])*(y[:,5]+old[:,5]))/2,
           M_list=((loc[:,2]==0).astype(float)+(loc[:,4]==1))/2,
           E_list=((loc[:,3]==0).astype(float)+(loc[:,5]==1))/2)
    v["respond"]=v["M_list"]-v["E_list"]
    for j,x in enumerate(w.GRID):v["cell"+"".join(map(str,x))]=y[:,j]
    ratio=dict(agreement=agree,list=m,example=e,signed=signed,removable=change*signed,
               abs_removable=missing,after=signed*(1-change),in_half=4*change,move=missing/2,
               new_fail=missing**2/8,flip_fail=missing)
    assert np.all(4*change<=total)
    return v,ratio,total
def resample(numerators,totals,mask,clusters):
    boot=st.Paired(clusters,mask,seed=10562026)
    denom=totals[:,mask]@boot.group
    D=denom@boot.w.T
    assert np.all(D>0)
    result={}
    for name,y in numerators.items():
        num=y[:,mask]@boot.group
        dist=100*((num@boot.w.T)/D).mean(0)
        point=100*num.sum(1)/denom.sum(1)
        ci=np.quantile(dist,[.025,.975])
        result[name]=dict(mean=st.rounded(point.mean()),pooled=st.rounded(100*num.sum()/denom.sum()),
           by_fit=st.rounded(point),lo=st.rounded(ci[0]),hi=st.rounded(ci[1]),counts=st.rounded(num.sum(1)))
    return dict(levels=result,info=dict(**boot.info,accepted=denom.sum(1).astype(int).tolist()))
def main(tag,ms,ss):
    models,seeds=[x.split(",") for x in (ms,ss)]
    assert len(seeds)==1 and len(models)==len(set(models))
    src=w.c.pins([Path(__file__),Path(w.__file__),w.DOC,Path(w.tri.__file__),w.tri.DOC,
                 Path(w.ask.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"])
    b=w.p.benchmark(seeds[0]);_,meta=w.design(b,b["books"]["1"])
    clusters=[x["dialogue"] for x in b["wave1"]]
    assert len(set(clusters))==320
    cov=np.array([x["covered"] for x in meta],bool)
    masks=dict(all=np.ones(733,bool),covered=cov,uncovered=~cov)
    out=[];nums=[];totals=[];fits=[];bills={}
    for m,s in itertools.product(models,seeds):
        z=st.check(1056,m,s,"Grid",src);t=z["table"]
        assert z["seed"]==s and z["model"]==m and z["design"]["keys"]==w.hx(meta)==t["alignments"]
        v,r,n=transform(t)
        out.append(v);nums.append(r);totals.append(n);fits.append([m,s])
        patterns={}
        for key,mask in masks.items():
            labels=Counter("".join(map(str,y["grades"])) for y,w0 in zip(t["rows"],mask) if w0)
            patterns[key]={format(j,"08b"):labels[format(j,"08b")] for j in range(256)}
            assert sum(patterns[key].values())==mask.sum()
        bills[m+"_"+s]=dict(groups=t["groups"],patterns=patterns,seconds=z["seconds"],peak=z["peak"],
               answers=t["answers"],input_tokens=z["design"]["inputs"],generated=t["tokens"])
    by=p.combine(out);num=p.combine(nums);total=np.stack(totals)
    report={k:p.batch(clusters,v,by,seed=10562026) for k,v in masks.items()}
    ratio={k:resample(num,total,v,clusters) for k,v in masks.items()}
    for name in masks:
        print(name,{k:report[name]["levels"][k]["mean"] for k in ("unique","M","E","paired","list_only","example_only")},
              {k:ratio[name]["levels"][k]["mean"] for k in ("signed","removable","move")})
    st.export(st.RESULTS/"1056"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                      bills=bills,report=report,success=ratio))
if __name__=="__main__":main(*sys.argv[1:])
