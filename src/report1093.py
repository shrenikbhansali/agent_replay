"""Audit histories from two collectors and measure inheritance under crossed execution."""
import os,sys,sqlite3,itertools
from collections import Counter
from pathlib import Path
import numpy as np
import inherit1093 as t
import report1078 as intro
from report1078 import b,w,c,d,st,p,read,hx,sha
HERE=Path(__file__).resolve()
def obtain(study,m,s,a,src,worker,base,checks):
    z=b.load(study,m,s,a,src,worker)
    proof=read(c.dest(study,m,s,a)/"checked.json")
    f=c.folder(study,m,s,a,proof["gpu"])
    seal=read(f/"sealed.json")
    assert seal["initial"]==z["initial"] and seal["details"]==z["details"]
    assert seal["bill"]["padded"]==z["padded"]
    info=z["details"];n=info["n"];cost=z["cost"]
    assert cost["mass"]==2*n and cost["n"]==4*n and cost["steps"]==(n+3)//4
    assert {k:base["design"][k] for k in t.PANEL}==info["tests"]
    assert {k:base["info"][k] for k in t.PANEL}==info["prefix"]
    for key in ("initial","padded"):
        assert checks.setdefault(key,z[key])==z[key]
    for key in ("n","objects","approvals","design","physical","targets","hist","tests","prefix","answers"):
        assert checks.setdefault(key,info[key])==info[key]
    for k in ("inp","out","n","steps","mass"):
        assert checks.setdefault("cost_"+k,cost[k])==cost[k]
    receipts=read(f/("executed_"+proof["cpu"]+".json"))
    return z,receipts,seal,dict(gpu=proof["gpu"],cpu=proof["cpu"],seconds=z["seconds"],train=z["train"],
        calls=z["calls"],cost=cost,info=info,steps=seal["steps"],adapter=sha(f/"adapter.safetensors"))
def add(f,seq,tab,receipts):
    y=tab["grades"]
    metrics={name:[] for name in ("opposite","reverse","wrong_channels","same_channels","opposite_channels")}
    for j,t0 in enumerate(seq):
        x,world,k,cur,prev,word=t0
        r=receipts.get(tab["transactions"][j])
        if r:assert (r["operation"],r["client"])==(x["op"],cur)
        valid=bool(y["valid"][j])
        assert bool(r)==valid
        correct=bool(y["success"][j])
        if r:assert (r["sha"]==f["records"][d.intended(*t0)]["sha"])==correct
        swap=(x,1-world,k,cur,prev,word)
        opposite=bool(r and r["sha"]==f["records"][d.intended(*swap)]["sha"])
        assert not (correct and opposite)
        a=dict(opposite=opposite,reverse=0,wrong_channels=0,same_channels=0,opposite_channels=0)
        if x["op"]=="Swatch" and r:
            channels=r["parameters"]["channels"];old=d.unpack(x,world,prev)["channels"]
            reverse=channels==old[::-1]
            same=channels==d.unpack(x,world,cur,k)["channels"]
            other=channels==d.unpack(x,1-world,cur,k)["channels"]
            assert (channels==old)==bool(y["copy"][j])
            assert same==bool(y["object"][j]) and other==(reverse if cur==prev else not reverse and channels==old)
            assert opposite==(other and y["edit"][j])
            a.update(reverse=reverse,wrong_channels=not (same or other),same_channels=same,opposite_channels=other)
        for key,v in a.items():metrics[key].append(int(v))
    return {**tab,"grades":{**y,**metrics}}
def origin(f,seq,m,src):
    base,path=intro.origin(m,src)
    proof=read(c.dest(1078,m,"107801","Stem")/"checked.json")
    records=read(path/("executed_"+proof["cpu"]+".json"))
    return base,{n:add(f,seq[n],base["panels"][n]["Direct"],records) for n in t.PANEL}
def main(tag,mm,ss="107301",sub="Swatch",aa="Left,Right,Blend,Soft"):
    models,seeds,arms=[a.split(",") for a in (mm,ss,aa)]
    assert all(len(v)==len(set(v))>0 for v in (models,seeds,arms))
    assert set(arms)<=set(t.STYLES) and {"Left","Right"}<=set(arms)
    f,records,counts,meta,src=t.paired.obtain()
    src.update(c.pins([HERE,t.HERE,t.DOC,intro.HERE,t.old.HERE,t.old.DOC]))
    xs=f["groups"]["test"];seq=w.sequences(f,t.PANEL)
    pairs=[("Left","Right")]+[(a,"Stock") for a in arms]+[(a,j) for a in ("Blend","Soft") if a in arms for j in ("Left","Right")]
    if "Soft" in arms and "Blend" in arms:pairs.append(("Soft","Blend"))
    bins={};audits={};fits=[]
    for m in models:
        base,cold=origin(f,seq,m,src)
        for s in seeds:
            label=m+"_"+s;fits.append([m,s])
            tables={n:{"Stock":cold[n]} for n in seq}
            common={};info={};data=t.select(records,sub,s);choices=t.choices(data)
            for a in arms:
                k=sub+"_"+a
                z,receipts,seal,u=obtain(1093,m,s,k,src,t,base,common)
                assert seal["sig"]["pair"]==counts
                assert seal["sig"]["model"]==m and seal["sig"]["seed"]==s and seal["sig"]["arm"]==k
                assert common["n"]==len(data)
                hist=z["details"]
                assert hist["selected"]==hx(data) and hist["approvals"]==hx([r["traces"] for r in data])
                mass=[t.fraction(r,a,choices) for r in data]
                assert hist["credit"]==hx(mass) and hist["conversions"]==sum(mass)
                assert hist["changed"]==sum(r["choice"][0]!=r["choice"][1] for r in data)
                assert z["cost"]["nonzero"]==2*len(data)+2*sum(x==.5 for x in mass)
                for n in seq:tables[n][a]=add(f,seq[n],z["panels"][n]["Direct"],receipts)
                info[a]=u
            audits[label]=dict(fixed=common,arms=info)
            for n in seq:
                vals=b.rows(xs,tables[n],pairs)
                for a in ("Blend","Soft"):
                    if a in arms:
                        vals[a+"-Mean"]={k:v-(vals["Left"][k]+vals["Right"][k])/2 for k,v in vals[a].items()}
                for k,v in vals.items():bins.setdefault(n,{}).setdefault(k,[]).append(v)
            print(m,s,common["n"],hist["changed"],flush=True)
    report={n:b.bootstrap(xs,dct) for n,dct in bins.items()}
    st.export(st.RESULTS/"1093"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
        fits=fits,subset=sub,arms=arms,counts=counts,audits=audits,report=report))
if __name__=="__main__":main(*sys.argv[1:])
