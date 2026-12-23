"""Credit changes on GetMap. All effects pair the same region pairs and fixed histories."""
import os,sys,itertools,sqlite3
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import prior1067 as task
import report1066 as b
from report1066 import c,p,st,d,hx,sha
def audit(prior,tables,m,s,gate):
    field,_=task.split(gate+"_T")
    z=prior["panels"]["practice"]
    ev={k:b.evidence(z,k) for k in ("exact","weak")}
    truth=ev[field];n=truth["approved"]
    e=truth["match_only"]
    keys=truth["by_cell"];x0=keys[1]+keys[2]
    ref=tables["T"];meta=ref["details"];same={};bill=dict(stats=ev)
    for a,y in tables.items():
        j=y["details"];cost=y["cost"]
        assert (y["model"],y["seed"],y["arm"])==(m,s,gate+"_"+a)
        for k in ("table","counts","evaluations","requests","approved","eligible","positions","answers","physical"):
            assert j[k]==meta[k]
        for name,info in ev.items():
            assert j["table"][name]==info["bits"] and j["counts"][name]==info["approved"]
        assert j["evaluations"]=={k:prior["design"][k] for k in task.PANEL}
        assert j["requests"]==truth["questions"] and j["approved"]==n and j["eligible"]==e
        for k in ("steps","inp","out","n"):assert cost[k]==ref["cost"][k]
        assert abs(cost["mass"]-n)<1e-8 and cost["n"]==2*n and y["padded"]==ref["padded"]
        salt=a[-1] if a in ("HalfB","HalfC") else "A"
        assert same.setdefault(salt,j["schedule"])==j["schedule"]
        selected=(e//2 if a.startswith("Half") else e if a in ("Switch","Within") else min(e,int(a[1:])) if a.startswith("N") else 0)
        assert j["selected"]==selected
        r=[F(t) for t in j["cells"]]
        assert sum(r)==n and min(r)>=0
        for i in range(2):
            assert r[2*i]+r[2*i+1]==keys[2*i]+keys[2*i+1]
            if a!="Uniform":assert r[i]+r[i+2]==keys[i]+keys[i+2]
        if a!="Uniform":assert j["tokens"]==meta["tokens"]
        assert abs(j["cross"]-float((r[1]+r[2])/n))<1e-8
        if a=="I":assert abs(j["cross"]-truth["independent"])<1e-8
        elif a=="Uniform":assert abs(j["cross"]-0.5)<1e-8
        else:
            num=selected if a=="Within" else 2*selected
            assert F(j["exposure"])==F(j["failed"])==num and r[1]+r[2]==num+x0
            if a!="Within":
                assert j["hist"]=={"0":n,"1":n} and cost["nonzero"]==j["distinct"]==n
            else:assert cost["nonzero"]==j["distinct"]==n+2*e
        bill[a]={k:y[k] for k in ("details","cost","train","seconds","peak","calls","padded")}
    return bill
def main(tag,gate,mm,ss,aa):
    models,seeds,arms=[x.split(",") for x in (mm,ss,aa)]
    assert all(t and len(t)==len(set(t)) for t in (models,seeds,arms))
    assert set(arms)<=set(task.ARMS) and "T" in arms
    groups,ref=d.checked()
    src={**b.pins(),**c.pins([Path(__file__),task.HERE,task.DOC])}
    bills={};fits=[];bins={}
    pairs=[(a,"T") for a in arms if a!="T"]+[(a,"Start") for a in arms]
    pairs+=[(a,y) for a,y in (("Half","I"),("Half","Switch"),("Half","Uniform"),("Within","Half")) if a in arms and y in arms]
    for m,s in itertools.product(models,seeds):
        prior=b.load(1066,m,s,"Matched",src)
        tables={a:b.load(1067,m,s,gate+"_"+a,src) for a in arms}
        fits.append([m,s]);bills[m+"_"+s]=audit(prior,tables,m,s,gate)
        b.evaluate(dict(Start=prior,**tables),bins,pairs)
        print(m,s,gate,arms,flush=True)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1067"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
           gate=gate,arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
