"""Audit one-attempt historical edits, pairing all operators and documentation wordings."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import repeat1080 as task
import report1073 as baseline
import report1078 as intro
import report1072 as b
from report1072 import w,p,d,c,st,hx,read
HERE=Path(__file__).resolve()
def audit(obs,stem,practice):
    out=baseline.audit(obs,stem,practice)
    same={}
    for a,z in obs.items():
        info=z["details"]
        assert same.setdefault("source",info["source"])==info["source"]
        if a!="NoDocs":
            assert same.setdefault("physical",info["old_physical"])==info["old_physical"]
            if a!="Unrelated":assert same.setdefault("expanded",info["old_expanded"])==info["old_expanded"]
        if a in ("Replay","All","Half","Any","Pair"):
            assert same.setdefault("active",info["old_active"])==info["old_active"]
    return out
def variants(cold,stem,obs,name):
    out={"Free":cold["panels"][name]["Direct"],"Stem":stem["panels"][name]["Direct"]}
    for a,z in obs.items():out[a]=z["panels"][name]["Direct"]
    return out
def contrasts(arms):
    pairs=[(a,"Replay") for a in arms if a!="Replay"]+[(a,"Stem") for a in arms]
    return pairs+[("Stem","Free")]+[("Split",k) for k in ("Half","Coin","Pair","Unrelated","Flip","NoDocs")]
def main(tag,mm,ss,aa):
    models,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(t and len(set(t))==len(t) for t in (models,seeds,arms))
    assert set(arms)<=set(task.ARMS) and "Replay" in arms
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC,task.old.HERE,task.old.DOC,baseline.HERE,intro.HERE,intro.task.HERE,intro.task.DOC])}
    fixture=d.checked();seq=w.sequences(fixture);xs=fixture["groups"]["test"]
    bills={};practice={};fits=[];bins={}
    for m in models:
        cold=b.load(1072,m,"107201","Cold",src)
        stem,f=intro.origin(m,src)
        practice[m]=b.logstats(seq["practice"],stem["panels"]["practice"]["Direct"])
        for s in seeds:
            fits.append([m,s]);obs={a:b.load(1080,m,s,a,src,task) for a in arms}
            bills[m+"_"+s]=audit(obs,stem,practice[m])
            for n in ("test","word"):
                tables=variants(cold,stem,obs,n)
                pairs=[(a,j) for a,j in contrasts(arms) if a in tables and j in tables]
                result=b.rows(xs,tables,pairs)
                for key,v in result.items():bins.setdefault(n,{}).setdefault(key,[]).append(v)
            print(m,s,practice[m]["all"]["total"],practice[m]["all"]["eligible"],flush=True)
    report={name:b.bootstrap(xs,acc) for name,acc in bins.items()}
    delta=b.bootstrap(xs,{a:[{k:q[k]-t[k] for k in q} for q,t in zip(bins["word"][a],bins["test"][a])]
                 for a in ("Free","Stem","Replay","Split","Half","Split-Replay","Half-Replay") if a in bins["test"]})
    st.export(st.RESULTS/"1080"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
             bills=bills,practice=practice,report=report,word_minus_test=delta))
if __name__=="__main__":main(*sys.argv[1:])

