"""Consequences of exchanging only the frozen model's highest or lowest cost pairs."""
import sys,os,itertools
from pathlib import Path
import numpy as np
import report1046 as audit
from report1046 import st,p,data,rank,meter,c,prior,lit,hx
REF={"Replay":"One_Replay","Full":"One_Block"}
def compare(arms):
    comparators=("Easy","Random","Replay","Full","Shown","Wrong","Names","Other")
    pairs=[(a,b) for a in ("Hard","Easy","Random","Shown","Wrong","Names","Other","Full") for b in comparators]
    pairs.extend([("Quarter","RandomQuarter"),("Quarter","Hard"),("Quarter","Random"),("Quarter","Replay"),
                  ("WithinHard","WithinEasy"),("WithinHard","Replay"),("WithinEasy","Replay")])
    seen=set()
    for a,b in pairs:
        if a==b or a not in arms or b not in arms or frozenset((a,b)) in seen:continue
        seen.add(frozenset((a,b)))
        yield a,b
def verify(m,s,arms,src):
    sc,reps=audit.audit(m,s,src)
    originals=sc["details"]["observed"]
    baseline=sc["details"]["exchange"]
    ref={}
    bills={};vals={}
    assert all(a in rank.ARMS or a in REF for a in arms)
    for a in arms:
        alt=a in rank.ARMS
        z=st.check(1047 if alt else 1030,m,s,REF.get(a,a),src)
        assert z["model"]==m and z["seed"]==s and z["arm"]==REF.get(a,a)
        d=z["details"];bill=z["cost"]
        n=originals["collect"]["total"]
        for k in ("targets","original","order","examples","emitted_tokens","collect","offered"):
            assert d[k]==originals[k]==baseline[k]
        if alt:
            chosen=reps["choices"][a]
            assert d["chosen"]==chosen["pairs"] and d["moved"]==2*chosen["n"] and hx(sc["pairs"])==d["score_hash"]
            assert d["eligible"]==len(sc["pairs"]) and d["slots"]==2*d["moved"]
            assert d["mismatched"]==originals["mismatched"]+d["slots"] and sum(d["by_step"])==chosen["n"]
            assert len(d["by_step"])==bill["steps"]
        else:assert all(d[k]==v for k,v in (originals if a=="Replay" else baseline).items())
        assert n==bill["mass"]==bill["n"]==bill["nonzero"] and bill["out"]==originals["emitted_tokens"]
        for k,value in [("cost",bill),("eval_hash",d["eval_hash"]),("version",d["version"]),("inputs",z["inputs"])]:
            assert ref.setdefault(k,value)==value
        bills[a]=dict(**d,cost=bill,seconds=z["seconds"],peak=z["peak"],padded=z["padded"],train=z["prep_train_s"])
        vals[a]=prior.features(z,"One_Block")
    if {"WithinHard","WithinEasy"}<=set(arms):assert bills["WithinHard"]["by_step"]==bills["WithinEasy"]["by_step"]
    for a,b in compare(arms):
        delta={k:x-vals[b][k] for k,x in vals[a].items()}
        delta["X_vs_retry"]=vals[a]["X"]-vals[b]["X_retry"]
        delta["X_vs_filter"]=vals[a]["X"]-vals[b]["F"]
        delta["won"]=vals[a]["X"]*(1-vals[b]["X"]);delta["lost"]=(1-vals[a]["X"])*vals[b]["X"]
        vals[a+"-"+b]=delta
    return vals,dict(fits=bills,measure=reps)
def main(tag,ms,ss,aa):
    models,seeds,arms=[v.split(",") for v in (ms,ss,aa)]
    assert all(len(set(v))==len(v)>0 for v in (models,seeds,arms))
    src={**audit.pins(),**c.pins([Path(__file__),Path(audit.__file__),Path(prior.__file__)])}
    xs=lit.p.benchmark(seeds[0])["dev_eval"]
    clusters=[x["dialogue"] for x in xs]
    assert len(xs)==730 and len(set(clusters))==320
    fits=[];bins={};bills={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        assert [x["key"] for x in xs]==[x["key"] for x in lit.p.benchmark(s)["dev_eval"]]
        obs,info=verify(m,s,arms,src)
        bills[m+"_"+s]=info
        for k,t in obs.items():bins.setdefault(k,[]).append(t)
    report={}
    for name,rows in bins.items():
        y=p.combine(rows)
        core={k:v for k,v in y.items() if k in ("X","C","D","F","E","XCD","X_retry","alignedX")}
        summary=report[name]={q:p.batch(clusters,mask,y if q=="all" else core,seed=10472026)
                     for q,mask in p.masks(xs).items() if q in ("all","novel") and mask.any()}
        print(name,{k:round(summary["all"]["levels"][k]["mean"],2) for k in ("X","C","D","alignedX")},flush=True)
    st.export(st.RESULTS/"1047"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              arms=arms,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])

