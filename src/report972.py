"""Paired old-state dependence analysis. One sample per matched pair, or cluster recorded follow-ups."""
import os,sys
from pathlib import Path
import numpy as np
import cxstats as st
import cxpanel as p
import follow972 as f
GRADES=["exact","reconciled","method","slot","aligned_slot","present","carry","edited","old_method","values"]
CONTRAST=[("E0","F"),("E1","F"),("X","F"),("C","F"),("C","E0"),("X","E0"),("E1","E0"),("L","C"),("L","E0")]

def features(z):
    features={}
    for group,rows in z["rows"].items():
        columns=features[group]={}
        for v in f.VIEWS:
            for k,t in z["scores"][group][v].items():
                if k not in GRADES:continue
                a=np.array([r[v][k] for r in rows],float)
                assert a.sum()==t and len(rows)==z["n"][group] and np.isin(a,[0,1]).all()
                columns[v+"/"+k]=a
        for a,b in CONTRAST:
            for k in ("exact","reconciled","method","slot","carry","edited"):
                if a+"/"+k in columns:columns[a+"-"+b+"/"+k]=columns[a+"/"+k]-columns[b+"/"+k]
    for v in f.VIEWS:
        for grade in ("exact","slot","aligned_slot","reconciled"):
            key=v+"/"+grade
            assert np.all(features["recorded"][key]*features["alternate"][key]==features["joint"][key])
    assert features["joint"]["F/exact"].sum()==features["joint"]["F/slot"].sum()==0
    return features

def tabulate(q,meta):
    variables=p.combine(q)
    cluster=[z["dialogue"] for z in meta]
    services=[z["service"] for z in meta]
    same=np.asarray([z["same"] for z in meta],bool)
    assert same.any() and not same.all()
    focus={k:v for k,v in variables.items() if k.split("/")[-1] in ("exact","reconciled","slot","edited","carry")}
    return dict(all=p.batch(cluster,np.ones(len(cluster),bool),variables,seed=9722026),
               same=p.batch(cluster,same,focus,seed=9722026),different=p.batch(cluster,~same,focus,seed=9722026),
               domains=p.bygroup(services,focus))

def main(tag,ms,ss,aa):
    models=ms.split(",");seeds=ss.split(",");arms=aa.split(",")
    assert all(len(a)==len(set(a)) for a in [models,seeds,arms])
    src={str(q.relative_to(st.ROOT)):st.sha(q) for q in [Path(__file__),Path(st.__file__),Path(p.__file__),f.MANIFEST]}
    meta=f.read(f.MANIFEST)
    assert f.pins()==meta["pins"]
    src.update(meta["pins"])
    original=meta["content"]["events"]
    paired=[original[q["index"]] for q in meta["content"]["selected"]]
    assert len(paired)==len({x["dialogue"] for x in paired})==100
    bins={};fits=[]
    for m in models:
        for s in seeds:
            fits.append((m,s))
            scores={};ids=None
            for a in arms:
                z=st.check(972,m,"94301" if a=="Cold" else s,a,src)
                if ids is not None:assert ids==z["ids"]
                ids=z["ids"]
                scores[a]=features(z)
                bins.setdefault(a,[]).append(scores[a])
            comparisons=[("U","B"),("B","Cold"),("U_Human","U_Fresh"),("U_Human","U"),("U_Fresh","U"),("U_Tag","U")]
            for a in arms:
                if a.endswith("_Human") and (a,a.replace("_Human","_Fresh")) not in comparisons:
                    comparisons.append((a,a.replace("_Human","_Fresh")))
            for a,b in comparisons:
                if a in arms and b in arms:
                    y={q:{k:v-scores[b][q][k] for k,v in cols.items()} for q,cols in scores[a].items()}
                    bins.setdefault(a+"-"+b,[]).append(y)
    reports={}
    for key,t in bins.items():
        reports[key]={}
        for q in ("all","recorded","alternate","joint"):
            result=tabulate([z[q] for z in t],original if q=="all" else paired)
            reports[key][q]=result
            if q in ("all","joint"):
                print(key,q,{v:round(result["all"]["levels"][v+"/exact"]["mean"],2) for v in f.VIEWS},flush=True)
    st.export(st.RESULTS/"972"/(tag+".json"),dict(pins=src,fits=fits,arms=arms,job=os.environ["SLURM_JOB_ID"],report=reports))
if __name__=="__main__":main(*sys.argv[1:])
