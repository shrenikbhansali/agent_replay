"""Matched display intervention in the previous-action assay."""
import os,sys
from pathlib import Path
import numpy as np
import report972 as ref
import report974 as pair
from report972 import p,st,f

def main(tag,ms,ss,aa):
    models,seeds,arms=(q.split(",") for q in (ms,ss,aa))
    assert all(len(y)==len(set(y)) for y in (models,seeds,arms))
    src={str(q.relative_to(st.ROOT)):st.sha(q) for q in
         [Path(__file__),Path(ref.__file__),Path(pair.__file__),Path(p.__file__),Path(st.__file__),f.MANIFEST]}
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
                study=972 if a in pair.BASE or a.startswith("U_") else 975
                z=st.check(study,m,"94301" if a=="Cold" else s,a,src)
                if ids is not None:assert ids==z["ids"]
                ids=z["ids"]
                scores[a]=ref.features(z)
                bins.setdefault(a,[]).append(scores[a])
            for a,b in pair.contrasts(arms):
                y={q:{k:v-scores[b][q][k] for k,v in cols.items()} for q,cols in scores[a].items()}
                bins.setdefault(a+"-"+b,[]).append(y)
    reports={}
    for key,t in bins.items():
        reports[key]={}
        for q in ("all","recorded","alternate","joint"):
            result=ref.tabulate([z[q] for z in t],original if q=="all" else paired)
            reports[key][q]=result
            if q in ("all","joint"):
                print(key,q,{v:round(result["all"]["levels"][v+"/exact"]["mean"],2) for v in f.VIEWS},flush=True)
    st.export(st.RESULTS/"975"/(tag+".json"),dict(pins=src,fits=fits,arms=arms,job=os.environ["SLURM_JOB_ID"],report=reports))
if __name__=="__main__":main(*sys.argv[1:])
