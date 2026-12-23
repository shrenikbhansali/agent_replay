"""Factorial token assignment in the previous-action assay."""
import os,sys
from pathlib import Path
import numpy as np
import report972 as ref
import report982 as pair
from report972 import p,st,f

def main(tag,ms,ss,aa):
    models,seeds,arms=(q.split(",") for q in (ms,ss,aa))
    assert all(len(y)==len(set(y)) for y in (models,seeds,arms))
    assert {"none","MKR"}<=set(arms) and set(arms)<=set(pair.CELLS+pair.RANDOM)
    src={str(q.relative_to(st.ROOT)):st.sha(q) for q in
         [Path(__file__),Path(ref.__file__),Path(pair.__file__),Path(p.__file__),Path(st.__file__),f.MANIFEST,st.ROOT/"notes/983_pre.md"]}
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
                label={"none":"Auto_Agreement","MKR":"Auto_Conflict"}.get(a)
                z=st.check(975 if label else 983,m,s,label or a,src)
                if ids is not None:assert ids==z["ids"]
                ids=z["ids"]
                scores[a]=ref.features(z)
                bins.setdefault(a,[]).append(scores[a])
            delta={}
            for key in scores["none"]:
                names=list(scores["none"][key])
                mat={a:np.stack([scores[a][key][n] for n in names]) for a in arms}
                for lab,vals in pair.decompose(mat).items():
                    delta.setdefault(lab,{})[key]=dict(zip(names,vals,strict=True))
            for lab,y in delta.items():bins.setdefault(lab,[]).append(y)
    reports={}
    for key,t in bins.items():
        reports[key]={}
        for q in ("all","recorded","alternate","joint"):
            result=ref.tabulate([z[q] for z in t],original if q=="all" else paired)
            reports[key][q]=result
            if q in ("all","joint"):
                print(key,q,{v:round(result["all"]["levels"][v+"/exact"]["mean"],2) for v in f.VIEWS},flush=True)
    st.export(st.RESULTS/"983"/(tag+".json"),dict(pins=src,fits=fits,arms=arms,job=os.environ["SLURM_JOB_ID"],report=reports))
if __name__=="__main__":main(*sys.argv[1:])
