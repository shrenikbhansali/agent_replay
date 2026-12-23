"""Parity replay with identical per-request two-way margins."""
from pathlib import Path
import os,sys,itertools
import numpy as np
import report972 as ref
from report972 import st,p,f
from report974 import BASE

import report985 as old
from parity1023 import RULES
def study(a):
    if a in RULES:return 1023
    if a.startswith(("Auto_","Human_")):return 975
    if a in BASE or a.startswith("U_"):return 972
    return 985
def comparisons(arms):
    pairs=old.comparisons([a for a in arms if study(a)!=1023])
    for a in RULES:
        pairs.extend((a,q) for q in ["B","Tail_Conflict","Tail_Agreement","Full_Conflict","Full_Agreement"])
    for a in ("TailConflict","FullConflict","NeedConflict","OtherConflict"):
        pairs.extend((a,q) for q in ["Independent","Always","Never"])
    pairs.extend([("TailConflict","FullConflict"),("Always","Never"),("NeedConflict","OtherConflict"),
                  ("NeedConflict","TailConflict"),("OtherConflict","TailConflict"),("Independent","Never")])
    return [(a,b) for a,b in dict.fromkeys(pairs) if a!=b and a in arms and b in arms]

def confirm(z):
    billing=old.confirm({a:r for a,r in z.items() if study(a)==985})
    sig=None;subset=None
    for a,r in z.items():
        if study(a) not in (985,1023):continue
        d=r["details"]
        sc=[d[k] for k in ("collect","census","dictionary","eval_hash","links","n_links","targets")]
        if subset is None:subset=sc
        assert subset==sc
        if study(a)==985:continue
        n=d["n_links"];c=r["cost"]
        assert c["mass"]==n and c["steps"]==(n+3)//4 and c["n"]==8*n
        assert c["nonzero"]==n*(8 if a=="Independent" else 4)
        dat=[d["common"],d["need"],d["n_need"],c["inp"],c["out"],r["padded"]]
        if sig is None:sig=dat
        assert sig==dat
        billing[a]=dict(**c,seconds=r["seconds"],prep_train_s=r["prep_train_s"],padded=r["padded"],
                        counts=d["census"],by_service=d["by_service"],links=d["links"],tokens=d["common"],
                        need=d["n_need"],allocation=d["allocation"])
    return billing

def sub(x,y):
    return {k:{q:v-y[k][q] for q,v in row.items()} for k,row in x.items()}

def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in [ms,ss,aa]]
    assert all(len(x)==len(set(x)) for x in [models,seeds,arms])
    inputs=[Path(__file__),Path(ref.__file__),Path(st.__file__),Path(p.__file__),st.ROOT/"src/report974.py",
           st.ROOT/"notes/985_pre.md",f.MANIFEST,st.ROOT/"notes/1023_pre.md",
           st.ROOT/"src/parity1023.py",Path(old.__file__)]
    src={str(q.relative_to(st.ROOT)):st.sha(q) for q in inputs}
    meta=f.read(f.MANIFEST)
    assert f.pins()==meta["pins"]
    src.update(meta["pins"])
    original=meta["content"]["events"]
    paired=[original[q["index"]] for q in meta["content"]["selected"]]
    assert len(paired)==len({x["dialogue"] for x in paired})==100
    bins={};fits=[];cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs={a:st.check(study(a),m,"94301" if a=="Cold" else s,a,src) for a in arms}
        assert len({z["ids"] for z in obs.values()})==1
        cost[m+"_"+s]=confirm(obs)
        scores={a:ref.features(z) for a,z in obs.items()}
        for a,b in comparisons(arms):scores[a+"-"+b]=sub(scores[a],scores[b])
        for q in ("Full","Examples","Auto","Hidden","Visible"):
            a="Tail_Conflict-Tail_Agreement"
            b=q+"_Conflict-"+q+"_Agreement"
            if a in scores and b in scores:scores["interaction_Tail-"+q]=sub(scores[a],scores[b])
        for k,v in scores.items():bins.setdefault(k,[]).append(v)
    report={}
    for lab,t in bins.items():
        out=report[lab]={}
        for q in ("all","joint","recorded","alternate"):
            panel=original if q=="all" else paired
            data=[v[q] for v in t]
            if q in ("all","joint"):
                result=out[q]=ref.tabulate(data,panel)
                print(lab,q,{v:round(result["all"]["levels"][v+"/exact"]["mean"],2) for v in f.VIEWS},flush=True)
            else:
                vals=p.combine(data)
                out[q]=dict(all=p.batch([x["dialogue"] for x in panel],np.ones(len(panel),bool),
                         {k:v for k,v in vals.items() if k.split("/")[-1] in ("exact","slot","reconciled")},seed=9722026))
    st.export(st.RESULTS/"1023"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
              cost=cost,report=report))
if __name__=="__main__":main(*sys.argv[1:])
