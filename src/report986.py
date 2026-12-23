"""Paired MultiWOZ transfer. Bootstrap independent dialogues, retain all eight decisions."""
import os,sys
from pathlib import Path
import numpy as np
import roles981 as r
import cxstats as st
import cxpanel as p
from report974 import contrasts

from report981 import features,extra as base
from report985 import comparisons,study

def extra(arms):
    pairs=base(arms)+comparisons(arms)
    for a in arms:
        if study(a)==985 and 'Cold' in arms:pairs.append((a,'Cold'))
    return list(dict.fromkeys(pairs))
def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement",panels="A"):
    models,seeds,arms,sets=[q.split(",") for q in (ms,ss,aa,panels)]
    assert all(len(set(q))==len(q) and len(q)>0 for q in (models,seeds,arms,sets))
    assert sets==["Natural"] or set(sets)<=set(("A","B"))
    files=[Path(__file__),st.ROOT/"src/report981.py",st.ROOT/"src/report985.py",st.ROOT/"notes/986_pre.md",r.MANIFEST,Path(st.__file__),Path(p.__file__),st.ROOT/"src/report974.py"]
    src={**r.inputs(),**{str(t.relative_to(st.ROOT)):st.sha(t) for t in files}}
    rows={k:r.checked(k)[0] for k in sets}
    full=[x for k in sets for x in rows[k]]
    groups=[x["dialogue"] for x in full]
    assert len(set(groups))==len(full)
    service=np.array([x["service"] for x in full])
    bins={};fit=[];cost={};ids={}
    for m in models:
        for s in seeds:
            fit.append([m,s]);obs={}
            for a in arms:
                panels=[]
                for k in sets:
                    z=st.check(986 if study(a)==985 else 981,m,"94301" if a=="Cold" else s,k+"_"+a,src)
                    assert ids.setdefault((m,k),z["ids"])==z["ids"]
                    panels.append(features(z,rows[k]))
                    cost["_".join([m,s,k,a])]={key:z[key] for key in ("seconds","inputs","outputs","stopped","queries")}
                obs[a]={q:np.concatenate([t[q] for t in panels]) for q in panels[0]}
                bins.setdefault(a,[]).append(obs[a])
            for a,b in extra(arms):
                y={k:t-obs[b][k] for k,t in obs[a].items()}
                bins.setdefault(a+"-"+b,[]).append(y)
    result={}
    focus=["X/exact","C/exact","X-C/exact","X/reconciled","X/exact_first","X/exact8","X/exact0","X/exact1",
           "X/foreign_mean","X/valid_mean","C/exact_mean","F/exact_mean","X/exact_mean","X-F/exact_mean"]
    if sets!=["Natural"]:focus+=["X/roles","C/roles","X/fixed_roles","X/exact_ordered","X/exact_world0","X/exact_world1"]
    for key,z in bins.items():
        t=p.combine(z)
        compact={k:t[k] for k in focus}
        q=result[key]={"all":p.batch(groups,np.ones(len(groups),bool),t,seed=9812026)}
        for svc in sorted(set(service)):q[svc]=p.batch(groups,service==svc,compact,seed=9812026)
        print(key,{k:round(q["all"]["levels"][k]["mean"],2) for k in focus if k in
             ("X/exact","C/exact","X/exact_first","X/roles","C/roles","X/exact_mean","X/reconciled","F/exact_mean")},flush=True)
    st.export(st.RESULTS/"986"/(tag+".json"),dict(pins=src,fits=fit,arms=arms,panels=sets,report=result,cost=cost,
            job=os.environ["SLURM_JOB_ID"]))
if __name__=="__main__":main(*sys.argv[1:])
