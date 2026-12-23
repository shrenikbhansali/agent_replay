"""Paired MultiWOZ transfer. Bootstrap independent dialogues, retain all eight decisions."""
import os,sys
from pathlib import Path
import numpy as np
import roles981 as r
import cxstats as st
import cxpanel as p
from report974 import contrasts

def features(z,meta):
    assert z["items"]==[x["key"] for x in meta] and z["views"]==list(r.VIEWS)
    y=np.array(z["matrix"],float)
    natural=z["panel"]=="Natural"
    assert np.isin(y,[0,1]).all() and y.shape==(len(meta),2,3,1 if natural else 4,len(z["metrics"]))
    v={}
    for j,name in enumerate(z["metrics"]):
        for i,view in enumerate(r.VIEWS):
            a=y[:,:,i,:,j]
            m=a.min(axis=-1)
            prefix=view+"/"+name
            v[prefix]=m.mean(axis=1)
            if name in ("exact","reconciled","roles","fixed_roles"):
                v[prefix+"8"]=m.min(axis=1)
                v[prefix+"0"]=m[:,0];v[prefix+"1"]=m[:,1]
                v[prefix+"_first"]=a[:,:,0].mean(axis=1)
                if not natural:
                    v[prefix+"_swap"]=a[:,:,2].mean(axis=1)
                    v[prefix+"_pair"]=a[:,:,[0,2]].min(axis=-1).mean(axis=1)
                    v[prefix+"_ordered"]=a[:,:,[0,3]].min(axis=-1).mean(axis=1)
                    v[prefix+"_world0"]=a[:,:,:2].min(axis=-1).mean(axis=1)
                    v[prefix+"_world1"]=a[:,:,2:].min(axis=-1).mean(axis=1)
            v[prefix+"_mean"]=a.mean(axis=(1,2))
            if name in ("exact","roles"):
                assert m.sum()==z["totals"]["all" if name=="exact" else name][i]
    for b in ("C","F"):
        for k in list(v):
            if k.startswith("X/"):
                q=k[1:]
                v["X-"+b+q]=v[k]-v[b+q]
    if not natural:
        for name in ("exact","roles","reconciled","fixed_roles"):
            assert not v["F/"+name].any()
    return v

def extra(arms):
    pairs=contrasts(arms)
    for a,b in [("B","Cold"),("U_Human","U_Fresh"),("Cross","Solo"),("Once","OnceMatch"),("Cross","Match")]:
        if a in arms and b in arms and (a,b) not in pairs:pairs.append((a,b))
    for a in arms:
        if a.endswith("_Cross"):
            for b in (a[:-5]+"Match",a[:-5]+"Solo","Auto_Conflict","Auto_Agreement","B","Cold"):
                if b in arms:pairs.append((a,b))
        if a in ("Auto_Conflict","Auto_Agreement") and "Cold" in arms:pairs.append((a,"Cold"))
    return list(dict.fromkeys(pairs))
def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement",panels="A"):
    models,seeds,arms,sets=[q.split(",") for q in (ms,ss,aa,panels)]
    assert all(len(set(q))==len(q) and len(q)>0 for q in (models,seeds,arms,sets))
    assert sets==["Natural"] or set(sets)<=set(("A","B"))
    files=[Path(__file__),r.MANIFEST,Path(st.__file__),Path(p.__file__),st.ROOT/"src/report974.py"]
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
                    z=st.check(981,m,"94301" if a=="Cold" else s,k+"_"+a,src)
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
    st.export(st.RESULTS/"981"/(tag+".json"),dict(pins=src,fits=fit,arms=arms,panels=sets,report=result,cost=cost,
            job=os.environ["SLURM_JOB_ID"]))
if __name__=="__main__":main(*sys.argv[1:])
