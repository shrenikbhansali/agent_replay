"""Paired analysis of learning from consecutive verified edits, plus locked 975 endpoints."""
from pathlib import Path
import os,sys,itertools
import numpy as np
import report972 as ref
from report972 import st,p,f
from report974 import BASE

def study(a):
    if a.startswith(("Auto_","Human_")):return 975
    if a in BASE or a.startswith("U_"):return 972
    return 985
def comparisons(arms):
    pairs=[]
    for a in arms:
        if a.endswith("_Conflict"):
            stem=a.rsplit("_",1)[0]
            pairs+=[(a,stem+"_"+q) for q in ["Agreement","Independent","Tenth","Quarter"]]
        if study(a)==985:
            pairs.extend((a,q) for q in ["B","NoPrior","Auto_Agreement","Auto_Conflict"])
            if a.startswith("Tail_"):
                pairs.extend((a,q+a[4:]) for q in ["Full","Examples","Hidden","Visible"])
            if a.startswith("Full_"):pairs.append((a,"Examples"+a[4:]))
            if a.startswith("Hidden_"):pairs.append((a,"Visible"+a[6:]))
            if a.startswith("Tail_") and not a.endswith(("Agreement","Conflict")):pairs.append((a,"Tail_Agreement"))
    return [(a,b) for a,b in dict.fromkeys(pairs) if a!=b and a in arms and b in arms]

def confirm(z):
    sigs={};pool=None;common=None;billing={}
    for a,r in z.items():
        if study(a)!=985:continue
        q=r["details"];kind=a.split("_")[0]
        sc=(q["collect"],q["census"],q["dictionary"],q["eval_hash"])
        if pool is None:pool=sc
        assert pool==sc and q["census"]["accepted"]==q["collect"]["accepted"]
        if kind not in ("Hidden","Visible"):
            link=(q["links"],q["targets"],q["n_links"])
            if common is None:common=link
            assert common==link
        num=q["n_links"];c=r["cost"]
        assert c["mass"]==num and c["steps"]==(num+3)//4 and c["n"]==num*(2 if a=="NoPrior" else 4)
        if a!="NoPrior":
            assert c["inp"]==2*q["twice_input"] and c["out"]==2*q["twice_output"]
            assert c["nonzero"]==num*(2 if a.endswith(("_Agreement","_Conflict")) else 4)
        sig=(q["common"],q["links"],q["targets"],r["padded"],q["n_links"],c["inp"],c["out"])
        assert sigs.setdefault(kind,sig)==sig
        billing[a]=dict(**c,seconds=r["seconds"],prep_train_s=r["prep_train_s"],padded=r["padded"],
                        counts=q["census"],by_service=q["by_service"],links=q["links"],tokens=q["common"])
    return billing

def sub(x,y):
    return {k:{q:v-y[k][q] for q,v in row.items()} for k,row in x.items()}

def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in [ms,ss,aa]]
    assert all(len(x)==len(set(x)) for x in [models,seeds,arms])
    inputs=[Path(__file__),Path(ref.__file__),Path(st.__file__),Path(p.__file__),st.ROOT/"src/report974.py",
           st.ROOT/"notes/985_pre.md",f.MANIFEST]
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
    st.export(st.RESULTS/"985"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
              cost=cost,report=report))
if __name__=="__main__":main(*sys.argv[1:])
