"""971 paired analysis on the 24 development databases only."""
import os,sys
from pathlib import Path
import numpy as np
import db971 as d
import cxstats as st
import cxpanel as p
KEYS=("exact","executed","wrong","silent","stale","historical","invalid","detected","text")
PAIRS=[("RE","R0"),("NE","N0"),("RE","NE"),("RE","H2"),("NE","H2"),("R0","N0"),
       ("RC","RE"),("NC","NE"),("RC","R0"),("NC","N0"),("REretry","RE"),("NEretry","NE"),
       ("REretry","R0"),("NEretry","N0"),("Rcompile2","RE"),("Ncompile2","NE"),
       ("Rcompile2","H2"),("Ncompile2","H2"),("Rcompile2","RC"),("Ncompile2","NC"),
       ("H2","H0"),("R0","H0"),("N0","H0")]
FOCUS=("H0","H2","NE","N0","RE","R0","RC","NC","Rcompile2","Ncompile2","REretry","NEretry",
       "RE-R0","NE-N0","RE-NE","RE-H2","NE-H2","RC-RE","NC-NE","RC-R0","NC-N0","Rcompile2-RE","REretry-R0",
       "NEretry-N0","R0-N0","Rcompile2-H2","Ncompile2-H2","H2-H0","interaction")
def metrics(z,xs):
    assert z["keys"]==[x["key"] for x in xs]
    scores={}
    for name in z["summary"]:
        for k in KEYS:
            a=np.array([z["grades"][x["key"]][name][k] for x in xs],float)
            assert a.shape==(192,) and np.isin(a,[0,1]).all() and a.sum()==z["summary"][name]["scores"][k]
            scores[name+"/"+k]=a
    for hi,lo in PAIRS:
        for k in KEYS:
            scores[hi+"-"+lo+"/"+k]=scores[hi+"/"+k]-scores[lo+"/"+k]
        one,two=(scores[z+"/exact"] for z in (hi,lo))
        scores[hi+"-"+lo+"/wins"]=one*(1-two)
        scores[hi+"-"+lo+"/losses"]=two*(1-one)
    for k in KEYS:
        scores["interaction/"+k]=scores["RE-R0/"+k]-scores["NE-N0/"+k]
    return scores

def panel(rows,samples):
    variables=p.combine(samples)
    groups=[x["db"] for x in rows]
    assert len(set(groups))==24
    masks=dict(all=np.ones(192,bool),diagnostic=np.array([x["changed_and_rejected"] for x in rows],bool),
            affected=np.array([x["affected"] for x in rows],bool),join=np.array([x["joins"]>1 for x in rows],bool),
            nonempty=np.array([not x["empty"] for x in rows],bool))
    assert masks["diagnostic"].sum()==152 and masks["affected"].sum()==157
    masks.update(unaffected=~masks["affected"],single=~masks["join"])
    compact={k:v for k,v in variables.items() if k.split("/")[0] in FOCUS and k.split("/")[1] in
            ("silent","exact","wrong","invalid","stale")}
    results={k:p.batch(groups,b,variables if k=="all" else compact,seed=9712026) for k,b in masks.items()}
    results["databases"]=p.bygroup(groups,compact)
    return results

def main(tag,ms,ss="97101",arms="Cold,Stable,Vary"):
    models=ms.split(",");seeds=ss.split(",");arms=arms.split(",")
    assert all(len(z)==len(set(z)) for z in (models,seeds,arms))
    data=d.checked();files=[Path(__file__),Path(p.__file__),Path(st.__file__),Path(d.__file__),d.MANIFEST]
    pins={str(f.relative_to(st.ROOT)):st.sha(f) for f in files}
    xs=[x for db,rec in sorted(data.items()) for x in rec["evaluation"]]
    cats={};fits=[];cost={}
    for m in models:
        for s in seeds:
            fits.append([m,s])
            prompts=plan=None;ys={}
            for a in arms:
                z=st.check(971,m,97101 if a=="Cold" else s,a,pins)
                assert prompts is None or z["prompt_ids"]==prompts
                prompts=z["prompt_ids"]
                if a!="Cold":
                    assert plan is None or plan==z["lessons"]
                    plan=z["lessons"]
                cost[m+"_"+s+"_"+a]={k:z[k] for k in ["inputs","outputs","stopped","training","seconds"]}
                ys[a]=metrics(z,xs)
                cats.setdefault(a,[]).append(ys[a])
            for hi,lo in [("Stable","Cold"),("Vary","Stable"),("Vary","Cold")]:
                if not {hi,lo}<=set(ys):continue
                pairs={k:ys[hi][k]-ys[lo][k] for k in ys[hi]}
                cats.setdefault(hi+"-"+lo,[]).append(pairs)
    result={}
    for k,vals in cats.items():
        v=result[k]=panel(xs,vals)
        print(k,{q:round(v["all"]["levels"][q]["mean"],2) for q in
           ("H2/exact","R0/exact","RE/exact","RC/exact","NE/exact","RE-R0/silent","RE-NE/silent","REretry/exact","Rcompile2/exact")},flush=True)
    st.export(st.RESULTS/"971"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,fits=fits,cost=cost,
              arms=arms,models=models,seeds=seeds,report=result))
if __name__=="__main__":main(*sys.argv[1:])
