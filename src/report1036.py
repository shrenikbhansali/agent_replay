"""Crossing relevance and version, and separately testing literal retention."""
import sys,os,sqlite3,itertools
from pathlib import Path
import numpy as np
import retrieve1036 as work
import report1030 as old
from report1030 import st,p,data,features
def lookup(a):
    if a in work.ARMS+work.HOLD:return work.study(a)
    return old.study(a)
def comparisons(arms,study):
    if study==1036:
        pairs=[("Version","Keep"),("Both","Other"),("Version","Both"),("Other","Keep"),("Both","Keep"),
               ("Version","Random"),("Random","Keep"),("Version","One_Block"),("Keep","One_Replay")]
    else:
        pairs=[]
        for a in arms:
            if a not in work.HOLD:continue
            t=a.split("_")[0]
            pairs.extend((a,b) for b in (t+"_Replay",t+"_Solo","One_Block","One_Replay","One_Drop","B","U","Switch"))
    return [(a,b) for a,b in dict.fromkeys(pairs) if a in arms and b in arms and a!=b]

def verify(obs,study):
    shared={};bills={}
    for a,z in obs.items():
        if lookup(a) not in (1030,study):continue
        j=z["details"];cost=z["cost"]
        assert cost["n"]==cost["mass"]==cost["nonzero"]==j["collect"]["total"]
        assert j["collect"]["view"]=="One"
        for key in ["eval_hash","version","collect"]:assert shared.setdefault(key,j[key])==j[key]
        if study==1037:assert shared.setdefault("targets",j["targets"])==j["targets"]
        if lookup(a)==study:
            subset="all" if study==1036 else a.split("_")[0]
            keys=["targets","order","design","omitted_keys","unassisted"]
            row=[j[key] for key in keys]
            assert shared.setdefault(subset,row)==row
            if not a.endswith("Solo") and not a.startswith("AllOld_"):
                bill=[j["examples"],j["base"],cost]
                assert shared.setdefault("paired"+subset,bill)==bill
        bills[a]=dict(**j,cost=cost,seconds=z["seconds"],train=z["prep_train_s"],padded=z["padded"],
                      peak=z["peak"],inputs=z["inputs"],outputs=z["outputs"])
    return bills

def main(which,tag,ms,ss,aa):
    study=int(which)
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert study in (1036,1037) and any(lookup(a)==study for a in arms)
    assert all(lookup(a) in (974,1001,1012,1030,study) for a in arms)
    assert all(len(z)==len(set(z)) and z for z in [models,seeds,arms])
    src=work.c.pins([Path(__file__),Path(work.__file__),work.D6 if study==1036 else work.D7,
             Path(work.lit.__file__),work.lit.DOC,Path(old.__file__),Path(p.__file__),Path(st.__file__),
             Path(old.policy.__file__),data.OUT/"checked.json"])
    bins={};fits=[];bills={}
    xs=work.p.benchmark(seeds[0])["dev_eval"]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        b=work.p.benchmark(s)
        info,flags=old.policy.detector(b)
        assert flags["X"].all() and flags["E"].all() and not flags["C"].any()
        assert [x["key"] for x in xs]==[x["key"] for x in b["dev_eval"]]
        obs={a:st.check(lookup(a),m,s,a,src) for a in arms}
        bills[m+"_"+s]=verify(obs,study)
        labels={a:features(z,"x_y" if lookup(a)==study else a) for a,z in obs.items()}
        for a,k in comparisons(arms,study):
            y,v=labels[a],labels[k]
            diff={q:u-v[q] for q,u in y.items()}
            for t in "XE":
                diff[t+"_vs_filter"]=y[t]-v["F"]
                diff[t+"_vs_retry"]=y[t]-v[t+"_retry"]
                diff[t+"_vs_repair"]=y[t]-v["aligned"+t]
            diff["won"]=y["X"]*(1-v["X"]);diff["lost"]=v["X"]*(1-y["X"])
            labels[a+"-"+k]=diff
        if study==1036 and all(a in arms for a in work.ARMS[:4]):
            labels["interaction"]={k:(z-labels["Keep"][k])-(labels["Both"][k]-labels["Other"][k])
                                   for k,z in labels["Version"].items()}
        for a,z in labels.items():bins.setdefault(a,[]).append(z)
    clusters=[x["dialogue"] for x in xs]
    assert len(xs)==730 and len(set(clusters))==320
    masks=p.masks(xs)
    report={}
    for name,hists in bins.items():
        y=p.combine(hists)
        core={k:v for k,v in y.items() if k in ("X","C","E","D","F","X_retry","alignedX","XC","X_vs_retry")}
        panel=report[name]={q:p.batch(clusters,mask,y if q=="all" else core,seed=study*10000+2026)
             for q,mask in masks.items() if q in ("all","novel") and mask.any()}
        print(name,{k:round(panel["all"]["levels"][k]["mean"],2) for k in ("X","C","E","D","XC")},flush=True)
    st.export(st.RESULTS/str(study)/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
              arms=arms,report=report,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
