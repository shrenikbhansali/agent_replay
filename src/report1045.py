"""Paired natural outcomes on TicketTalk. Separately resample the four stress-test strata."""
from pathlib import Path
import os,sys,sqlite3,itertools
import numpy as np
import cxpanel as stat
import cxstats as st
import credit1045 as task
import report1022 as old
from report1018 import levels,prepare,d
GROUPS=("Same","Different","Stable","General")
PRIMARY=("Free/exact","Free/method","Free/old_method","Given/exact","Given/hidden")
EXTRA=("Free/hidden","Free/edited","Free/stale","Free/both","Free/keys","Given/keys","Given/edited","Given/stale","Given/both")
def compare(arms):
    pairs=[]
    for a,refs in [("Route",("Reverse","Random","Mix","Separate","Natural","Synthetic","Observed","Needed","B")),
                   ("Reverse",("Random","Mix","Synthetic","Observed","B")),
                   ("Separate",("Opposite","SeparateRandom","Mix","Natural","Synthetic","Observed","Needed","B")),
                   ("Mix",("Natural","Synthetic","Observed","Needed","B")),("Natural",("Synthetic","Observed","B")),
                   ("Synthetic",("Observed","Needed","B")),("Observed",("B",)),("Needed",("Observed",))]:
        pairs.extend((a,b) for b in refs if a in arms and b in arms)
    return list(dict.fromkeys(pairs))
def check(m,s,arms,src):
    parent=st.check(1017,m,s,"B",src)
    prev=[a for a in arms if a not in task.ARMS]
    obs,info=old.check_fit(m,s,prev,src) if prev else ({},{})
    bills={};shared={}
    for a in arms:
        if a in task.ARMS:obs[a]=st.check(1045,m,s,a,src)
        z=obs[a];v=z["details"];cost=z["cost"]
        assert z["model"]==m and z["seed"]==s and z["arm"]==a
        assert v["collect"]==parent["collect"]
        for k in ("ids","routes","questions"):
            assert shared.setdefault(k,v[k])==v[k]
        if a in task.ARMS or a in task.base.ALL:assert shared.setdefault("coverage",v["coverage"])==v["coverage"]
        if a not in task.ARMS:continue
        n=v["coverage"]["n"]
        assert cost["n"]==n*2 and abs(cost["mass"]-n)<1.e-7 and cost["out"]==v["all_tokens"]*2
        common=[cost[k] for k in ("steps","n","inp","out")]+[z["padded"]]+[v[t] for t in
                   ("prompts","rows","targets","method_lengths","method_tokens","all_tokens")]
        assert shared.setdefault("common",common)==common
        if a in ("Route","Reverse","Random","Mix"):
            for k in ("exposure","physical"):assert shared.setdefault("equal"+k,v[k])==v[k]
            if a!="Mix":assert shared.setdefault("hist",v["histogram"])==v["histogram"]
        if a in ("Separate","SeparateRandom"):
            for k in ("exposure","histogram","physical"):assert shared.setdefault("sep"+k,v[k])==v[k]
        bills[a]=dict(**v,cost=cost,padded=z["padded"],seconds=z["seconds"],peak=z["peak"],train=z["prep_train_s"])
    return obs,dict(earlier=info,new=bills)
def summarize(mat,boot,ns):
    assert mat.ndim==3 and boot.ndim==2
    point=mat.mean(2)*100
    avg=point.mean(1)
    lo,hi=np.quantile(boot*100,[.025,.975],axis=1)
    return {key:dict(mean=st.rounded(avg[j]),lo=st.rounded(lo[j]),hi=st.rounded(hi[j]),by_fit=st.rounded(point[j]))
                     for j,key in enumerate(ns)}
def analyze(bins,masks):
    rng=np.random.default_rng(10452026);reps=10000
    out={k:{} for k in bins}
    strata={k:{} for k in bins}
    for name in (*GROUPS,"Overwrite","Weak","Novel","GeneralHidden"):
        mask=masks[name]
        n=int(mask.sum());assert n>0
        w=rng.multinomial(n,np.ones(n)/n,size=reps).T.astype(float)/n
        variables=PRIMARY+EXTRA if name in ("Overwrite","Same","Different") else PRIMARY
        for a,rows in bins.items():
            y=np.array([[x[k][mask] for x in rows] for k in variables])
            assert y.shape==(len(variables),len(rows),n)
            boot=y.mean(1)@w
            out[a][name]=dict(info=dict(n=n,clusters=n,reps=reps),levels=summarize(y,boot,variables))
            if name in GROUPS:strata[a][name]=(y[:len(PRIMARY)].mean(2),boot[:len(PRIMARY)])
    for a,group in strata.items():
        point,boot=[np.mean([group[k][i] for k in GROUPS],axis=0) for i in (0,1)]
        out[a]["balanced"]=dict(info=dict(groups=list(GROUPS),reps=reps,rng=10452026),levels=summarize(point[:,:,None],boot,PRIMARY))
        assert abs(out[a]["balanced"]["levels"]["Free/exact"]["mean"]-np.mean([out[a][k]["levels"]["Free/exact"]["mean"] for k in GROUPS]))<.00002
        print(a,"balanced and parts, overwrite, given",
             [round(out[a][t]["levels"]["Free/exact"]["mean"],2) for t in ("balanced",*GROUPS,"Overwrite")],
             round(out[a]["Overwrite"]["levels"]["Given/exact"]["mean"],2),flush=True)
    return out

def main(tag,mm,ss,aa):
    models,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(v and len(v)==len(set(v)) for v in (models,seeds,arms))
    assert any(a in task.ARMS for a in arms)
    src={**d.pins(),**task.c.pins([Path(__file__),Path(task.__file__),task.DOC,Path(task.base.__file__),
             task.base.DOC,Path(st.__file__),Path(stat.__file__),Path(old.__file__),Path(old.reference.__file__),d.MAN])}
    docs=d.checked()
    xs,masks=prepare(docs)
    assert [masks[t].sum() for t in GROUPS]==[364,80,400,500]
    assert len({x["dialogue"] for x in xs})==1744
    fits=[];bills={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s])
        obs,info=check(m,s,arms,src);bills[m+"_"+s]=info
        y={k:levels(z) for k,z in obs.items()}
        for a,b in compare(arms):y[a+"-"+b]={k:v-y[b][k] for k,v in y[a].items()}
        for k,v in y.items():bins.setdefault(k,[]).append(v)
    st.export(st.RESULTS/"1045"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                  arms=arms,report=analyze(bins,masks),bills=bills))
if __name__=="__main__":main(*sys.argv[1:])
