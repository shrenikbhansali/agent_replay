"""Factorial contrasts of partial response preferences. Logits in raw units. Probabilities in percentage points."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import cxpanel as p
import cxstats as st
import dialog942 as data
from report974 import contrasts

def contrasts988(arms):
    pairs=contrasts(arms)
    for a in arms:
        if a.startswith(("Token-","Edit-")) or a.count("_")==2:
            pairs+=[(a,q) for q in ("B","Auto_Agreement","Auto_Conflict") if q in arms]
        if a.startswith("Edit-") and a.endswith("Conflict"):
            z=a.replace("Conflict","Agreement")
            if z in arms:pairs.append((a,z))
    return list(dict.fromkeys(pairs))

def factor(x,ids,out,tag):
    assert x.shape[1]==2**len(ids)
    recon=np.zeros_like(x,dtype=float)
    prefix=tag+"_"
    # p.batch scales all variables by 100. Undo that for score units.
    scale=.01 if tag=="logit" else 1.
    out[prefix+"offset"]=scale*x.mean(1)
    recon+=x.mean(1)[:,None]
    for n in range(1,len(ids)+1):
        for levels in itertools.combinations(ids,n):
            coding=np.prod([ids[k] for k in levels],axis=0)
            raw=(x*coding[None,:]).mean(1)
            recon+=raw[:,None]*coding[None,:]
            # The suffix reports 2^n times the coefficient, hence differences of means for one factor.
            out[prefix+"".join(levels)]=scale*(2**n)*raw
    assert np.allclose(x,recon,rtol=1e-7,atol=1e-7)

def features(z,k):
    assert z["columns"]==["margin","mass","top2","top3","tie"]
    assert z["grid"]==[["2","2"],["2","3"],["3","2"],["3","3"]]
    y=np.asarray(z["data"],float)
    assert y.shape==(730,3,4,5) and np.isfinite(y).all()
    ids=dict(M=np.array([1,1,-1,-1]),D=np.array([1,-1,1,-1]))
    if k=="method":d=y[:,0]
    else:
        assert k=="key"
        ids={**{name:np.tile(q,2) for name,q in ids.items()},"P":np.array([1]*4+[-1]*4)}
        d=y[:,1:].reshape((len(y),8,5))
    margin,mass,t2,t3,tied=[d[:,:,j] for j in range(5)]
    top=t2+t3;right=margin*ids["M"]
    pref=np.exp(-np.logaddexp(0.,-margin))
    out={"mass":mass.mean(1),"top":top.mean(1),"ties":tied.mean(1)}
    factor(margin,ids,out,"logit")
    factor(pref,ids,out,"prob")
    for name,v0 in ids.items():
        # Compare signs within one item and all combinations of the other factors.
        pos=margin[:,v0==1];neg=margin[:,v0==-1]
        for z0 in ids:
            if z0!=name:assert np.array_equal(ids[z0][v0==1],ids[z0][v0==-1])
        out["follow_"+name]=((pos>0)&(neg<0)).mean(1)
        out["avoid_"+name]=((pos<0)&(neg>0)).mean(1)
        out["top_follow_"+name]=((t2[:,v0==1]>0)&(t3[:,v0==-1]>0)).mean(1)
        out["top_avoid_"+name]=((t2[:,v0==-1]>0)&(t3[:,v0==1]>0)).mean(1)
        out["match_"+name]=((margin*v0)>0).mean(1)
        out["bias_"+name]=((t2-t3)*v0).mean(1)
    for v0,cells in (("C",ids["M"]==ids["D"]),("X",ids["M"]!=ids["D"])):
        out[v0+"/mass"]=mass[:,cells].mean(1)
        out[v0+"/match"]=(right[:,cells]>0).mean(1)
        out[v0+"/top"]=top[:,cells].mean(1)
        out[v0+"/menu_top"]=np.where(ids["M"]==1,t2,t3)[:,cells].mean(1)
        out[v0+"/logit_menu"]=.01*right[:,cells].mean(1)
    assert np.allclose(out["C/logit_menu"]+out["X/logit_menu"],out["logit_M"])
    assert np.allclose(out["C/logit_menu"]-out["X/logit_menu"],out["logit_D"])
    return out

def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement"):
    models,seeds,arms=(u.split(",") for u in [ms,ss,aa])
    assert all(len(set(t))==len(t) for t in (models,seeds,arms))
    files=[Path(__file__),Path(p.__file__),Path(st.__file__),data.OUT/"checked.json",st.ROOT/"notes/988_pre.md",st.ROOT/"src/report974.py"]
    src={str(x.relative_to(st.ROOT)):st.sha(x) for x in files}
    xs=data.verified()["dev_eval"]
    fits=[];cost={};bins={"method":{},"key":{}};common=None
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);sig=None
        obs={}
        for a in arms:
            z=obs[a]=st.check(988,m,"94301" if a=="Cold" else s,a,src)
            if sig is None:sig=z["details"]
            assert sig==z["details"]
            info=[{k:v for k,v in u.items() if k!="token"} for u in z["items"]]
            if common is None:common=info
            assert info==common and [x["key"] for x in xs]==[x["item"] for x in info]
            cost[m+"_"+s+"_"+a]=dict(seconds=z["seconds"],peak=z["peak"],**z["details"])
        for name,table in bins.items():
            scores={a:features(z,name) for a,z in obs.items()}
            for a,b in contrasts988(arms):
                scores[a+"-"+b]={q:v-scores[b][q] for q,v in scores[a].items()}
            for a,j in scores.items():table.setdefault(a,[]).append(j)
    def flags(name):return np.array([x[name] for x in common],bool)
    groups=[x["dialogue"] for x in xs]
    result={}
    for name,table in bins.items():
        base=flags("has") if name=="key" else np.ones(len(common),bool)
        masks=dict(all=base,shown=base&flags(name+"_shown"),absent=base&flags("no_"+name))
        if name=="key":masks["first"]=flags("first")&base
        result[name]={}
        for label,entries in table.items():
            stat=result[name][label]={}
            for k,mask in masks.items():
                if mask.any():stat[k]=p.batch(groups,mask,p.combine(entries),seed=9882026)
            print(name,label,{k:round(v["mean"],3) for k,v in stat["all"]["levels"].items() if k in
                  ("logit_M","logit_D","logit_P","follow_M","follow_D","avoid_D","mass","X/menu_top")},flush=True)
    st.export(st.RESULTS/"988"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,cost=cost,
           report=result,units="logit_* and */logit_menu in logits, others percentage points"))
if __name__=="__main__":main(*sys.argv[1:])
