"""Intervening on source presence. Differences in logits and percentage points."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report988 as ref
from report988 import p,st,data
import cx937 as c

def read(source,m,s,a,src):
    z=st.check(source,m,s,a,src)
    cert=c.read(c.dest(source,m,s,a)/"checked.json")
    seal=c.folder(source,m,s,a,cert["gpu"])/"sealed.json"
    assert c.sha(seal)==cert["sealed"]
    src[str(seal.relative_to(st.ROOT))]=cert["sealed"]
    j=c.read(seal)
    files=j["sig"]["files"]
    for f,h in files.items():
        if f in src:assert src[f]==h
        else:assert c.sha(st.ROOT/f)==h;src[f]=h
    return z,files

def score(x,y,name):
    assert x["items"]==y["items"] and x["counts"]==y["counts"] and x["columns"]==y["columns"]
    assert x["grid"]==[["2","2"],["2","3"],["3","2"],["3","3"]]
    assert y["grid"]==[["0","0"],["2","0"],["3","0"],["0","2"],["0","3"]]
    idx=slice(0,1) if name=="method" else slice(1,3)
    a=np.array(x["data"],float)[:,idx];b=np.array(y["data"],float)[:,idx]
    assert a.shape[0]==b.shape[0]==730 and a.shape[-2:]==(4,5) and b.shape[-2:]==(5,5)
    z=a[:,:,:,0];u=b[:,:,:,0]
    row=np.array([1,1,2,2]);col=np.array([3,4,3,4])
    reconstructed=u[:,:,row]+u[:,:,col]-u[:,:,0,None]
    resid=z-reconstructed
    out={}
    for stat,view in [("logit",lambda x0:.01*x0),("prob",lambda x0:np.exp(-np.logaddexp(0.,-x0)))]:
        a0=view(z);b0=view(u)
        for key,i,tr,co in [("M",1,[0,1],[2,3]),("D",3,[0,2],[1,3])]:
            alone=(b0[:,:,i]-b0[:,:,i+1]).mean(1)
            together=(a0[:,:,tr]-a0[:,:,co]).mean((1,2))
            out[f"{stat}_{key}_only"]=alone
            out[f"{stat}_{key}_both"]=together
            out[f"{stat}_{key}_extra"]=together-alone
            if stat=="logit":
                assert np.allclose((resid[:,:,tr]-resid[:,:,co]).mean((1,2))*.01,together-alone)
    for key,i in [("M",1),("D",3)]:
        one=u[:,:,i];two=u[:,:,i+1]
        out[key+"_strict"]=((one>0)&(two<0)).mean(1)
        out[key+"_reverse"]=((one<0)&(two>0)).mean(1)
        out[key+"_mass"]=b[:,:,i:i+2,1].mean((1,2))
        out[key+"_display_top"]=.5*(b[:,:,i,2]+b[:,:,i+1,3]).mean(1)
    out["none_mass"]=b[:,:,0,1].mean(1)
    out["none_gap"]=.01*np.abs(u[:,:,0]).mean(1)
    for j,key in enumerate(("22","23","32","33")):out["resid_"+key]=.01*resid[:,:,j].mean(1)
    for view,sel in [("all",[0,1,2,3]),("C",[0,3]),("X",[1,2])]:
        menu=np.array([1,1,-1,-1])[None,None,sel]
        guess=reconstructed[:,:,sel];value=z[:,:,sel]
        out[view+"_abs_error"]=.01*np.abs(value-guess).mean((1,2))
        out[view+"_prediction_flip"]=(value*guess<0).mean((1,2))
        out[view+"_signed_error"]=.01*((value-guess)*menu).mean((1,2))
        out[view+"_threshold_predicted"]=(guess*menu>0).mean((1,2))
        out[view+"_observed"]=(value*menu>0).mean((1,2))
    assert np.allclose(out["C_signed_error"]+out["X_signed_error"],out["logit_M_extra"])
    assert np.allclose(out["C_signed_error"]-out["X_signed_error"],out["logit_D_extra"])
    return out

def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement"):
    models,seeds,arms=(u.split(",") for u in [ms,ss,aa])
    assert all(len(set(t))==len(t) for t in (models,seeds,arms))
    files=[Path(__file__),Path(p.__file__),Path(st.__file__),Path(ref.__file__),data.OUT/"checked.json",
           st.ROOT/"notes/994_pre.md",st.ROOT/"src/report974.py"]
    src={str(x.relative_to(st.ROOT)):st.sha(x) for x in files}
    xs=data.verified()["dev_eval"];groups=[x["dialogue"] for x in xs]
    fits=[];cost={};bins={"method":{},"key":{}};common=None
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);sig=None;obs={}
        for a in arms:
            x,first=read(988,m,s,a,src);y,second=read(994,m,s,a,src)
            for k,h in first.items():assert second[k]==h
            obs[a]=(x,y)
            if sig is None:sig=[x["details"],y["details"]]
            assert sig==[x["details"],y["details"]]
            info=[{k:v for k,v in row.items() if k!="token"} for row in x["items"]]
            if common is None:common=info
            assert info==common and [x["key"] for x in xs]==[x["item"] for x in info]
            cost[m+"_"+s+"_"+a]=dict(seconds=y["seconds"],peak=y["peak"],**y["details"])
        for name,table in bins.items():
            scores={a:score(x,y,name) for a,(x,y) in obs.items()}
            for a,b in ref.contrasts988(arms):
                scores[a+"-"+b]={q:v-scores[b][q] for q,v in scores[a].items()}
            for k,j in scores.items():table.setdefault(k,[]).append(j)
    def flags(name):return np.array([x[name] for x in common],bool)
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
            print(name,label,{k:round(v["mean"],3) for k,v in stat["all"]["levels"].items() if k.startswith("logit")
                  or k in ("D_strict","M_strict","X_abs_error","X_prediction_flip")},flush=True)
    st.export(st.RESULTS/"994"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,cost=cost,
             report=result,units="logit_*, none_gap, resid_*, *_error in logits, others percentage points"))
if __name__=="__main__":main(*sys.argv[1:])
