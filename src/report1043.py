"""Paired inference for addressed records. Units are disjoint two-dialogue bundles."""
import os,sys,itertools
from pathlib import Path
from collections import Counter
import numpy as np
import mix1043 as agent
import cxpanel as stat
import cxstats as st
from mix1043 import d

def selection(grade):
    x=np.asarray(grade["values"]["exact"],float)
    assert x.shape==(744,4) and np.isin(x,[0,1]).all()
    p,q,r,s=x.T;n=x.sum(1)
    expected=np.stack([(p+q)*(p+r),(p+q)*(q+s),(r+s)*(p+r),(r+s)*(q+s)],1)/np.maximum(n[:,None],1.)
    effect=p+s-expected[:,0]-expected[:,3]
    assert np.allclose(effect,2.*(p*s-q*r)/np.maximum(n,1.))
    assert np.allclose(expected.sum(1),n)
    return dict(covered=int((n>0).sum()),attempts=int(x.size),counts=x.sum(0).tolist(),
                approvals=int(n.sum()),share=float((p+s).sum()/n.sum()),
                independent=float(expected[:,[0,3]].sum()/n.sum()),excess=float(effect.sum()/n.sum()),
                patterns=dict(Counter("".join(str(int(i)) for i in row) for row in x)),
                additional=float((expected*(1.-x)).sum())),dict(mass=n,diag=p+s,ind=expected[:,0]+expected[:,3],
                excess=effect,additional=(expected*(1.-x)).sum(1))

def extract(z,xs,practice=False):
    cols=z["values"];n=len(xs)
    assert z["ids"]==[t["x"]["key"] for t in xs]
    assert z["groups"]==[t["pair"] for t in xs]
    assert z["expo"]==[bool(d.eligible(t["x"],t["y"])) for t in xs]
    assert z["sort"]==[d.sorted_index(t) for t in xs]
    matrices={k:np.array(v,float) for k,v in cols.items()}
    assert all(v.shape==(n,4 if practice else 5) and np.isin(v,[0,1]).all() for v in matrices.values())
    win=matrices["exact"]
    assert np.all(win<=matrices["edit"]) and np.all(win<=matrices["carry"])
    assert np.all(matrices["valid"]==win+matrices["wrong_valid"])
    assert np.all(matrices["copied"]<=matrices["method"]-win)
    y={}
    idx=np.arange(n)
    reorder=idx^1
    assert np.array_equal(np.array(z["groups"])[reorder],z["groups"])
    assert np.all(np.array(z["sort"])[reorder]==3-np.array(z["sort"]))
    for label in ["exact","copied","partner","partner_old","wrong_valid","carry","edit","valid","method","keys"]:
        v=matrices[label]
        for t,arr in [("C",v[:,[0,3]].mean(1)),("X",v[:,[1,2]].mean(1)),
                      ("Avg",v[:,:4].mean(1)),("Sorted",v[idx,z["sort"]])]:
            y[t+"/"+label]=arr
            if label=="exact":y[t]=arr
        if not practice:
            y["Isolated/"+label]=v[:,4]
            if label=="exact":y["Isolated"]=v[:,4]
    for i,key in enumerate(("FF","FS","SF","SS")):
        y[key]=win[:,i];y[key+"/copied"]=matrices["copied"][:,i]
    y["history_bias"]=(y["SF"]+y["SS"]-y["FF"]-y["FS"])/2
    y["message_bias"]=(y["FS"]+y["SS"]-y["FF"]-y["SF"])/2
    y["all4"]=win[:,:4].min(1);y["any"]=win[:,:4].max(1)
    y["gap"]=y["C"]-y["X"]
    y["copy_gap"]=y["X/copied"]-y["C/copied"]
    y["all8"]=y["all4"]*y["all4"][reorder]
    y["pairC"]=(win[:,0]*win[reorder,3]+win[:,3]*win[reorder,0])/2
    y["pairX"]=(win[:,1]*win[reorder,2]+win[:,2]*win[reorder,1])/2
    y["bothX"]=win[:,1]*win[:,2];y["bothC"]=win[:,0]*win[:,3]
    y["any_copy"]=matrices["copied"][:,:4].max(1)
    if not practice:
        y["pairIso"]=y["Isolated"]*y["Isolated"][reorder]
        y["iso_gap"]=y["Isolated"]-y["X"]
    assert all(np.array_equal(y[k],y[k][reorder]) for k in ("pairC","pairX","all8"))
    return y

def report(bins,xs,seed,practice=False):
    n=len(xs)
    pair=[v["pair"] for v in xs]
    assert len(set(pair))==n//2 and all(pair[i]==pair[i^1] for i in range(n))
    masks={"all":np.ones(n,bool),"exposed":np.asarray([bool(d.eligible(t["x"],t["y"])) for t in xs],bool),
           "same_keys":np.asarray([set(t["x"]["before"])==set(t["y"]["before"]) for t in xs],bool)}
    keys=("X","C","Avg","Sorted","gap","X/copied","C/copied","X/partner","X/carry","X/edit","pairX","all4","all8")
    if not practice:keys+=("Isolated","Isolated/copied","iso_gap")
    results={}
    for k,v in bins.items():
        y=stat.combine(v);subset={name:y[name] for name in keys}
        result=results[k]={t:stat.batch(pair,mask,y if t=="all" else subset,seed=seed)
                   for t,mask in masks.items() if mask.any() and (t=="all" or mask.sum()<n)}
        result["domains"]=stat.bygroup([t["x"]["service"] for t in xs],subset)
        print(k,{name:round(result["all"]["levels"][name]["mean"],2) for name in keys},flush=True)
    return results
def main(tag,mm,ss):
    models,seeds=[v.split(",") for v in (mm,ss)]
    assert all(q and len(q)==len(set(q)) for q in (models,seeds))
    src={**d.pins(),**agent.c.pins([Path(__file__),Path(agent.__file__),Path(st.__file__),Path(stat.__file__),d.MANIFEST])}
    sets=d.checked();fits=[];logs={};bins={k:[] for k in sets};ratios=[]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        z=st.check(1043,m,s,"B",src)
        for k,xs in sets.items():
            bins[k].append(extract(z["panels"][k],xs,k=="practice"))
        log,row=selection(z["panels"]["practice"])
        logs[key]=dict(**log,seconds=z["seconds"],peak=z["peak"],details=z["details"])
        ratios.append(row)
        print(m,s,"selection",log,flush=True)
    y=stat.combine(ratios)
    boot=st.Paired([t["pair"] for t in sets["practice"]],seed=10432026)
    ratios={k:boot.ratio(v,y["mass"]) for k,v in y.items() if k!="mass"}
    result={k:report({"B":v},sets[k],10432026,k=="practice") for k,v in bins.items()}
    result["pooled"]=report({"B":[{key:np.r_[x[key],v[key]] for key in x}
               for x,v in zip(bins["Natural"],bins["A"],strict=True)]},sets["Natural"]+sets["A"],10432026)
    st.export(st.RESULTS/"1043"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
                   logs=logs,ratios=ratios,report=result))
if __name__=="__main__":main(*sys.argv[1:])
