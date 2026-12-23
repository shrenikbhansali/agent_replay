"""Paired effects of credit on copy behavior and correctness across writing styles."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import report1072 as b
import report1078 as intro
import style1081 as task
from report1072 import d,c,w,st,hx,read
HERE=Path(__file__).resolve()
def audit(obs,stock,practice):
    out={};same={}
    for arm,z in obs.items():
        info=z["details"]
        cnt=practice["all"];n=cnt["total"]
        assert info["entries"]==n and info["questions"]==cnt["any"] and info["eligible"]==cnt["eligible"]
        assert info["doubles"]==cnt["both"] and info["min_user"]>=1
        for k,v in info.items():
            if k not in ("parity","schedule"):assert same.setdefault(k,v)==v
        for x,y in (("AA","test"),("Both","word")):
            assert info["evaluation"][x]==stock["design"][y]
            assert info["headers"][x]==stock["info"][y]
        bill=z["cost"];assert bill["n"]==8*n==8*bill["mass"]
        assert bill["steps"]==(cnt["any"]+3)//4
        assert bill["nonzero"]==(4 if arm in ("Same","Opposite","Coin") else 8)*n
        for k,v in bill.items():
            if k!="nonzero":assert same.setdefault("bill_"+k,v)==v
        assert z["padded"]==same.setdefault("padded",z["padded"])
        p0,p1=info["parity"]
        assert p0+p1==16*n
        if arm!="Coin":assert p0==task.mass(arm,"","",0)*4*n
        out[arm]={k:z[k] for k in ("cost","details","seconds","train","calls","peak","padded")}
    return out
def measure(xs,z):
    n=len(xs)
    panels={k:z["panels"][k]["Direct"] for k in task.PANELS}
    levels={k:b.features(xs,x) for k,x in panels.items()}
    fields=("success_all","success","success_X","success_M","valid","wrong","stale_X","copy","edit","object","U1","tokens")
    result={name+"_"+k:v for name,x in levels.items() for k,v in x.items() if k in fields}
    hist={k:np.stack([np.array(panels[name]["grades"][k],float).reshape(n,2,4)
            for name in task.PANELS[:4]],axis=-1) for k in ("success","approved","edit","valid","copy","copied_call","wrong","object","stale")}
    same=[0,3];diff=[1,2]
    # The four convention and four presentation orders are both 00, 01, 10, 11.
    matches=np.array([0,1,1,0]);even=matches[:,None]==matches[None,:]
    for k,v in hist.items():
        assert v.shape==(n,2,4,4)
        result[k]=v.mean((1,2,3))
        result[k+"_M"]=v[:,:,same,:].mean((1,2,3));result[k+"_X"]=v[:,:,diff,:].mean((1,2,3))
        result[k+"_same"]=v[:,:,:,same].mean((1,2,3));result[k+"_cross"]=v[:,:,:,diff].mean((1,2,3))
        result[k+"_even"]=v[:,:,even].mean((1,2));result[k+"_odd"]=v[:,:,~even].mean((1,2))
        result[k+"_tilt"]=result[k+"_even"]-result[k+"_odd"]
        result[k+"_L"]=result[k+"_same"]-result[k+"_cross"]
        if k in ("success","valid","edit","copy","wrong"):
            result[k+"_L_M"]=v[:,:,same,:][:,:,:,same].mean((1,2,3))-v[:,:,same,:][:,:,:,diff].mean((1,2,3))
            result[k+"_L_X"]=v[:,:,diff,:][:,:,:,same].mean((1,2,3))-v[:,:,diff,:][:,:,:,diff].mean((1,2,3))
            assert np.allclose(result[k+"_L"],(result[k+"_L_M"]+result[k+"_L_X"])/2)
            result[k+"_all32"]=v.min((1,2,3))
    transaction=np.stack([np.array(panels[k]["transactions"]).reshape(n,2,4) for k in task.PANELS[:4]],axis=-1)
    legal=hist["valid"].min(3)
    same_call=np.all(transaction==transaction[...,:1],axis=3)
    success=hist["success"];good=success.min(3)
    result.update(all32=success.min((1,2,3)),layouts=success.min((1,2)).mean(1),
               both_styles=good.mean((1,2)),stable_legal=(same_call*legal).mean((1,2)),
               stable_correct=(same_call*good).mean((1,2)),any_style=success.max(3).mean((1,2)),
               U1=result["success"]-result["wrong"],L=result["copy_L"],
               overall=(success.min((1,2,3))*np.minimum.reduce([levels[k]["success_all"] for k in task.PANELS[4:]])))
    assert np.all(result["all32"]<=result["layouts"]) and np.all(good<=legal)
    for n in ("Past","Now","Both"):
        for k in ("success_all","success","wrong"):result[n+"_change_"+k]=result[n+"_"+k]-result["AA_"+k]
    return result
def contrast(inputs):
    out=dict(inputs)
    for x,y in (("Same","Opposite"),("SoftSame","SoftOpposite"),("Full","Coin"),("Full","Same"),
             ("Full","Opposite"),("Coin","Same"),("Coin","Opposite"),("Full","SoftSame"),("Full","SoftOpposite")):
        if x not in inputs or y not in inputs:continue
        a,b=inputs[x],inputs[y]
        o=out[x+"-"+y]={k:v-b[k] for k,v in a.items()}
        if (x,y) in (("Same","Opposite"),("SoftSame","SoftOpposite")):
            o["interaction"]=o["L"]/2
            for k in ("valid_L","copy_L_X","copy_L_M","success_tilt","wrong_tilt","copied_call_L","edit_L"):
                o["interaction_"+k]=o[k]/2
    if {"Full","Same","Opposite"}<=set(inputs):
        out["Full-Polarized"]={k:v-(inputs["Same"][k]+inputs["Opposite"][k])/2 for k,v in inputs["Full"].items()}
    return out
def main(tag,mm,ss,aa):
    models,seeds,arms=[x.split(",") for x in (mm,ss,aa)]
    assert all(q and len(q)==len(set(q)) for q in (models,seeds,arms))
    assert set(arms)<=set(task.ARMS)
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC,intro.HERE,task.history.HERE,task.history.DOC,
             task.stem.HERE,task.stem.DOC,task.credit.HERE,task.credit.DOC])}
    fixture=d.checked();xs=fixture["groups"]["test"];practice={};bills={};fits=[];bins={}
    for m in models:
        stock,f=intro.origin(m,src)
        practice[m]=b.logstats(d.sequence(fixture["groups"],"practice"),stock["panels"]["practice"]["Direct"])
        for s in seeds:
            fits.append([m,s]);obs={a:b.load(1081,m,s,a,src,task) for a in arms}
            bills[m+"_"+s]=audit(obs,stock,practice[m])
            cols=contrast({a:measure(xs,z) for a,z in obs.items()})
            for k,q in cols.items():bins.setdefault(k,[]).append(q)
            print(m,s,{k:round(v["L"].mean()*100,2) for k,v in cols.items()},flush=True)
    report=b.bootstrap(xs,bins)
    st.export(st.RESULTS/"1081"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
              practice=practice,bills=bills,report=report))
if __name__=="__main__":main(*sys.argv[1:])
