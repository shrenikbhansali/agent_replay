"""Audit one-attempt historical edits, pairing all operators and documentation wordings."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import credit1073 as task
import report1072 as b
from report1072 import w,p,d,c,st,hx,read
HERE=Path(__file__).resolve()
def audit(obs,cold,practice):
    out={};common={}
    q=practice["all"]
    for a,z in obs.items():
        info=z["details"];cost=z["cost"]
        for k in ("visible","targets","stats","eligible","doubles","questions","order","entries","evaluation"):
            assert common.setdefault(k,info[k])==info[k]
        assert info["evaluation"]=={k:cold["design"][k] for k in ("test","word")}
        assert info["eligible"]==q["eligible"] and info["doubles"]==q["both"] and info["questions"]==q["any"]
        assert cost["steps"]==(q["any"]+3)//4 and cost["mass"]==info["entries"]==q["total"]
        assert cost["n"]==2*cost["mass"]
        assert common.setdefault("out",cost["out"])==cost["out"]
        if a!="NoDocs":
            assert common.setdefault("physical",info["physical"])==info["physical"]
            assert common.setdefault("inp",cost["inp"])==cost["inp"]
            if a!="Unrelated":
                assert common.setdefault("expanded",info["expanded"])==info["expanded"]
                assert common.setdefault("padded",z["padded"])==z["padded"]
        if a in ("Replay","Half","All","Any","Pair"):assert common.setdefault("replay",info["active"])==info["active"]
        if a in ("Unrelated","Split"):assert common.setdefault("split",info["active"])==info["active"]
        if a in ("Half","All","Replay","Any"):
            assert info["chosen"]==(q["eligible"]//2 if a in ("Half","Any") else q["eligible"] if a=="All" else 0)
            assert info["changed"]==2*info["chosen"]
            if info["chosen"]==0:assert info["schedule"]==obs["Replay"]["details"]["schedule"]
        if a in ("Split","NoDocs","Unrelated"):assert cost["nonzero"]==2*q["total"]
        elif a=="Pair":assert cost["nonzero"]==q["total"]+2*q["eligible"]
        else:assert cost["nonzero"]==q["total"]
        out[a]={k:z[k] for k in ("cost","details","train","seconds","calls","peak","padded")}
    return out
def variants(cold,obs,name):
    tab=cold["panels"][name]
    out={k:tab[j] for k,j in (("Cold","Direct"),("Once","Once"),("Cycled","Cycled"),
           ("ColdRetry","Retry"),("Hide","Hide"),("KnownHide","KnownHide"),("KnownDirect","KnownDirect"),("OnceHide","OnceHide"))}
    for a,z in obs.items():
        direct=z["panels"][name]["Direct"];out[a]=direct
        if a not in ("Split","Replay","Half"):continue
        invalid=1-np.asarray(direct["grades"]["valid"])
        fallback=tab["Hide"];g=direct["grades"]
        # Stale successful or erroneous calls are legal. Retry only wrapper failures.
        final={k:np.where(invalid,fallback["grades"][k],v) for k,v in g.items()}
        assert np.array_equal(final["success"],np.array(g["success"])+invalid*np.array(fallback["grades"]["success"]))
        out[a+"Retry"]=dict(grades=final,budget=np.asarray(direct["budget"])+invalid*np.asarray(fallback["budget"]))
    return out
def contrasts(arms):
    pairs=[(a,"Replay") for a in arms if a!="Replay"]+[(a,"Cold") for a in arms]
    pairs+=[("Split",k) for k in ("Once","Cycled","Half","Coin","Pair","Unrelated","Flip","ColdRetry","KnownHide","OnceHide")]
    pairs+=[("Half","Any"),("All","Half"),("SplitRetry","ReplayRetry"),("HalfRetry","ReplayRetry"),("SplitRetry","ColdRetry")]
    return pairs
def main(tag,mm,ss,aa):
    models,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(t and len(set(t))==len(t) for t in (models,seeds,arms))
    assert set(arms)<=set(task.ARMS) and "Replay" in arms
    src={**b.pins(),**c.pins([HERE,task.HERE,task.DOC])}
    fixture=d.checked();seq=w.sequences(fixture);xs=fixture["groups"]["test"]
    bills={};practice={};fits=[];bins={}
    for m in models:
        cold=b.load(1072,m,"107201","Cold",src)
        practice[m]=b.logstats(seq["practice"],cold["panels"]["practice"]["Direct"])
        for s in seeds:
            fits.append([m,s]);obs={a:b.load(1073,m,s,a,src,task) for a in arms}
            bills[m+"_"+s]=audit(obs,cold,practice[m])
            for n in ("test","word"):
                tables=variants(cold,obs,n)
                pairs=[(a,j) for a,j in contrasts(arms) if a in tables and j in tables]
                result=b.rows(xs,tables,pairs)
                for key,v in result.items():bins.setdefault(n,{}).setdefault(key,[]).append(v)
            print(m,s,practice[m]["all"]["total"],practice[m]["all"]["eligible"],flush=True)
    report={name:b.bootstrap(xs,acc) for name,acc in bins.items()}
    delta=b.bootstrap(xs,{a:[{k:q[k]-t[k] for k in q} for q,t in zip(bins["word"][a],bins["test"][a])]
                 for a in ("Cold","Replay","Split","Half","Split-Replay","Half-Replay") if a in bins["test"]})
    st.export(st.RESULTS/"1073"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
             bills=bills,practice=practice,report=report,word_minus_test=delta))
if __name__=="__main__":main(*sys.argv[1:])
