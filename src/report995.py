"""Read out coverage and residual errors with and without a warning."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report974 as ref
from report974 import st,p,data

FOCUS=["F","C","X","RX","WC","WX","R","WC-C","WX-X","RX-X","WX-WC","R-C","R-F","validR","methodR","alignedR",
       "methodWC","methodWX","methodC","methodX","methodR-C","validRX","validWX","retryWX","retryRX"]
def features(original,z):
    t=ref.metrics(original)
    assert z["details"]["original"]==original["details"]["eval_hash"]
    assert z["views"]==["R","WC","WX","RX"]
    out={k:t[k] for k in ["D","L","F","C","X","methodC","methodX","validX","validC","validF","alignedF","alignedC","alignedX"]}
    for key,n in [("exact",""),("well_formed_schema","valid"),("reconciled","aligned"),("method","method")]:
        for v,col in zip(z["views"],np.asarray(z["grades"][key],float).T,strict=True):out[n+v]=col
    for v in ["R","C","X","WC","WX","RX"]:
        assert np.all(out["valid"+v]>=out[v])
        out["extra"+v]=1-out["valid"+v]
        out["retry"+v]=out[v]+out["extra"+v]*out["F"]
        assert np.all(out["retry"+v]<=1)
    for comp in ["WC-C","WX-X","RX-X","RX-WX","RX-F","WX-F","WX-WC","X-C","R-C","R-F","R-X"]:
        a,b=comp.split("-")
        for pr in ("","valid","method","aligned","retry"):
            if pr+a in out and pr+b in out:out[pr+comp]=out[pr+a]-out[pr+b]
    return out

def main(tag,ms,ss="94301",aa="Auto_Conflict,Auto_Agreement"):
    models,seeds,arms=[a.split(",") for a in [ms,ss,aa]]
    assert all(len(t)==len(set(t)) for t in [models,seeds,arms])
    files=[Path(__file__),Path(ref.__file__),Path(st.__file__),Path(p.__file__),data.OUT/"checked.json",st.ROOT/"notes/995_pre.md"]
    src={str(f.relative_to(st.ROOT)):st.sha(f) for f in files}
    xs=data.verified()["dev_eval"]
    common=None;bins={};fits=[];cost={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);stat=None;out={}
        for a in arms:
            z=st.check(995,m,s,a,src)
            base=st.check(974,m,s,a,src)
            if stat is None:stat=z["details"]
            if common is None:common=z["groups"]
            assert z["details"]==stat and common==z["groups"]
            assert [bool(t["match"]) for t in base["current"]["info"]]==[t["shown"] for t in common]
            out[a]=features(base,z)
            cost[m+"_"+s+"_"+a]={k:z[k] for k in ["seconds","inputs","outputs","peak"]}
        for a,b in ref.contrasts(arms):
            y=out[a+"-"+b]={k:u-out[b][k] for k,u in out[a].items()}
            for name in ["X","F","WX","RX","retryX","retryWX","retryRX","C"]:
                y["X-vs-"+name]=out[a]["X"]-out[b][name]
            for name in ["C","WC"]:y["C-vs-"+name]=out[a]["C"]-out[b][name]
        for a,t in out.items():bins.setdefault(a,[]).append(t)
    masks={"all":np.ones(730,bool)}
    masks.update({k:np.array([v[k] for v in common],bool) for k in common[0]})
    report={}
    for k,t in bins.items():
        result=report[k]=p.all_panels(xs,p.combine(t),masks,seed=9742026,subset=FOCUS)
        print(k,{n:round(result["all"]["levels"][n]["mean"],2) for n in ("X","WX","RX","C","WC","R","retryWX")},
             "shown R method",round(result["shown"]["levels"]["methodR"]["mean"],2),flush=True)
    st.export(st.RESULTS/"995"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,cost=cost,arms=arms,report=report))
if __name__=="__main__":main(*sys.argv[1:])
