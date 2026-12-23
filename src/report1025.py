"""Transmission through starting weights and through a later set of successes."""
from pathlib import Path
import os,sys,itertools
import numpy as np
import update1011 as worker
import report1001 as prev
from report1001 import r,st,p,data,deploy,u,FOCUS

import transmit1025 as swap
def group(a):
    return 1025 if a in swap.ARMS else 1012 if a=="Switch" else 1011 if len(a)==2 else 974 if a=="B" else 1001
def cell(a):
    if a in swap.ARMS:return (*swap.ARMS[a],"T")
    if len(a)==2:return (a[0],a[0],a[1])
    return None
def confirm_equal(z,w,a,k):
    assert z["current"]["info"]==w["current"]["info"]
    assert z["details"]["eval_hash"]==w["details"]["eval_hash"]
    if cell(a) is None or cell(k) is None:return
    if cell(a)[1:]!=cell(k)[1:]:return
    d,j=z["details"],w["details"]
    assert all(d[n]==j[n] for n in ("collect","targets","common","weighted","step_hash","assignment"))
    assert z["padded"]==w["padded"] and z["cost"]==w["cost"]

def main(tag,ms,ss,aa):
    study="1025";work=1025
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(g))==len(g) and g for g in (models,seeds,arms))
    files=[Path(__file__),swap.DOC,Path(swap.__file__),worker.D1,worker.D2,Path(worker.__file__),Path(worker.w10.__file__),
           Path(prev.__file__),u.DOC,u.f.DOC,Path(u.__file__),Path(deploy.__file__),Path(r.__file__),
           Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"]
    src={str(x.relative_to(st.ROOT)):st.sha(x) for x in files}
    b=u.p.benchmark(seeds[0]);xs=b["dev_eval"]
    info,flags=deploy.detector(b)
    bins={};cost={};counts={};fits=[]
    pairs=[("I","T"),("IT","TT"),("II","TT"),("II","IT"),("TI","TT"),("II","TI"),("IT","TI"),
           ("TakeI","TT"),("TakeT","TT"),("IT","TakeI"),("IT","TakeT"),("BaseI","BaseT"),
           ("Switch","T"),("KeepSwitch","TT"),("KeepSwitch","IT"),("KeepSwitch","Switch"),
           ("SwitchT","TT"),("KeepSwitch","SwitchT"),("TSwitch","TT"),("KeepSwitch","TSwitch")]
    pairs+=[(a,"B") for a in arms if a!="B"]
    pairs=[g for g in pairs if all(k in arms for k in g)]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};ys={}
        first=st.check(1000,m,s,"Grid",src)["tables"]["Four"]
        for a in arms:
            w=group(a);assert w in (974,1001,1011,1012,work)
            z=obs[a]=st.check(w,m,s,a,src)
            assert z["current"]["info"]==info
            metrics=ys[a]=r.metrics(z)
            for v,t in deploy.cells(metrics,flags).items():
                for policy in ("Retry","Filter","extra"):metrics[policy.lower()+v]=t[policy]
            metrics["retryX-C"]=metrics["retryX"]-metrics["retryC"]
            bins.setdefault(a,[]).append(metrics)
            if a=="B":continue
            data0=first if cell(a) is None else st.check(1010,m,s,cell(a)[1],src)["table"]
            if w==1025:
                assert (z["details"]["learner"],z["details"]["teacher"])==cell(a)[:2]
            d=z["details"];stats=d["collect"]
            assert stats==data0
            assert abs(z["cost"]["mass"]-stats["accepted"])<1.e-5
            assert z["cost"]["n"]==4*stats["covered"]
            name=m+"_"+s+"_"+a
            counts[name]=dict(observed={k:x for k,x in stats.items() if k!="grades"},
                        assigned=d["assignment"],weighted=d["weighted"],cells=d["common"],ids=d["targets"])
            cost[name]=dict(**z["cost"],**{k:z[k] for k in ("seconds","prep_train_s","padded","peak")},
                eval_input=sum(z[k]["inputs"] for k in ("current","legacy")),
                eval_output=sum(z[k]["outputs"] for k in ("current","legacy")))
        for a,k in itertools.combinations(arms,2):confirm_equal(obs[a],obs[k],a,k)
        for a,k in pairs:
            hi,lo=ys[a],ys[k]
            delta=r.transitions(hi,lo)
            for v in ("X","C","E","A","M"):
                for method in ("filter","retry","aligned"):
                    delta[v+"_vs_"+method]=hi[v]-lo[method+v]
            bins.setdefault(a+"-"+k,[]).append(delta)
        for prefix,A,B,C,D in [("","TT","TakeI","TakeT","IT"),("switch_","TT","TSwitch","SwitchT","KeepSwitch")]:
            if not all(t in arms for t in (A,B,C,D)):continue
            U,V,W,H=[ys[t] for t in (A,B,C,D)]
            weight={n:((W[n]-U[n])+(H[n]-V[n]))/2 for n in H}
            stream={n:((V[n]-U[n])+(H[n]-W[n]))/2 for n in H}
            interaction={n:(H[n]-W[n])-(V[n]-U[n]) for n in H}
            assert all(np.allclose(stream[n]+weight[n],H[n]-U[n]) for n in H)
            for k,g in [("weight",weight),("stream",stream),("interaction",interaction)]:
                bins.setdefault(prefix+k,[]).append(g)
        if all(t in arms for t in ("KeepSwitch","TT","Switch","T")):
            bins.setdefault("switch_evolution",[]).append({n:v-ys["TT"][n]-ys["Switch"][n]+ys["T"][n] for n,v in ys["T"].items()})
    masks=p.masks(xs)
    match=np.asarray([x["match"] for x in info],bool)
    masks.update(match=match,mismatch=~match)
    report={}
    for key,hist in bins.items():
        values=report[key]=p.all_panels(xs,p.combine(hist),masks,seed=work*10000+2026,subset=FOCUS)
        print(key,{k:round(values["all"]["levels"][k]["mean"],2) for k in ("X","C","E","D","joint")},flush=True)
    st.export(st.RESULTS/study/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,
            arms=arms,report=report,cost=cost,counts=counts))
if __name__=="__main__":main(*sys.argv[1:])
