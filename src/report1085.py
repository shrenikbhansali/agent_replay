"""Verify the trajectories, exact reruns, per-batch exposure and final native executions."""
import sys,sqlite3,os,itertools,math
from pathlib import Path
import numpy as np
import report1079 as prev
import trace1085 as task
from report1079 import b,c,p,d,read,sha,hx,st
HERE=Path(__file__).resolve()
def paths(meta,trace):
    task.validate(trace,meta)
    cells=d.MAIN+d.GENERAL
    notes=meta["probe"]["pairs"]
    assert len(notes)==128 and all(tuple(t[3:])==cells[i%8] for i,t in enumerate(notes))
    assert [t[0] for t in notes]==["practice"]*64+["Dual"]*64
    keys=[t[2] for t in notes[::8]]
    assert len(set(keys))==16
    use={"A/B":[0,1,2,3],"A/C":[4,5],"B/C":[6,7]}
    use.update({"ABC"[i]+"ABC"[j]:[k] for k,(i,j) in enumerate(cells)})
    pts=meta["checkpoints"]
    z=np.stack([trace[str(t)] for t in pts]).reshape(len(pts),2,8,8,4)
    series={}
    for j,name in enumerate(("practice","Dual")):
        series[name]={}
        for group,ii in use.items():
            y=z[:,j][:,:,ii,:].reshape(len(pts),8*len(ii),4)
            series[name][group]=dict(n=8*len(ii),right=st.rounded(y[:,:,0].mean(1)),other=st.rounded(y[:,:,1].mean(1)),
                 logratio=st.rounded(y[:,:,2].mean(1)),first=st.rounded(y[:,:,3].mean(1)),
                 positive=st.rounded((y[:,:,2]>0).mean(1)),first_positive=st.rounded((y[:,:,3]>0).mean(1)))
    return dict(steps=pts,panels=series)
def audit(m,s,rule,arms,src):
    baseline,prior,h,raw=prev.artifacts(1067,m,s,"Strong_"+rule,src)
    initial,seal,h0,raw0=prev.artifacts(1079,m,s,rule+"_Identity",src)
    reverse,sback,h1,raw1=prev.artifacts(1079,m,s,rule+"_Reverse",src)
    assert seal["sig"]["initial"]==sback["sig"]["initial"]
    checks={};result={};pair={};zero={}
    for a in arms:
        arm=rule+"_"+a
        z,r,after,new=prev.artifacts(1085,m,s,arm,src)
        assert r["sig"]==task.context(m,s,arm)[-1]
        assert r["sig"]["initial"]==seal["sig"]["initial"]
        proof=read(c.dest(1085,m,s,arm)/"checked.json")
        path=c.folder(1085,m,s,arm,proof["gpu"])/"trace.json"
        assert r["trace"]==sha(path)
        src.update(c.pins([path]));trace=read(path)
        assert z["trace"]==hx(trace)
        assert z["padded"]==baseline["padded"] and z["cost"]==baseline["cost"]
        info=z["details"];n=z["cost"]["steps"]
        assert info["base"]==baseline["details"] and info["reference"]==prior["steps"]
        assert info["order"]==r["steps"] and info["batches"]==initial["details"]["batches"]
        assert info["index"]==task.indices(n,a) and info["eta"]==task.rates(n,a) and info["checkpoints"]==task.points(n)
        assert math.isclose(math.fsum(info["eta"]),math.fsum(task.rates(n,"Original")),rel_tol=1e-14)
        assert zero.setdefault("lookup",info["probe"])==info["probe"]
        if a in ("Original","Even","Rise"):assert info["order"]==prior["steps"]
        if a in ("Back","EvenBack","Yoked"):assert info["order"]==sback["steps"]
        key={"Yoked":"Original","EvenBack":"Even","Rise":"Back"}.get(a,a)
        assert pair.setdefault(key,info["exposure"])==info["exposure"]
        record=checks[a]=dict(adapter=after,exposure=info["exposure"],batches=info["batches"],order=info["order"],
                       seconds=z["seconds"],train=z["train"],initial_trace=hx(trace["0"]),path=paths(info,trace))
        if a in ("Original","Back"):
            href,ref=(h0,raw0) if a=="Original" else (h1,raw1)
            assert set(ref)==set(new) and all(len(new[k])==len(ref[k]) for k in new)
            record.update(same_adapter=after==href,same_generations=ref==new,
                   output_changes={k:sum(x!=y for x,y in zip(new[k],ref[k])) for k in new})
        result[a]=z
    assert len(set(pair.values()))==len(pair)
    return result,dict(traces=checks,initial=seal["sig"]["initial"],reference=prior["steps"],
                       original_agrees=h==h0 and raw==raw0,common_initial=len({t["initial_trace"] for t in checks.values()})==1)
def main(tag,mm,ss,aa):
    agents,seeds,arms=[t.split(",") for t in (mm,ss,aa)]
    assert all(t and len(set(t))==len(t) for t in (agents,seeds,arms)) and set(arms)<=set(task.ARMS)
    groups,ref=d.checked()
    src={**b.pins(),**c.pins([HERE,prev.HERE,task.HERE,task.DOC,task.order.HERE,task.order.DOC,prev.task.old.HERE,prev.task.old.DOC])}
    fits=[];checks={};bins={}
    pairs=[(a,"Original") for a in arms if a!="Original"]+[("EvenBack","Even"),("Back","Rise"),("Yoked","Back"),("EvenBack","Back"),("Rise","Yoked")]
    pairs=[(a,b0) for a,b0 in pairs if a in arms and b0 in arms]
    for m,s in itertools.product(agents,seeds):
        rule={"phi14":"I","ms24":"T"}[m]
        label=m+"_"+s;fits.append([m,s,rule])
        tables,check=audit(m,s,rule,arms,src)
        checks[label]=check
        print(label,check["common_initial"],[(a,v.get("same_adapter"),v.get("same_generations")) for a,v in check["traces"].items()],flush=True)
        b.evaluate(tables,bins,pairs)
    report=b.summaries(groups,bins)
    st.export(st.RESULTS/"1085"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,
           fits=fits,checks=checks,arms=arms,report=report))
if __name__=="__main__":main(*sys.argv[1:])
