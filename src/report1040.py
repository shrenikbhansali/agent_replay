"""Online routing, calibration of the effort and fixed-prefix diagnostics."""
from pathlib import Path
import sys,os,itertools,sqlite3
import numpy as np
import feedback1040 as worker
import report1038 as base
from report1038 import agent,stats,st

def extraction(z,a):
    y=base.extract(z)
    if a in worker.ARMS:
        d=np.asarray(z["mid"])
        assert d.shape==(410,4,3) and np.isin(d,[0,1]).all()
        assert np.array_equal(d[:,:,0],d[:,:,1]*(1-d[:,:,2]))
        for j,metric in enumerate(("hit","method","wrong")):
            y["mid/"+metric]=d[:,:,j].mean(1)
        y["mid"]=d[:,:,0].reshape(410,2,2).min(2).mean(1)
        y["progress"]=y["X"]-y["mid"]
    return y

def exposure(chunks):
    out={}
    for field in ("source","pwin","recombined","credit"):
        d=np.asarray([x[field] for x in chunks])
        n=d.sum(1)
        share=float((d[:,0]+d[:,3]).sum()/n.sum()) if n.sum()>1.e-9 else None
        rec=np.stack([worker.independent(row) for row in d]) if field!="credit" else None
        excess=None if rec is None or share is None else float(share-(rec[:,0]+rec[:,3]).sum()/n.sum())
        out[field]=dict(mass=float(n.sum()),coverage=int(sum(n>1.e-9)),matching=share,excess=excess,
              by_cell=d.mean(0).tolist(),cross=float(d[:,1:3].mean()),aligned=float(d[:,[0,3]].mean()))
    return out
def prove(obs):
    common=None;cost={};trajectory={}
    for a,z in obs.items():
        if common is None:common=z["details"]["eval"]
        assert z["details"]["eval"]==common
        cost[a]=dict(peak=z["peak"],seconds=z["seconds"])
        if a not in worker.ARMS:continue
        assert z["details"]==obs[next(k for k in obs if k in worker.ARMS)]["details"]
        record=z["record"]
        assert record["attempts"]==(0 if a in ("Exact","ExactI","Supervised") else 1652 if a.endswith("1") else 6608)
        assert record["gradient_err"]<3.e-7
        assert record["loss_err"]<1.e-4
        items=record["chunks"]
        assert sorted(x["i"] for x in items)==list(range(413))
        assert worker.hx([x["i"] for x in items])==z["details"]["order"]
        hist=trajectory[a]={}
        for k,sample in [("all",items)]+[("quarter"+str(n+1),[items[i] for i in jj]) for n,jj in enumerate(np.array_split(np.arange(413),4))]:
            hist[k]=exposure(sample)
        cost[a].update({k:v for k,v in record.items() if k!="chunks"})
        cost[a].update(inp=z["details"]["practice"]["inp"],pad=z["details"]["pad"],train_mid=z["prep_train_mid_s"])
    return cost,trajectory

def main(tag,mm,ss,aa):
    models,seeds,arms=[q.split(",") for q in (mm,ss,aa)]
    assert all(x and len(x)==len(set(x)) for x in (models,seeds,arms))
    assert all(a in worker.ARMS or a in ("B","T","I","Switch","U") for a in arms)
    pins=worker.c.pins([worker.DOC,Path(worker.__file__),Path(__file__),Path(base.__file__),Path(agent.__file__),
                 agent.DOC,Path(stats.__file__),Path(st.__file__),agent.p.data.OUT/"checked.json"])
    xs=agent.followups(agent.p.benchmark(seeds[0]),False)
    fits=[];cost={};history={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        obs={a:st.check(1040 if a in worker.ARMS else 1038 if a=="B" else 1039,m,s,a,pins) for a in arms}
        assert all(z["eval"]["ids"]==[x["key"] for prev,x in xs] for z in obs.values())
        cost[key],history[key]=prove(obs)
        y={a:extraction(z,a) for a,z in obs.items()}
        pairs=[("Recombine","PG"),("Recombine1","PG1"),("PG","PG1"),("Recombine","Recombine1"),
              ("ExactI","Exact"),("Recombine","LOO"),("LOO","PG"),("Recombine","Uniform"),
              ("Recombine","ExactI"),("Exact","PG"),("ExactI","PG"),("Recombine","Supervised"),("PG","T"),("Recombine","I")]
        pairs+=[(a,"B") for a in arms if a!="B"]
        for a,b in pairs:
            if a in arms and b in arms:y[a+"-"+b]={k:v-y[b][k] for k,v in y[a].items() if k in y[b]}
        for k,v in y.items():bins.setdefault(k,[]).append(v)
    result=base.report(bins,xs,10402026)
    st.export(st.RESULTS/"1040"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=pins,fits=fits,
                 arms=arms,cost=cost,practice=history,report=result))
if __name__=="__main__":main(*sys.argv[1:])
