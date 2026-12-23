"""Matched four-attempt and one-attempt selection reports with per-request checks."""
import os,sys,itertools
from pathlib import Path
import numpy as np
import report974 as r
import policy984 as deploy
from report974 import st,p,data
import selection1001 as u
BASE=("B","Human_Agreement","Human_Conflict","Human_Independent","AT")
FOCUS=r.FOCUS+["any","retryX","retryE","retryC","extraX","retryX-C"]
def check_equal(z,w,a,k):
    assert z["details"]["eval_hash"]==w["details"]["eval_hash"]
    if a in BASE or k in BASE:return
    d,j=z["details"],w["details"]
    mode,h=u.split(a);mode2,l=u.split(k)
    if mode!=mode2:return
    assert all(d[n]==j[n] for n in ("collect","targets","common"))
    assert z["padded"]==w["padded"]
    assert all(np.isclose(z["cost"][n],w["cost"][n],rtol=1.e-8) for n in z["cost"] if n!="nonzero")
    if frozenset((h,l)) in ({"I","T"},{"Cross","Aligned"}) and mode=="Four":
        for n,y in zip(["T","I"],[1,0]):
            if n not in (h,l):continue
            t=d if h==n else j
            assert abs(t["assignment"]["diagonal"]-t["collect"]["diagonal" if y else "diagonal_i"])<1e-5
        assert all(abs(d["weighted"][k]-j["weighted"][k])<1.e-5 for k in d["weighted"])
        a0,t0=[np.asarray(info["assignment"]["mass"]).reshape(2,2) for info in (d,j)]
        assert all(np.allclose(a0.sum(i),t0.sum(i)) for i in (0,1))

def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(q))==len(q) and q for q in (models,seeds,arms))
    files=[Path(__file__),u.DOC,u.f.DOC,Path(u.__file__),Path(deploy.__file__),Path(r.__file__),
           Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"]
    src={str(x.relative_to(st.ROOT)):st.sha(x) for x in files}
    b=u.p.benchmark(seeds[0]);xs=b["dev_eval"]
    info,flags=deploy.detector(b)
    bins={};cost={};counts={};fits=[]
    pairs=[]
    for high,low in [("I","T"),("U","T"),("U","I"),("Menu","T"),("Menu","I"),("U","Menu"),
                     ("Cross","Aligned"),("Cross","T"),("T","Aligned"),("I","Aligned"),("U","Aligned"),
                     ("Cross","U"),("Cross","I"),("Cross","Menu"),("Menu","Aligned")]:
        pairs.extend((v+high,v+low) for v in ("","One","New","Past"))
    pairs.extend((a,k) for a in arms if a not in BASE for k in BASE)
    pairs=[(a,k) for a,k in pairs if a in arms and k in arms]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};ys={}
        collect=st.check(1000,m,s,"Grid",src)
        for a in arms:
            z=obs[a]=st.check(974 if a in BASE else 1001,m,s,a,src)
            assert z["current"]["info"]==info
            metrics=ys[a]=r.metrics(z)
            for v,t in deploy.cells(metrics,flags).items():
                for policy in ("Retry","Filter","extra"):metrics[policy.lower()+v]=t[policy]
            metrics["retryX-C"]=metrics["retryX"]-metrics["retryC"]
            bins.setdefault(a,[]).append(metrics)
            if a not in BASE:
                d=z["details"];stats=d["collect"]
                assert stats==collect["tables"][u.split(a)[0]]
                assert abs(z["cost"]["mass"]-stats["accepted"])<1.e-5
                assert z["cost"]["n"]==4*stats["covered"]
                name=m+"_"+s+"_"+a
                counts[name]=dict(
                        observed={k:x for k,x in stats.items() if k!="grades"},assigned=d["assignment"],
                        weighted=d["weighted"],cells=d["common"],ids=d["targets"])
                cost[name]=dict(**z["cost"],**{k:z[k] for k in ("seconds","prep_train_s","padded","peak")},
                        eval_input=sum(z[k]["inputs"] for k in ("current","legacy")),
                        eval_output=sum(z[k]["outputs"] for k in ("current","legacy")))
        for a,k in itertools.combinations(arms,2):check_equal(obs[a],obs[k],a,k)
        for a,k in pairs:
            hi,lo=ys[a],ys[k]
            delta=r.transitions(hi,lo)
            for v in ("X","C","E","A","M"):
                for method in ("filter","retry","aligned"):
                    delta[v+"_vs_"+method]=hi[v]-lo[method+v]
            bins.setdefault(a+"-"+k,[]).append(delta)
    masks=p.masks(xs)
    match=np.asarray([x["match"] for x in info],bool)
    masks.update(match=match,mismatch=~match)
    report={}
    for key,hists in bins.items():
        y=p.combine(hists)
        values=report[key]=p.all_panels(xs,y,masks,seed=10012026,subset=FOCUS)
        print(key,{k:round(values["all"]["levels"][k]["mean"],2) for k in FOCUS},flush=True)
    st.export(st.RESULTS/"1001"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
           report=report,cost=cost,counts=counts))
if __name__=="__main__":main(*sys.argv[1:])
