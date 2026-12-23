"""End-to-end contrasts in verified second rounds and first-round fixed-support switches."""
from pathlib import Path
import os,sys,itertools
import numpy as np
import update1011 as worker
import report1001 as prev
from report1001 import r,st,p,data,deploy,u,FOCUS

def group(a):
    return (1012 if a in worker.SWITCH else 1011 if len(a)==2 else 974 if a=="B" else 1001)
def confirm_equal(z,w,a,k):
    assert z["current"]["info"]==w["current"]["info"]
    assert z["details"]["eval_hash"]==w["details"]["eval_hash"]
    dd,gg=group(a),group(k)
    if "B" in (a,k):return
    if (1011 in (dd,gg)) and (dd!=gg or a[0]!=k[0]):return
    d,j=z["details"],w["details"]
    assert all(d[n]==j[n] for n in ("collect","targets","common"))
    assert z["padded"]==w["padded"] and set(z["cost"])==set(w["cost"])
    for t in z["cost"]:
        if t=="nonzero" and any((g==1011 and v[1]!="T") or v in ("I","U","Spread") for g,v in ((dd,a),(gg,k))):continue
        assert np.isclose(z["cost"][t],w["cost"][t],rtol=1.e-8)
    if a.endswith("U") or k.endswith("U"):return
    assert all(np.isclose(d["weighted"][t],j["weighted"][t],rtol=1.e-8) for t in d["weighted"])
    ab,cd=[np.asarray(t["assignment"]["mass"]).reshape(2,2) for t in (d,j)]
    assert all(np.allclose(ab.sum(i),cd.sum(i)) for i in (0,1))
def main(study,tag,ms,ss,aa):
    work=int(study)
    assert work in (1011,1012)
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(set(g))==len(g) and g for g in (models,seeds,arms))
    files=[Path(__file__),worker.D1,worker.D2,Path(worker.__file__),Path(worker.w10.__file__),
           Path(prev.__file__),u.DOC,u.f.DOC,Path(u.__file__),Path(deploy.__file__),Path(r.__file__),
           Path(st.__file__),Path(p.__file__),data.OUT/"checked.json"]
    src={str(x.relative_to(st.ROOT)):st.sha(x) for x in files}
    b=u.p.benchmark(seeds[0]);xs=b["dev_eval"]
    info,flags=deploy.detector(b)
    bins={};cost={};counts={};fits=[]
    pairs=[("I","T"),("U","T"),("U","I"),("II","TT"),("TI","TT"),("II","IT"),("IT","TT"),("II","TI"),
           ("IT","TI"),("UU","TT"),("UU","II"),("TI","T"),("IT","I"),("II","I"),("TT","T"),("UU","U"),
           ("Switch","T"),("Switch","I"),("Switch","U"),("Switch","Spread"),("Switch","Half"),("Spread","T"),
           ("Half","T"),("Spread","Half"),("Spread","I"),("Half","I")]
    pairs+=[(a,"B") for a in arms if a!="B"]
    pairs=[g for g in pairs if all(k in arms for k in g)]
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);obs={};ys={}
        first=st.check(1000,m,s,"Grid",src)["tables"]["Four"]
        for a in arms:
            w=group(a);assert w in (974,1001,work)
            z=obs[a]=st.check(w,m,s,a,src)
            assert z["current"]["info"]==info
            metrics=ys[a]=r.metrics(z)
            for v,t in deploy.cells(metrics,flags).items():
                for policy in ("Retry","Filter","extra"):metrics[policy.lower()+v]=t[policy]
            metrics["retryX-C"]=metrics["retryX"]-metrics["retryC"]
            bins.setdefault(a,[]).append(metrics)
            if a=="B":continue
            data0=first if w!=1011 else st.check(1010,m,s,a[0],src)["table"]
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
        for key,(a,lo,g,h) in {"evolution":("II","TT","I","T"),"interaction":("II","IT","TI","TT")}.items():
            if all(t in arms for t in (a,lo,g,h)):
                bins.setdefault(key,[]).append({n:v-ys[lo][n]-ys[g][n]+ys[h][n] for n,v in ys[a].items()})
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
