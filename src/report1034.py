"""Explicit comparison of first-pass difficulty at equal agreement, and its converse."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
import balance1034 as worker
import report1030 as prior
from report1030 import st,p,data
def source(a):
    if a in worker.ARMS:return 1034
    assert a in ("B","T","I","Switch","U")
    return prior.study(a)
def compare(arms):
    pairs=list(worker.PAIRS)+[("I","T"),("Switch","T")]
    for a in arms:
        if a in worker.ARMS:pairs.extend((a,b) for b in ("I","T","Switch","B"))
    return [(a,b) for a,b in pairs if a in arms and b in arms]

def verify(obs,sc):
    ref=sc["details"];nll=np.array(sc["loss"],float)
    share=sc["analysis"]["I"]["agreement"]
    shifts={};cost={}
    for a,z in obs.items():
        if a=="B":continue
        d,bill=z["details"],z["cost"]
        assert z["padded"]==sc["padded"]
        for key in ("common","collect","targets"):assert d[key]==ref[key]
        for key in ("n","inp","out","steps","mass"):assert np.isclose(bill[key],ref["bill"][key])
        if a=="T":assert d["step_hash"]==ref["step_hash"]
        if a not in worker.ARMS:continue
        info=d["exposure"]
        assert bill["nonzero"]==d["collect"]["support_i"]
        assert all(np.isclose(v,ref["weighted"][k]) for k,v in d["weighted"].items())
        assert np.isclose(info["agreement"],info["share_delta"]+share)
        assert np.isclose(info["loss"],sc["analysis"]["I"]["step_mean"]+info["loss_delta"])
        assert info["eligible"]==sc["analysis"]["eligible"] and nll.shape==(ref["collect"]["covered"],4)
        cost[a]=dict(**bill,padded=z["padded"],exposure=info,seconds=z["seconds"],prep_train_s=z["prep_train_s"])
    for a,b in worker.PAIRS:
        if a not in cost or b not in cost:continue
        x,y=[cost[t]["exposure"] for t in (a,b)]
        assert np.allclose(np.array(x["coeff"])+np.array(y["coeff"]),0)
        assert obs[a]["details"]["eval_hash"]==obs[b]["details"]["eval_hash"]
        d0=shifts[a+"-"+b]=dict(agreement=x["agreement"]-y["agreement"],loss=x["loss"]-y["loss"],
                              global_loss=x["raw_loss"]-y["raw_loss"],active=x["active_steps"],total=x["steps"],
                              d_max=float(np.max(np.abs(np.array(x["init"])-np.array(y["init"])))))
        if a=="MoreConflict":assert d0["d_max"]<2e-8 and d0["agreement"]<1.e-8
        if a=="Hard":assert abs(d0["agreement"])<1.e-8 and d0["loss"]>-1.e-8
        if a=="GlobalConflict":assert abs(d0["global_loss"])<1.e-8 and d0["agreement"]<1e-8
    return cost,shifts

def main(tag,ms,ss,aa):
    models,seeds,arms=[q.split(",") for q in (ms,ss,aa)]
    assert all(len(x)==len(set(x)) and x for x in (models,seeds,arms))
    src=worker.c.pins([Path(__file__),Path(worker.__file__),worker.DOC,Path(worker.r0.__file__),worker.r0.DOC,
                       Path(st.__file__),Path(p.__file__),Path(prior.__file__),data.OUT/"checked.json"])
    xs=worker.p.benchmark(seeds[0])["dev_eval"];clusters=[x["dialogue"] for x in xs]
    assert len(clusters)==730 and len(set(clusters))==320
    fits=[];bills={};shifts={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        obs={a:st.check(source(a),m,s,a,src) for a in arms}
        sc=st.check(1033,m,s,"NLL",src)
        bills[key],shifts[key]=verify(obs,sc)
        print(key,shifts[key],flush=True)
        y={k:prior.features(z,"x_y" if k in worker.ARMS else k) for k,z in obs.items()}
        for a,b in compare(arms):
            diff={n:t-y[b][n] for n,t in y[a].items()}
            for t in "XE":
                diff[t+"_vs_filter"]=y[a][t]-y[b]["F"]
                diff[t+"_vs_retry"]=y[a][t]-y[b][t+"_retry"]
            y[a+"-"+b]=diff
        for k,u in y.items():bins.setdefault(k,[]).append(u)
    report={}
    for k,x in bins.items():
        out=report[k]=p.batch(clusters,np.ones(len(clusters),bool),p.combine(x),seed=10342026)
        print(k,{k0:round(out["levels"][k0]["mean"],2) for k0 in ("X","C","E","D","XC")},flush=True)
    st.export(st.RESULTS/"1034"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
                    report=report,bills=bills,shifts=shifts))
if __name__=="__main__":main(*sys.argv[1:])
