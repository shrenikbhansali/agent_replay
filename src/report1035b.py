"""Compare two teachers on exactly the same new successes, split association and margins."""
import os,sys,itertools,sqlite3
from pathlib import Path
import numpy as np
from fractions import Fraction
import common1035 as worker
def exact_mass(a,streams,j):
    # Sum per-item allocations as rationals to validate the floating sum over fractional rows.
    total=[Fraction(0)]*4
    for t,i in zip(streams["T"]["grades"],streams["I"]["grades"],strict=True):
        if not sum(t) or not sum(i):continue
        chosen=t if a[-1]=="T" else i
        other=(i if a[-1]=="T" else t) if a[1:-1]=="Menu" else chosen
        w=[Fraction(x,sum(chosen)) for x in chosen]
        if a[1:-1]!="Log":
            cols=[Fraction(sum(other[b::2]),sum(other)) for b in range(2)]
            w=[sum(w[2*c:2*c+2])*cols[b] for c in range(2) for b in range(2)]
        assert sum(w)==1 and min(w)>=0
        total=[u+v for u,v in zip(total,w,strict=True)]
    assert sum(total)==j["n"]
    assert max(abs(float(u)-v) for u,v in zip(total,j["mass"],strict=True))<1.e-10
    return int(sum(total))
import report1030 as prior
from report1030 import st,p,data

def verify(obs,worker_streams):
    logs={};shared=None
    for a,z in obs.items():
        assert a in worker.ARMS
        j=z["details"];bill=z["cost"]
        keys=("collect","n","common","targets","keys","responses","eval_hash","version")
        sig=[j[k] for k in keys]+[exact_mass(a,worker_streams,j)]+[bill[k] for k in ("n","inp","out","steps")]+[z["padded"]]
        if shared is None:shared=sig
        assert shared==sig
        assert j["student"]==a[0] and j["collector"]==a[-1]
        assert all(j["collect"][t]["table"]==worker.hx(table) for t,table in worker_streams.items())
        assert abs(j["n"]-bill["mass"])<1.e-10 and bill["n"]==4*j["n"]
        assert j["n"]==sum(bool(sum(t))*bool(sum(i)) for t,i in zip(*[g["grades"] for g in worker_streams.values()],strict=True))
        assert np.isclose(sum(j["mass"]),j["n"])
        if a[1:-1]=="Log": assert j["missed"]==0.
        other=a[0]+"Ind"+a[-1]
        if a[1:-1]=="Log" and other in obs:assert obs[other]["details"]["weighted"]==j["weighted"]
        k="T"+a[1:]
        if k in obs:assert j["step_hash"]==obs[k]["details"]["step_hash"]
        logs[a]=dict(**j,seconds=z["seconds"],train=z["prep_train_s"],peak=z["peak"],padded=z["padded"],cost=bill)
    return logs

def split(y):
    pairs=[]
    for h in "TI":
        lt,li,qt,qi,mt,mi=(h+s for s in ("LogT","LogI","IndT","IndI","MenuT","MenuI"))
        for a,b in [(li,lt),(qi,qt),(qt,lt),(li,qi),(qi,li),(qt,mt),(qi,mt),(mt,qt),(mi,qt),(qi,mi)]:
            if a in y and b in y:pairs.append((a,b))
        if all(a in y for a in (lt,li,qt,qi)):
            assoc=y[h+"Pairing"]={k:(v-y[lt][k])+(y[li][k]-y[qi][k]) for k,v in y[qt].items()}
            assert all(np.allclose(v+y[qi][k]-y[qt][k],y[li][k]-y[lt][k]) for k,v in assoc.items())
        if all(a in y for a in (qt,qi,mt,mi)):
            y[h+"MenuEffect"]={k:.5*(v-y[qt][k]+y[qi][k]-y[mt][k]) for k,v in y[mi].items()}
            y[h+"ExampleEffect"]={k:.5*(v-y[qt][k]+y[qi][k]-y[mi][k]) for k,v in y[mt].items()}
            y[h+"Interaction"]={k:v-y[mt][k]-y[mi][k]+y[qt][k] for k,v in y[qi].items()}
    for a,b in pairs:
        diff={k:v-y[b][k] for k,v in y[a].items()}
        for t in "XE":
            diff[t+"_vs_filter"]=y[a][t]-y[b]["F"]
            diff[t+"_vs_retry"]=y[a][t]-y[b][t+"_retry"]
        y[a+"-"+b]=diff
    return y

def main(tag,ms,ss,aa):
    models,seeds,arms=[x.split(",") for x in (ms,ss,aa)]
    assert all(v and len(set(v))==len(v) for v in (models,seeds,arms))
    src=worker.c.pins([Path(__file__),Path(worker.__file__),worker.DOC,Path(worker.lit.__file__),worker.lit.DOC,
                       Path(st.__file__),Path(p.__file__),Path(prior.__file__),data.OUT/"checked.json"])
    xs=worker.p.benchmark(seeds[0])["dev_eval"];clusters=[x["dialogue"] for x in xs]
    assert len(clusters)==730 and len(set(clusters))==320
    fits=[];bills={};bins={}
    for m,s in itertools.product(models,seeds):
        fits.append([m,s]);key=m+"_"+s
        obs={a:st.check(1035,m,s,a,src) for a in arms}
        teachers={t:st.check(1010,m,s,t,src)["table"] for t in "TI"}
        bills[key]=verify(obs,teachers)
        y=split({k:prior.features(z,"x_y") for k,z in obs.items()})
        for k,v in y.items():bins.setdefault(k,[]).append(v)
    report={}
    for k,x in bins.items():
        out=report[k]=p.batch(clusters,np.ones(len(clusters),bool),p.combine(x),seed=10352026)
        print(k,{k0:round(out["levels"][k0]["mean"],2) for k0 in ("X","C","E","D","XC")},flush=True)
    st.export(st.RESULTS/"1035"/(tag+".json"),dict(job=os.environ["SLURM_JOB_ID"],pins=src,fits=fits,arms=arms,
                    report=report,bills=bills))
if __name__=="__main__":main(*sys.argv[1:])

