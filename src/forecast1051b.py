"""Forecast only from nine prior fits and a new single-trial history. No future grades."""
import os,sys,json,itertools,sqlite3,math
from pathlib import Path
import numpy as np
import report1030 as prior
import risk1051 as signals
from risk1051 import BASE,FUTURE,st,c,OUT,ROOT,hx,sha,read
FORECAST=OUT/"forecasts"
def pins():
    return c.pins([Path(__file__),Path(signals.__file__),signals.DOC,Path(st.__file__),
                   Path(prior.__file__),Path(prior.work.__file__),prior.work.DOC])
def load(m,s,src):
    c0=OUT/"inputs"/f"{m}_{s}.json"
    z=read(c0)
    assert (m,s)==(z["model"],z["seed"])
    assert z["pins"][str(Path(signals.__file__).relative_to(ROOT))]==sha(Path(signals.__file__))
    assert z["pins"][str(signals.DOC.relative_to(ROOT))]==sha(signals.DOC)
    src.update(c.pins([c0]))
    summary=st.check(1000,m,s,"Grid",src)
    assert summary["tables"]["One"]["accepted"]==z["inputs"]["accepted"]==z["counts"]["total"]
    rates=z["rates"]
    assert np.isclose(rates["Donor"],z["counts"]["Block"]["items"]/z["counts"]["total"])
    assert 0<=rates["Shown"]<=rates["Old"]<=rates["Invalid"]<=1 and rates["ApprovalGap"]<=1
    return z
def observed(m,s,src):
    z=load(m,s,src)
    ref=[];ys={};jobs=[]
    for a in ("Replay","Block"):
        name="One_"+a
        t=st.check(1030,m,s,name,src);d=t["details"]
        assert t["model"]==m and t["seed"]==s and t["arm"]==name
        assert d["collect"]["outputs_hash"]==z["inputs"]["out"]
        assert all(d["collect"][k]==v for k,v in z["counts"].items())
        assert d["moved"]==(0 if a=="Replay" else d["collect"]["Block"]["items"])
        ref.append([d[k] for k in ("eval_hash","version","original","order","collect","examples","targets","emitted_tokens")]+[t["cost"]])
        ys[a]=prior.features(t,name)
        jobs.append(read(c.dest(1030,m,s,name)/"checked.json")["gpu"])
    assert ref[0]==ref[1]
    scores={k:float(100*np.mean(ys["Block"][k]-ys["Replay"][k])) for k in ("X","C","D","alignedX","X_retry")}
    scores["X_vs_retry"]=float(100*np.mean(ys["Block"]["X"]-ys["Replay"]["X_retry"]))
    scores["Equal"]=(scores["X"]+scores["C"]+scores["D"])/3
    return scores,z,jobs

def calibrate(src):
    ys=[];xs=[]
    for m,s in BASE:
        y,x,_=observed(m,s,src)
        ys.append(y);xs.append(x["rates"])
    cols=sorted(ys[0]);names=sorted(xs[0])
    assert len(ys)==9 and set(BASE).isdisjoint(FUTURE)
    X=np.array([[x[k] for k in names] for x in xs])
    Y=np.array([[y[k] for k in cols] for y in ys])
    assert np.isfinite(X).all() and np.all((X*X).sum(0)>0)
    # Fixed reduction order and compensated sums keep hashes stable across CPU generations.
    slopes=np.array([[math.fsum(float(a)*float(b) for a,b in zip(x,y,strict=True))/
                       math.fsum(float(a)*float(a) for a in x) for y in Y.T] for x in X.T])
    assert np.isfinite(slopes).all()
    means={m:Y[[i for i,(j,_) in enumerate(BASE) if j==m]].mean(0) for m in sorted(set(m for m,t in BASE))}
    def tab(row):return {k:float(row[i]) for i,k in enumerate(cols)}
    canonical=dict(calibration=BASE,rates=xs,actual=ys,slopes={k:tab(slopes[i]) for i,k in enumerate(names)},
                   mean=tab(Y.mean(0)),by_model={m:tab(v) for m,v in means.items()})
    def apply(m,z):
        x=np.array([z["rates"][k] for k in names])
        pred={k:tab(x[i]*slopes[i]) for i,k in enumerate(names)}
        pred.update(Mean=tab(Y.mean(0)),Model=tab(means.get(m,Y.mean(0))),Zero=tab(np.zeros(len(cols))))
        return pred
    return canonical,apply
def forecast(m,s):
    assert (m,s) in FUTURE
    for a in ("One_Block","One_Replay"):assert not c.dest(1030,m,s,a).exists()
    # Disallow a queued or submitted target. Submission manifests are immutable.
    for path in (ROOT/"jobs").glob("cx*.json"):
        for row in read(path):
            args=row[3]
            if args[:4]==["src/exchange1030.py","run",m,s]:
                assert args[4] not in ("One_Block","One_Replay"),path
    src=pins()
    cal,fn=calibrate(src)
    z=load(m,s,src)
    pred=fn(m,z)
    print(m,s,pred["Old"],"mean",pred["Mean"],"model",pred["Model"],flush=True)
    st.export(FORECAST/f"{m}_{s}.json",dict(job=os.environ["SLURM_JOB_ID"],model=m,seed=s,pins=src,
                  calibration=cal,rates=z["rates"],predictions=pred))
def test():
    src=pins();cal,fn=calibrate(src)
    for m,s in BASE:
        y,x,_=observed(m,s,src);pred=fn(m,x)
        print(m,s,"x",round(y["X"],2),"old",round(x["rates"]["Old"],3),
              "estimate",round(pred["Old"]["X"],2),"equal",round(y["Equal"],2),flush=True)
    print("passed",len(BASE),"X mean",cal["mean"]["X"],flush=True)
if __name__=="__main__":{"test":test,"forecast":forecast}[sys.argv[1]](*sys.argv[2:])


