"""Shift predictions learned on APIGen only. See notes/949_pre.md."""
from pathlib import Path
import json,os
import numpy as np
import cxstats as st
OUT=st.RESULTS/"949"
PILOT=st.RESULTS/"939"/"twoseed_full.json"
DOC=st.ROOT/"notes/949_pre.md"

def moves(y):
    assert y.ndim>=2 and y.shape[-1]==4
    d,f,r,l=np.moveaxis(y,-1,0)
    n=y.sum(-1)
    u=n[...,None]/4-y
    i=np.array([-1,1,1,-1])*((d*l-f*r)/np.maximum(1,n))[...,None]
    assert np.all(y+i>=-1e-8)
    assert np.allclose(i.sum(-1),0) and np.allclose(u.sum(-1),0)
    return dict(U=u,I=i)

def forecast(y,coefs):
    shifts=moves(y)
    return {a:dict(U=shifts["U"]*c["U"],I=shifts["I"]*c["I"],
                   zero=np.zeros_like(y,dtype=float),view=np.broadcast_to(c["view"],y.shape)) for a,c in coefs.items()}

def center(y):return y-y.mean(-1,keepdims=True)

def fit():
    assert st.sha(PILOT)=="fad6bd420cfbc3643a717eb98beb7279aea085ca00ea6fec00cd35eff90f1b07"
    src={str(p.relative_to(st.ROOT)):st.sha(p) for p in [PILOT,DOC,Path(__file__),Path(st.__file__)]}
    z=json.loads(PILOT.read_bytes())
    assert z["seeds"]==[93801,93802] and len(z["models"])==6
    y={k:[] for k in "BTIU"}
    for m in z["models"]:
        for seed in z["seeds"]:
            for arm in y:
                a=st.check(938 if arm=="B" else 939,m,seed,arm,src)
                if arm=="B":a=a["dev_eval"]
                y[arm].append(a["grades"]["strict"])
    y={k:np.concatenate(x).astype(float) for k,x in y.items()}
    assert y["B"].shape==(3072,4)
    shifts=moves(y["B"])
    coefs={}
    for arm in "UI":
        response=center(y[arm]-y["T"])
        fit={h:float((x*response).sum()/(x*x).sum()) for h,x in shifts.items()}
        fit["view"]=response.mean(0).tolist()
        coefs[arm]=fit
    estimates=forecast(y["B"],coefs)
    mses={}
    for arm,models in estimates.items():
        observed=center(y[arm]-y["T"])
        mses[arm]={m:float(np.mean((pred-observed)**2)) for m,pred in models.items()}
        print(arm,coefs[arm],mses[arm])
    st.export(OUT/"fit.json",dict(inputs=src,slope=coefs,apigen_mse=mses,job=os.environ["SLURM_JOB_ID"]))
if __name__=="__main__":fit()

