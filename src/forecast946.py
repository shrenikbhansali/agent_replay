"""Freeze opportunity scores before outcomes. See 946_pre.md."""
import sys,os
from pathlib import Path
import numpy as np
import cxstats as st
import dialog942 as dialogue
ROOT=st.ROOT
OUT=st.RESULTS/"946"
CALS=st.RESULTS/"939/pilot.json"
PANEL=["o37","gr8","olmo7","olmo13","o332"]
CONTRASTS=("U-T","I-T")
SLOPES=OUT/"slopes.json"
def pins():
    return {str(f.relative_to(ROOT)):st.sha(f) for f in
            [Path(__file__),Path(st.__file__),ROOT/"notes/946_pre.md",CALS]}

def rates(y,pair):
    d,f,r,l=y.astype(float).T
    n=d+f+r+l
    if pair=="U-T":added=(1-d)*n/4
    elif pair=="I-T":added=(1-d)*f*r/np.maximum(n,1)
    else:raise ValueError(pair)
    signals=dict(added=added,recoverable=(1-d)*(n>0),errors=1-d,gap=l-d,assisted=(1-d)*l,
                 mixed=(n>0)&(n<4),constant=np.ones(len(y)))
    return {k:float(100*q.mean()) for k,q in signals.items()}

def fit():
    assert st.sha(CALS)=="21df95c4f85ed97097ffed1ecbb49b221862fe9a320de840d7e88f85df3f9478"
    import json
    old=json.loads(CALS.read_bytes());source=pins()
    assert old["seeds"]==[93801] and set(old["models"])=={"o37","olmo7","olmo13","gr8","zd"}
    hist=[]
    for m in old["models"]:
        z={a:st.check(938 if a=="B" else 939,m,93801,a,source) for a in ("B","T","I","U")}
        hist.append(z)
    score={};slopes={}
    for pair in CONTRASTS:
        high,low=pair.split("-")
        samples=[]
        for m,z in zip(old["models"],hist,strict=True):
            q=rates(np.asarray(z["B"]["wave1"]["grades"]["strict"]),pair)
            y=100*(np.array(z[high]["grades"]["strict"])[:,0]-np.array(z[low]["grades"]["strict"])[:,0]).mean()
            assert abs(y-old["reports"][m]["all"]["levels"][pair]["D"]["mean"])<1e-5
            samples.append(dict(model=m,y=y,x=q))
        score[pair]=samples
        coefs={}
        for name in samples[0]["x"]:
            x=np.array([r["x"][name] for r in samples]);a=np.array([r["y"] for r in samples])
            coefs[name]=float(x@a/(x@x))
        slopes[pair]=coefs
        print(pair,coefs,flush=True)
    st.export(SLOPES,dict(inputs=source,job=os.environ["SLURM_JOB_ID"],samples=score,slopes=slopes))

def predict(m,seed):
    import json
    assert m in PANEL
    # This script never reads any 944 result. Block pre-update tags if that arm exists.
    assert not any((st.RESULTS/"944"/m/str(seed)/arm/"checked.json").exists() for arm in ("T","I","U"))
    src=pins()
    cal=json.loads(SLOPES.read_bytes())
    assert all(cal["inputs"][k]==v for k,v in src.items())
    src[str(SLOPES.relative_to(ROOT))]=st.sha(SLOPES)
    src[str((dialogue.OUT/"checked.json").relative_to(ROOT))]=st.sha(dialogue.OUT/"checked.json")
    train=dialogue.verified()["wave1"]
    labels=np.array([x["service"] for x in train])
    y=np.asarray(st.check(943,m,seed,"B",src)["wave1"]["grades"]["strict"])
    assert y.shape==(733,4)
    splits={"all":np.ones(len(y),bool),**{k:(labels==k) for k in dialogue.SERVICES}}
    estimates={}
    for pair in CONTRASTS:
        estimates[pair]={}
        for tag,mask in splits.items():
            q=rates(y[mask],pair)
            pred={k:v*cal["slopes"][pair][k] for k,v in q.items()}
            estimates[pair][tag]=dict(rates=q,predictions=pred,n=int(mask.sum()))
        print(m,seed,pair,"D gain pp",st.rounded(estimates[pair]["all"]["predictions"]["added"]),flush=True)
    st.export(OUT/m/(str(seed)+".json"),dict(inputs=src,job=os.environ["SLURM_JOB_ID"],model=m,seed=seed,
            estimates=estimates))
if __name__=="__main__":
    {"fit":fit,"predict":predict}[sys.argv[1]](*sys.argv[2:])

