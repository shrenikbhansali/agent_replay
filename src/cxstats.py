"""Paired development estimates, with cluster and fit variation kept separate."""
import json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results/program"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def check(study,model,seed,arm,pins):
    d=RESULTS/str(study)/model/str(seed)/arm
    p=d/"checked.json"
    x=json.loads(p.read_bytes())
    s=d/"summary.json"
    assert sha(s)==x["summary"]
    pins[str(p.relative_to(ROOT))]=sha(p)
    pins[str(s.relative_to(ROOT))]=x["summary"]
    return json.loads(s.read_bytes())

def export(p,obj):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:
        json.dump(obj,f,sort_keys=True,allow_nan=False,indent=1)
        f.write("\n")
    print(p,sha(p))

def rounded(x):
    return np.round(np.asarray(x,dtype=float),5).tolist()

class Paired:
    """Average over matched seeds first. Pairs and arms travel together in a cluster draw."""
    def __init__(self,clusters,mask=None,seed=9372026,b=10000):
        mask=np.ones(len(clusters),bool) if mask is None else np.asarray(mask,dtype=bool)
        assert mask.ndim==1 and mask.sum()>0
        self.mask=mask
        labels,indices=np.unique(np.asarray(clusters)[mask],return_inverse=True)
        self.labels=labels
        ids=(indices[:,None]==np.arange(len(labels))).astype(float)
        self.group=ids
        # Rows with zero included requests are never sampled. Estimates weight
        # by requests, including in resamples, even when tool sizes vary.
        draws=np.random.default_rng(seed).multinomial(len(labels),np.ones(len(labels))/len(labels),size=b)
        self.w=draws/(draws@ids.sum(0))[:,None]
        self.info=dict(n=int(mask.sum()),clusters=len(labels),rng=seed,reps=b)

    def __call__(self,x):
        x=np.atleast_2d(np.asarray(x,dtype=float))
        assert x.ndim==2 and x.shape[-1]==len(self.mask)
        x=x[:,self.mask]*100.
        assert np.isfinite(x).all()
        sums=x.mean(0)@self.group
        dist=self.w@sums
        return dict(mean=rounded(x.mean()),by_fit=rounded(x.mean(1)),lo=rounded(np.quantile(dist,.025)),
                    hi=rounded(np.quantile(dist,.975)),equal_cluster=rounded((sums/self.group.sum(0)).mean()))

    def ratio(self,a,b):
        a,b=(np.atleast_2d(np.asarray(x,dtype=float))[:,self.mask] for x in (a,b))
        assert a.shape==b.shape and (a<=b).all() and b.sum()>0
        x,y=(self.w@(q.mean(0)@self.group) for q in (a,b))
        dist=100*x[y>0]/y[y>0]
        return dict(mean=rounded(100*a.sum()/b.sum()),n=int(b.sum()),lo=rounded(np.quantile(dist,.025)),
                    hi=rounded(np.quantile(dist,.975)),usable=int((y>0).sum()))

