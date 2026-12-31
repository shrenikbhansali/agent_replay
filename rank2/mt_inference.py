"""Shared component simulation and delete-one inference for the fixed WMT panel."""
import numpy as np
from rank2.mt_eval import normalize
from dataclasses import dataclass

SEED=2026123101
DRAWS=16384
def interval(x,alpha=.05):
    return np.quantile(x,[alpha/2,1-alpha/2],axis=0).tolist()
def limits(x):
    return [float(np.min(x)),float(np.max(x))]

class Resampling:
    def __init__(self,data,draws=DRAWS,seed=SEED):
        self.groups=np.unique(np.concatenate([d.groups for d in data.values()]))
        self.exp=np.random.default_rng(seed).exponential(size=(draws,len(self.groups)))
    def view(self,d,w):
        assert np.all(w>0) and abs(w.sum()-1)<1.e-10
        g,i=np.unique(d.groups,return_inverse=True)
        idx=np.searchsorted(self.groups,g)
        assert len(idx)>1 and np.array_equal(self.groups[idx],g)
        return View(w,i,idx,self)

@dataclass
class Estimate:
    value:np.ndarray
    draw:np.ndarray
    influence:np.ndarray
    deletion:np.ndarray
    def __add__(self,b):
        return Estimate(*(x+y for x,y in zip(self.cols(),b.cols())))
    def __sub__(self,b):
        return Estimate(*(x-y for x,y in zip(self.cols(),b.cols())))
    def __mul__(self,x):
        return Estimate(*(v*x for v in self.cols()))
    def __getitem__(self,key):
        return Estimate(*(v[...,key] for v in self.cols()))
    def cols(self):
        return self.value,self.draw,self.influence,self.deletion
    def brief(self):
        assert self.value.ndim==0
        return dict(value=float(self.value),ci=interval(self.draw),se=float(self.draw.std(ddof=1)),
                    influence_se=float(np.linalg.norm(self.influence)),delete=limits(self.deletion))
    def full(self):
        out=self.brief();out['family']=interval(self.draw,.0125)
        return out

def average(items):
    first,*rest=items
    return sum(rest,first)*(1./len(items))

class View:
    def __init__(self,w,ix,idx,base):
        self.w=w;self.ix=ix;self.ids=idx;self.total=len(base.groups)
        self.mass=np.bincount(ix,weights=w)
        self.bootstrap=normalize(base.exp[:,idx]*self.mass[None])
    def reduce(self,x):
        x=np.asarray(x,dtype=float)
        assert x.ndim in [1,2] and np.isfinite(x).all() and len(x)==len(self.w)
        if x.ndim==1:return self.reduce(x[:,None])[0]
        g=np.zeros((len(self.ids),x.shape[1]))
        np.add.at(g,self.ix,x*self.w[:,None])
        point=g.sum(0)
        draw=self.bootstrap@(g/self.mass[:,None])
        ctr=g-self.mass[:,None]*point
        influence=np.zeros((self.total,x.shape[1]))
        influence[self.ids]=ctr*np.sqrt(len(g)/(len(g)-1))
        deletion=np.broadcast_to(point,influence.shape).copy()
        deletion[self.ids]-=ctr/(1-self.mass[:,None])
        assert np.allclose(point,self.w@x,atol=1e-11,rtol=0)
        return Estimate(point,draw,influence,deletion)

def field(x,names):
    return {k:x[i].brief() for i,k in enumerate(names)}

def forecast(y,v):
    x=np.array([u['truth'] for u in y])
    a=np.array([u['change'] for u in y],bool)
    z=np.array([u['gain'][v] for u in y])
    assert np.max(np.abs(z[~a]),initial=0.)<1.e-10
    d=z-x
    stat=dict(gain=float(z.mean()),mae=float(abs(d).mean()),bias=float(d.mean()),
              changed_mae=float(abs(d[a]).mean()) if a.any() else None,
              correct=int(((np.sign(z)==np.sign(x))&a).sum()),changed=int(a.sum()))
    if v in y[0]['field']:
        stat['field_mae']=float(np.mean([u['field'][v] for u in y]))
    return stat
