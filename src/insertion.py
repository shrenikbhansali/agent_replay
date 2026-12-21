"""Conditional HT estimator for outcome-dependent screening (note 90).

The missing quantity is the *number of current errors*. Verification
multiplies an unbiased estimate of that quantity by a success fraction.
The plug-in control intentionally omits a correction and can be biased.

No scipy dependency and no pretrained model dependency.
"""
from dataclasses import dataclass
from typing import Callable
import numpy as np
import panel_fifty as pf


@dataclass(frozen=True)
class Design:
    n:int
    W:int
    p:int
    length:Callable
    reserve:Callable
    name:str


@dataclass(frozen=True)
class Audit:
    n:int
    W:int
    p:int
    H:int
    L:int
    c:int
    h:int
    C:int
    j:int
    rounds:int
    successes:np.ndarray
    orders:dict
    hits:dict

    @property
    def cost(self):return self.n-self.h+self.W*self.j

    @property
    def count(self):return self.orders['insertion']

    @property
    def fraction(self):return self.count/self.n


original=Design(pf.N,pf.W,pf.PILOT,pf.length,pf.reserve,'88')


def counts(R,L,h,hm,H,c,a):
    """Unbiased totals and the uncorrected plug-in predictor, given a trace."""
    w=R/(R-h);v=R/(R-hm)
    b=c-H;s=L-h
    raw=H+(b+a)*w
    return dict(symmetric=c+a*(L/s),insertion=raw-b*(1-a/s)*(w-v),plugin=raw)


def requests(design,rng,k):
    d=design
    n,W,p=d.n,d.W,d.p
    if not (0<=p<n-W and W>=k>=1):raise ValueError('invalid budget')
    order=rng.permutation(n)
    empty=np.empty(0,int)
    y=np.empty(0,bool)
    rounds=0
    if p:
        e=yield pf.Request('pilot',order[:p].copy(),empty)
        y=pf.binary(e,(p,))
        rounds+=1
    H=int(y.sum())
    L=int(d.length(H))
    R=n-p
    if not W<L<=R:raise ValueError('invalid length')
    if L<R:
        e=yield pf.Request('extend',order[p:n-L].copy(),empty)
        y=np.r_[y,pf.binary(e,(R-L,))]
        rounds+=1
    c=int(y.sum())
    h=int(d.reserve(L,c))
    hm=int(d.reserve(L,c-1)) if c>H else h
    if not W<=h<L or not W<=hm<L:raise ValueError('invalid reserve')
    e=yield pf.Request('screen',order[n-L:n-h].copy(),empty)
    late=pf.binary(e,(L-h,))
    rounds+=1
    a=int(late.sum());C=c+a
    j=min(C,h//W)
    estimate=counts(R,L,h,hm,H,c,a)
    success=np.zeros(k,int)
    values={name:np.zeros(k) for name in (*estimate,'original','raw_insertion')}
    if j:
        pos=np.flatnonzero(np.r_[y,late])
        ix=pos if C==j else rng.choice(pos,j,replace=False)
        old=yield pf.Request('verify',empty,order[ix].copy())
        z=~pf.binary(old,(k,j))
        success=z.sum(1)
        for name,q in estimate.items():
            values[name]=success*(q/j)
        values['original']=z@np.where(ix<n-L,1.,L/(L-h))*(C/j)
        k_early=R-h if late[0] else R-hm
        unavg=np.where(ix<p,1.,np.where(ix<n-L,R/k_early,R/(R-h)))
        values['raw_insertion']=z@unavg*(C/j)
        rounds+=1
    out=Audit(n,W,p,H,L,c,h,C,j,rounds,success,values,estimate)
    assert out.cost<=n and rounds<=4
    return out


def audit(d,ask_y,predecessors,rng):
    old=tuple(predecessors)
    g=requests(d,rng,len(old))
    try:
        r=next(g)
        while True:
            e=ask_y(r.current.copy()) if len(r.current) else [fn(r.previous.copy()) for fn in old]
            r=g.send(e)
    except StopIteration as stop:
        if not isinstance(stop.value,Audit):raise RuntimeError
        return stop.value
