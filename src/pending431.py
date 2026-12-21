"""Predict gain on the remaining work of an independently split finite queue.
0 means assigned to the reference solver, 1 to its rival, -1 pending.
Status and submitted actions of unresolved rows must stay hidden until the policies freeze.
"""
from functools import lru_cache
from fractions import Fraction
import math
from reject422 import binom_tail
@lru_cache(maxsize=32768)
def bound(d,s):
    """Largest probability of overpredicting by at least s or wrongly approving at cutoff s.
    d is the number of unresolved disagreements, including pending ones.
    Exact rational arithmetic for deterministic comparisons.
    """
    assert d==int(d)and d>=0 and s==int(s)
    d=int(d);s=int(s)
    if s<=0:return Fraction(1)
    if s>d:return Fraction(0)
    return max(binom_tail(n,(s+n+1)//2)for n in (d,d-1)if n>=0)
@lru_cache(maxsize=8192)
def threshold(d,alpha=Fraction(1,20)):
    """Smallest positive integer whose upper-tail bound is at most alpha."""
    assert 0<alpha<1
    lo,hi=1,d+1
    while lo<hi:
        m=(lo+hi)//2
        if bound(d,m)<=alpha:hi=m
        else:lo=m+1
    return lo
def summary(d,s,k,alpha=Fraction(1,20)):
    """k is the number of pending disagreements. Interval is clipped to their feasible range.
    Use p to screen for positive realized gain. It is not conditional on the realized split.
    """
    d,s,k=int(d),int(s),int(k)
    assert 0<=k<=d and abs(s)<=d-k and (s+d-k)%2==0
    e=threshold(d,alpha)-1
    w=threshold(d,alpha/2)-1
    clip=lambda z:max(-k,min(z,k))
    return dict(d=d,s=s,k=k,p=float(bound(d,s)),rev=float(bound(d,-s)),cut=e+1,
        approve=int(s>e),guarantee=clip(s-e),low=clip(s-w),high=clip(s+w))
def batch(V,J,alpha=Fraction(1,20)):
    """Rows are unresolved requests. Columns are frozen router differences in {-1,0,1}."""
    import numpy as np
    V=np.asarray(V,int);J=np.asarray(J,int)
    assert V.ndim==2 and J.shape==(len(V),)and np.isin(V,[-1,0,1]).all()and np.isin(J,[-1,0,1]).all()
    Q=np.where(J<0,0,1-2*J)
    d=abs(V).sum(0);s=Q@V;k=abs(V[J<0]).sum(0)
    return [summary(*v,alpha)for v in zip(d,s,k)]
def simultaneous(V,J,scales=None,seed=431,draws=50000):
    """Twice the Monte Carlo max statistic rank, truncated at one.
    Scales must be fixed before opening assignments. No tuning with repeated seeds.
    """
    import numpy as np
    V=np.asarray(V,float);J=np.asarray(J,int)
    assert V.ndim==2 and np.all(np.abs(V)<=1)and J.shape==(len(V),)and np.isin(J,[-1,0,1]).all()
    if scales is None:scales=np.sqrt(np.maximum(1.,(V**2).sum(0)))
    assert np.all(np.asarray(scales)>0)and np.shape(scales)==(V.shape[1],)
    # Combine identical rows to simulate random signs exactly using binomial counts.
    obs=np.where(J<0,0,1-2*J)@V
    patterns,count=np.unique(V,axis=0,return_counts=True)
    rng=np.random.default_rng(seed)
    scores=[];size=max(1,min(4096,3000000//max(1,len(patterns))))
    for i in range(0,draws,size):
        rnd=2*rng.binomial(count,.5,size=(min(size,draws-i),len(patterns)))-count
        scores.append(np.max((rnd@patterns)/scales,axis=1))
    m=np.concatenate(scores)
    return np.minimum(1,2*(1+(m[:,None]>=obs/scales).sum(0))/(len(m)+1))

