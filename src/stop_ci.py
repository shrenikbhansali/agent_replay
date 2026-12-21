"""Finite-population intervals for four_round.py.

Compile stop_cdf.cpp in the project root (one time):
  mkdir -p .bin
  g++ -std=c++17 -O3 -fPIC -shared src/stop_cdf.cpp -o .bin/stop_cdf.so

All tests are conservative with exact integer tail thresholds. No policy
uses the validation data. See notes/98_permutation_intervals.md.
"""
from ctypes import c_int,c_uint64,POINTER,CDLL
from pathlib import Path
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import four_round as f

ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/'.bin/stop_cdf.so'
_lib=CDLL(str(LIB))
arr=np.ctypeslib.ndpointer(np.int32,1,flags='C_CONTIGUOUS')
_single=_lib.tail_bound
_single.argtypes=[c_int]*5
_single.restype=c_uint64
_score=_lib.score_bounds
_score.argtypes=[c_int,c_int,c_int,arr,arr,arr,POINTER(c_uint64)]
_score.restype=None
D=1<<46


def tail(n,m,s,x,upper=True):
    if not 0<=m<=n<=50000 or not 0<=s<=n or not -1<=x<=s+1:raise ValueError
    return F(_single(n,m,s,x,int(upper)),D)


def invert(n,s,x,cut,lower):
    """An acceptance need not be exact. Every rejection is certified.

    The true P_m[X>=x] is nondecreasing in m. A certified rejection at
    midpoint can discard this and all smaller m. If the upper bound on
    the p-value passes we only move the upper search limit left. The
    returned lower confidence endpoint can be no larger than the first
    truly accepted m. The upper endpoint is analogous.
    """
    if not 0<=x<=s<=n<=50000 or not 0<cut<1:raise ValueError
    lo=x;hi=n-s+x
    while lo<hi:
        mid=(lo+hi+int(not lower))//2
        ok=tail(n,mid,s,x,lower)>=cut
        if ok==bool(lower):hi=mid-int(not lower)
        else:lo=mid+int(lower)
    return lo


def quick(n,s,x,cut):
    v=invert(n,s,x,cut,True),invert(n,s,x,cut,False)
    return v if v[0]<=v[1] else (x,n-s+x)


def tails(R,M,L,screen,left,right):
    if not 0<=M<=R<=50000 or not 1<=L<=R:raise ValueError
    if not all(len(v)==R-L+1 for v in (screen,left,right)):raise ValueError
    out=(c_uint64*2)()
    _score(R,M,L,screen,left,right,out)
    return F(out[0],D),F(out[1],D)


def threshold_pair(num,den,L,H,b):
    """At fixed b get exact integer cutoffs in a for q>=num/den, q<=num/den."""
    c=H+b;h=f.reserve(L,c);s=L-h
    x,z=f.total(H,L,c,h,c)
    y,zz=f.total(H,L,c,h,c+1)
    assert z==zz and y>x
    u=num*z-x*den
    v=(y-x)*den
    # For all supported a in [0,s], clip empty and full tails.
    return s,min(s+1,max(0,-((-u)//v))),max(-1,min(s,u//v))


@dataclass(frozen=True)
class Study:
    H:int
    c:int
    C:int
    hits:tuple   # Regression counts among j paid predecessor pairs

    def __post_init__(self):
        if not 0<=self.H<=f.P or not self.H<=self.c<=self.H+self.r:raise ValueError
        if not self.c<=self.C<=self.c+self.L-self.h:raise ValueError
        if not self.hits or not all(0<=x<=self.j for x in self.hits):raise ValueError

    @property
    def r(self):return f.R-self.L
    @property
    def L(self):return f.length(self.H)
    @property
    def h(self):return f.reserve(self.L,self.c)
    @property
    def j(self):return min(self.C,self.h//f.W)
    @property
    def score(self):return f.total(self.H,self.L,self.c,self.h,self.C)

    def prefix(self,cut):
        lo,hi=quick(f.R,self.r,self.c-self.H,cut)
        return self.H+lo,self.H+hi

    def mark_bounds(self,low,high,cut,sides):
        assert self.j<=low<=high<=f.N
        rows=[]
        for i in sides:
            x=int(self.hits[i])
            lo=invert(low,self.j,x,cut,True)
            hi=invert(high,self.j,x,cut,False)
            if lo>hi:lo,hi=x,high-self.j+x
            rows.append((lo,hi))
        return rows+[(low,high)]


class Inversion:
    def __init__(self,study):
        self.z=study
        self.axes=np.stack([threshold_pair(*study.score,study.L,study.H,b) for b in range(study.r+1)],axis=1).astype(np.int32,order='C')
        self.cache={}

    def pval(self,m):
        if m not in self.cache:
            z=self.z
            self.cache[m]=tails(f.R,m-z.H,z.L,*self.axes)
        return self.cache[m]

    def totals(self,delta):
        z=self.z
        lo,hi=z.prefix(delta/200)
        lo=max(z.C,lo)
        hi=min(z.C+z.h,hi)
        cutoff=delta*49/200
        # Do not assume monotonicity of the exact stopped statistic.
        while lo<=hi and min(self.pval(lo))<cutoff:lo+=1
        while hi>=lo and min(self.pval(hi))<cutoff:hi-=1
        return (lo,hi) if lo<=hi else (z.C,z.C+z.h)

    def intervals(self,delta=F(1,20),sides=None,method='stopped'):
        delta=F(delta)
        assert 0<delta<1
        if sides is None:sides=tuple(range(len(self.z.hits)))
        if method=='stopped':ends=self.totals(delta)
        elif method=='prefix':
            # No late Y count is used, but there must be at least j hits
            # for the conditional mark sample to exist. If the prefix CI
            # is disjoint from that support, return the full feasible range.
            lo,hi=self.z.prefix(delta/4)
            if hi<self.z.j:lo,hi=self.z.c,self.z.c+self.z.L
            ends=max(self.z.j,lo),hi
        else:raise ValueError('Unknown confidence procedure')
        return self.z.mark_bounds(*ends,delta/(4*len(sides)),sides)
