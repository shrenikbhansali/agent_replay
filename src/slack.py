"""Exact rational trajectory evaluator for the extra-credit protocols.

A schedule fixes its pilot length n-L and an array of offers h(k) and
correction indicators after k pilot hits. An offer is the number of Y
positions left before the last wave. All costs refer to calls. The
estimator type is part of the design, never selected using responses.
No model grades enter the theoretical computations.
"""
from fractions import Fraction as F
from dataclasses import dataclass
import math
import numpy as np
from critical import rate_threshold


@dataclass(frozen=True)
class Schedule:
    n:int
    W:int
    e:int
    L:int
    kind:str
    rule:object

    def plan(self,k):
        h,mixed=self.rule(k)
        assert 0<=k<=self.n-self.L and 0<=h<self.L and self.e+h//self.W>=1
        if k==0 and self.kind=='deletion' and mixed:assert h<=self.e-1
        return int(h),bool(mixed)


def root2(N,A):
    return 2*N/(A+math.sqrt(A*A+4*N))


def root3(N,A):
    l=1.;r=N
    for _ in range(75):
        d=(l+r)/2
        if (d+A)*math.log(d)<math.log(N):l=d
        else:r=d
    return (l+r)/2


def make(n,W,e,mode,y=None):
    """Asymptotic constructions (notes 95-96), plus feasibility at small n."""
    assert all(isinstance(v,int) for v in (n,W,e)) and W>=1 and n>=W+1 and 0<=e<n/W
    N=n/W;A=(1+1/W)*e
    l=math.log(N)
    def clip(L,k):return max(0 if e else W,min(L-1,int(k)))
    if mode=='two':
        h=clip(n,math.ceil(e+W*root2(N,A)))
        return Schedule(n,W,e,n,'expanded',lambda k:(h,True))
    if mode=='three':
        d=root3(N,A)
        d0=math.ceil(d)
        M=math.ceil(d**.3)
        eps=d**(-.2)
        eta=1/math.sqrt(math.log(d))
        L=max(W+1,math.ceil(n*math.exp(-eta)/d))
        def rule(k):
            return clip(L,min(int((1-eps)*L),e+W*(d0+M*k))), k<d0+math.ceil(A)+1
        return Schedule(n,W,e,L,'expanded',rule)
    if mode=='large':
        assert e>0
        c=e/l
        L=max(1,math.ceil(n*math.exp(-6/c)/4))
        return Schedule(n,W,e,L,'expanded',lambda k:(min(2*W*k,L//2),False))
    if mode=='verylarge':
        assert e>0
        delta=min(.25,(l/e)**.25)
        p=max(1,int(n*delta));f=p/n
        def rule(k):
            if k/f<=e/2:return 0,False
            u=1/(1+min(1.,(1+3*delta)*k/(f*N)))
            return clip(n-p,n-int(u*n)),False
        return Schedule(n,W,e,n-p,'expanded',rule)
    if mode=='critical':
        assert y>=2 and e>=1
        L=max(1,int(n/y));f=1-L/n
        delta=l**(-.25)
        def rule(k):
            if k<=l**4:
                ξ=k/(f*l)
                g=rate_threshold(L/n,ξ,1+delta)
                h=clip(L,W*max(0,math.ceil(g*l)-e))
                if not k:h=min(e-1,h)
                return h,True
            u=max(f,1/(1+(1+delta)*k/(f*N)))
            return clip(L,n-int(n*u)),False
        return Schedule(n,W,e,L,'deletion',rule)
    raise ValueError(mode)


def lengths(n,W,e,h,k,a,I,mixed):
    def gf(v):
        if not mixed:return 0,0
        extra=e-k-v-1
        G=min(h,max(0,h+W*extra))
        D=min(h,max(0,extra))
        return G,D
    G,D=gf(a-I)
    U,V=gf(a-1)
    return G,D,U,V


def evaluate(d,order,pick,subset):
    """One exact execution for a predecessor of price W.

    Input order uses values 0=no error, 1=both wrong, 2=regression.
    pick is the zero-based index of the uniform sentinel in the late block.
    subset indexes the selected j out of C known hits in order. A reference
    for enumeration and verification, not a planner reading a census.
    """
    n,W,e,L=d.n,d.W,d.e,d.L
    assert len(order)==n
    k=sum(int(v>0) for v in order[:n-L])
    h,mixed=d.plan(k)
    s=L-h
    hit=[i for i,v in enumerate(order[:n-h]) if v>0]
    C=len(hit);a=C-k
    j=min(C,e+h//W)
    assert 0<=pick<s and len(set(subset))==len(subset)==j and all(0<=z<C for z in subset)
    I=int(order[n-L+pick]>0)
    G,D,U,V=lengths(n,W,e,h,k,a,I,mixed)
    assert 0<=D<=G<=h and 0<=V<=U<=h
    cost=n-h+W*j+G+W*D
    assert cost<=n+W*e
    allhits=order[n-h:n-h+G]
    paired=allhits[:D]
    overall=sum(int(v>0) for v in allhits)
    verified=sum(int(v>0) for v in paired)
    success=sum(int(v==2) for v in paired)
    first=sum(int(order[hit[u]]==2) for u in subset if u<k)
    last=sum(int(order[hit[u]]==2) for u in subset if u>=k)
    if C>j:assert G==D==U==V==0
    if d.kind=='expanded':
        return (F(C,max(j,1))*(first+F(L-V,s)*last)+success+
                F(overall-verified,2)-F((U-V)*a,2*s)),cost
    assert d.kind=='deletion'
    w=F(n,n-h)
    w0=w if k==0 else F(n,n-d.plan(k-1)[0])
    q=C*w-k*F(s-a,s)*(w-w0)+overall-F(a*U,s)
    if j+verified==0:assert q==0
    return (q*F(first+last+success,max(1,j+verified))),cost
