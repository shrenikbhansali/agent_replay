"""Audit a current release against k predecessors under a hard call cap.

Bit value 1 means wrong. Pathak's preterminal sum-quota mean (1976).
A positive current grade costs k additional calls. Every row is part of
the estimand, including rows on which the procedure obtains no grades.
The random permutation must be independent of all case outcomes.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.optimize import brentq
from quota import invert, probability


@dataclass(frozen=True)
class Evaluation:
    n: int
    budget: int
    accepted: int
    screened: int
    verified: int
    found: tuple
    waves: int

    @property
    def estimates(self):
        return np.array(self.found)/self.accepted

    @property
    def calls(self):
        return self.screened+len(self.found)*self.verified

    def intervals(self, delta=.05):
        """Simultaneous count bounds for all regressions and Y error count."""
        return intervals(self.n,self.budget,self.accepted,self.verified,self.found,delta)


def audit(n, budget, ask_y, predecessors, rng):
    """Use one new-release callback and k predecessor callbacks.

    Each callback accepts a NumPy array of unique case indices, and returns
    their binary error indicators in request order. Calls to ask_y may repeat
    with disjoint sets of indices. Each other model is called at most once.
    """
    old=tuple(predecessors)
    d=len(old)
    if d<1 or n<1 or int(n)!=n or int(budget)!=budget or not 1+d<=budget<=(1+d)*n:
        raise ValueError('Expect n,k positive and an integer budget between k+1 and n(k+1)')
    n=int(n)
    order=rng.permutation(n)
    k=waves=screened=0
    left=int(budget)
    ask=[]
    def checked(fn,ix):
        z=np.asarray(fn(ix.copy()))
        if z.shape!=ix.shape or not np.isin(z,[0,1]).all():
            raise ValueError('Callback must return binary errors in request order')
        return z.astype(bool)
    while k<n and left:
        t=min(n-k,max(1,left//(d+1)))
        ix=order[k:k+t]
        needs=ix[checked(ask_y,ix)]
        waves+=1
        screened+=t
        left-=t
        if left<d*len(needs):
            assert t==1
            break
        ask.extend(needs)
        left-=d*len(needs)
        k+=t
    a=np.asarray(ask,dtype=int)
    v=tuple(int((~checked(fn,a)).sum()) if len(a) else 0 for fn in old)
    out=Evaluation(n,int(budget),k,screened,len(ask),v,waves)
    assert k>=budget//(d+1) and out.calls==budget-left
    return out


@lru_cache(maxsize=16384)
def count_bounds(n,budget,d,k,c,tail):
    """Bounds on the total number of new-model errors, by inverting K."""
    r=budget-k-d*c
    if not (0<=c<=k<=n and k>=budget//(d+1) and r>=0 and (k==n or r<=d)):
        raise ValueError('Infeasible prefix counts')
    if k==n:return c,c
    # Events K<=k and K>=k involve hypergeometric samples of sizes k+1 and k.
    low=invert(n,k+1,(budget-k+d-1)//d,tail,True)
    high=invert(n,k,(budget-k)//d,tail,False)
    a,b=c+int(r!=0),n-k+c
    low=max(low,a)
    high=min(high,b)
    return (low,high) if low<=high else (a,b)


@lru_cache(maxsize=50000)
def _ti(low,high,c,f,tail):
    return invert(low,c,f,tail,True),invert(high,c,f,tail,False)


def intervals(n,budget,k,c,found,delta=.05,simultaneous=True):
    """Bounds in counts, with a 1-delta finite-table coverage guarantee.

    If simultaneous=False, each T_i bound is valid jointly with its own m
    bound, with no multiple-test adjustment across predecessors.
    """
    d=len(found)
    if not 0<delta<1 or d<1 or any(not 0<=v<=c for v in found):raise ValueError
    tail=delta/(2*(1+(d if simultaneous else 1)))
    lo,hi=count_bounds(n,budget,d,k,c,tail)
    return tuple(_ti(lo,hi,c,v,tail) for v in found),(lo,hi)


def states(n,m,budget,d):
    """Return K, C, probability and number of extra Y calls (0 or 1)."""
    if n<1 or not (0<=m<=n and 1+d<=budget<=(1+d)*n and d>=1):
        raise ValueError
    if n+d*m<=budget:
        return tuple(np.array([a]) for a in (n,m,1.,0))
    # At K<n, 0<=budget-K-d*C<=d. When the residual is nonzero,
    # the next row has Y=1 and its own Y call has been paid in full.
    c0=max(0,(budget-n+1-d+d-1)//d)
    c1=min(m,budget//(1+d))
    c=np.repeat(np.arange(c0,c1+1,dtype=np.int64),d+1)
    r=np.tile(np.arange(d+1,dtype=np.int64),c1-c0+1)
    k=budget-d*c-r
    keep=(k>=c)&(k>=budget//(1+d))&(k<n)&(k-c<=n-m)
    k,c,r=k[keep],c[keep],r[keep]
    p=probability(n,m,k,c)
    p*=np.where(r==0,1.,(m-c)/(n-k))
    if abs(p.sum()-1)>max(1.e-11,n*3.e-14):
        raise ArithmeticError((n,m,budget,d,p.sum()))
    keep=p>0
    p=p[keep]
    return k[keep],c[keep],p/p.sum(),(r[keep]>0).astype(int)


def law(n,m,overlap,budget):
    """Exact finite-table moments for a vector of regression estimates.

    overlap[i,j] counts the rows that are regressions for both i and j,
    so the diagonal is the vector of target counts. The first component of
    the covariance comes from the admitted Y errors. The second is due to
    their composition, by conditional multivariate sampling.
    """
    g=np.asarray(overlap,dtype=float)
    d=len(g)
    t=np.diag(g)
    if g.shape!=(d,d) or not np.array_equal(g.T,g) or np.any(g<0) or np.any(g>t[None,:]) or np.any(t>m):
        raise ValueError('Invalid counts')
    k,c,p,extra=states(n,m,budget,d)
    rate=t/max(m,1)
    RR=np.outer(rate,rate)
    s=g/max(m,1)-RR
    mean=c/k
    bias=(p@mean-m/n)*rate
    first=(p@((mean-m/n)**2))*RR
    second=(p@((m-c)*c/k**2))/max(m-1,1)*s
    mse=first+second
    if k.min()>1:
        # Independent check by sample covariance on the accepted set.
        f=p*(1/k-1/n)/(k-1)
        equivalent=(f@c)*(g/max(m,1))-(f@(c**2/k))*RR-(f@((m-c)*c/k))/max(m-1,1)*s
        np.testing.assert_allclose(equivalent,mse,rtol=2e-9,atol=5e-16)
    if np.max(abs(bias))>max(1e-10,n*3e-14):
        raise ArithmeticError((n,m,budget,d,bias))
    return dict(mse=mse,bias=bias,first=first,second=second,accepted=float(p@k),
                screened=float(p@(k+extra)),verified=float(p@c),rejected=float(p@extra),
                calls=float(p@(k+extra+d*c)),unused=float(p@(budget-k-extra-d*c)))


def static_design(d,gamma=1.):
    """Asymptotic minimax one-batch design for d predecessors.

    Returns the Y fraction, nested X fraction, coefficient and scaled risk.
    Also applies to one predecessor at arbitrary cost d>0.
    """
    if not d>0 or not 0<gamma<1+d:
        raise ValueError
    # Parameterize by the fraction r=z/a. The maximizing u solves
    # 1/a-1=(2u-1)(1/z-1/a) up to clipping to [0,1].
    def best(r):
        if r>=1:return 1.
        a=gamma/(1+d*r)
        return min(1.,.5*(1+(1-a)*r/(1-r)))
    def grad(r):return best(r)-1/(1+d*r*r)
    r0=max(0.,(gamma-1)/d)
    r=r0 if grad(r0)>=0. else brentq(grad,r0,1.,xtol=1e-14)
    a=gamma/(1+d*r);z=r*a;u=best(r)
    v=u*u/a+u*(1-u)/z-u
    return a,z,u,v
