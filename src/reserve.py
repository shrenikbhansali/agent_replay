"""Adaptive verification for regression counts, with no prevalence input.

The current model is wrong on Y=1. Old model i is wrong on X_i=1.
The target is the fraction of rows with Y=1 and X_i=0. At most n paid
calls for n rows, including the current model. Independent random order.

Use 'audit' for evaluation, 'moments' only for validation on fixed tables
whose full answers are available. Notes 71 and 72 give the derivation.
The ordinary sum-quota special case is credited to Pathak (1976).
"""
from functools import lru_cache
from dataclasses import dataclass
import numpy as np
from quota import probability, invert


@lru_cache(maxsize=262144)
def reviews(n,k,c):
    """How many of c failures reserve all k old calls. Exact integer root."""
    n,k,c=map(int,(n,k,c))
    if not (0<=c<=n and 1<=k<n):raise ValueError
    if not c:return 0
    # The continuous curve crosses once. At candidate j, let
    # m=c/q, q=max(n-kj,2c), r=j/c. Compare A*(D+2) and D with
    # A=k*m*(1-m)*r**2, D=1+k*m*r-r, after clearing denominators.
    lo,hi=1,c
    while lo<hi:
        j=(lo+hi)//2
        q=max(n-k*j,2*c)
        d=q*(c-j)+k*c*j
        if k*(q-c)*j*j*(d+2*q*c)>=q*q*c*d:hi=j
        else:lo=j+1
    return lo


def batch(n,k,accepted,c):
    """Largest number of Y calls certifiable even if all answers are errors.

    If no such positive number fits, try one last Y whenever its own cost
    fits. A success may allow another single probe. A failure which cannot
    be admitted stops the sequence and is never sent for verification.
    """
    if not 0<=c<=accepted<=n:raise ValueError
    cap=n-accepted-k*reviews(n,k,c)
    if cap<0:raise ValueError('Prefix exceeds the budget')
    if cap==0:return 0
    lo,hi=0,cap
    while lo<hi:
        j=(lo+hi+1)//2
        if accepted+j+k*reviews(n,k,c+j)<=n:lo=j
        else:hi=j-1
    return max(lo,1)


@dataclass(frozen=True)
class Result:
    n:int
    accepted:int
    screened:int
    failures:int
    checked:int
    found:tuple
    waves:int

    @property
    def estimates(self):
        return (self.failures/self.accepted)*np.array(self.found)/max(1,self.checked)

    @property
    def calls(self):return self.screened+len(self.found)*self.checked

    def intervals(self,delta=.05,simultaneous=True):
        """Return count bounds for the regression vector and Y errors."""
        return intervals(self.n,self.accepted,self.failures,self.found,delta,simultaneous)


def audit(n,ask_y,predecessors,rng):
    """Use callbacks mapping arrays of indices to binary model errors.

    This sequentially asks the current release for grades on disjoint
    batches, then queries each predecessor in one batch on the same rows.
    The generator must be independent of the fixed table and unused by the
    callbacks. Logical call cap includes an incomplete terminal Y request.
    """
    old=tuple(predecessors)
    k=len(old)
    if not 1<=k<n or n!=int(n):raise ValueError
    n=int(n)
    def query(fn,ids):
        z=np.asarray(fn(ids.copy()))
        if z.shape!=ids.shape or not np.isin(z,[0,1]).all():raise ValueError('Expected binary grades')
        return z.astype(bool)
    order=rng.permutation(n)
    accepted=screened=waves=0
    fails=[]
    while (size:=batch(n,k,accepted,len(fails))):
        ix=order[accepted:accepted+size]
        positive=ix[query(ask_y,ix)]
        waves+=1
        screened+=size
        if screened+k*reviews(n,k,len(fails)+len(positive))>n:
            assert size==len(positive)==1
            break
        accepted=screened
        fails.extend(positive)
    c=len(fails)
    j=reviews(n,k,c)
    selected=rng.choice(np.asarray(fails,dtype=np.int64),size=j,replace=False) if j else None
    found=tuple(int((~query(fn,selected)).sum()) if j else 0 for fn in old)
    out=Result(n,accepted,screened,c,j,found,waves)
    assert out.calls<=n and out.accepted>=n//(k+1)
    return out


@lru_cache(maxsize=24)
def table(n,k):
    if not (1<=k<n):raise ValueError
    j=np.fromiter((reviews(int(n),int(k),i) for i in range(n+1)),dtype=np.int64,count=n+1)
    if np.any(j[1:]<1) or np.any(j[1:]<j[:-1]) or np.any(j>np.arange(n+1)):
        raise ArithmeticError((n,k,'reservation schedule is not monotone'))
    j.flags.writeable=False
    return j


def max_errors(n,k,size):
    """Largest error count compatible with admitting size positions."""
    if not 0<=size<=n:raise ValueError
    lo,hi=0,size
    while lo<hi:
        c=(lo+hi+1)//2
        if size+k*reviews(n,k,c)<=n:lo=c
        else:hi=c-1
    return lo


@lru_cache(maxsize=32768)
def _bounds(n,k,size,c,tail):
    if not 0<=c<=size<=n or size<n//(k+1):raise ValueError
    cmax=max_errors(n,k,size)
    if c>cmax:raise ValueError('Infeasible error count')
    if size==n:return c,c
    r=n-size-k*reviews(n,k,c)
    limit=max_errors(n,k,size+1)
    if r>0 and c+1<=limit:raise ValueError('This prefix cannot be terminal')
    lo=invert(n,size+1,limit+1,tail,True)
    hi=invert(n,size,cmax,tail,False)
    a,b=c+int(r>0),c+n-size
    lo,hi=max(a,lo),min(b,hi)
    return (lo,hi) if lo<=hi else (a,b)


@lru_cache(maxsize=131072)
def _single(lo,hi,j,q,tail):
    return invert(lo,j,q,tail,True),invert(hi,j,q,tail,False)


def intervals(n,accepted,c,found,delta=.05,simultaneous=True):
    """Count intervals. By default cover the k+1 counts simultaneously.

    Set simultaneous=False for a separate 1-delta statement for each
    marginal together with the current model's error count.
    """
    k=len(found);j=reviews(n,k,c)
    if not 0<delta<1 or any(not 0<=z<=j for z in found):raise ValueError
    tail=delta/(2*(1+(k if simultaneous else 1)))
    lo,hi=_bounds(n,k,accepted,c,tail)
    return tuple(_single(lo,hi,j,f,tail) for f in found),(lo,hi)


def states(n,k,m):
    """Exact terminal law. m is a count of Y errors, s is prefix length."""
    if not 0<=m<=n or not 1<=k<n:raise ValueError
    if m==0:return tuple(np.array([x]) for x in (n,0,0,1.,0))
    j=table(n,k)
    ends=np.arange(min(n-1,m)+1)
    num=1+k*(j[ends+1]-j[ends])
    c=np.repeat(ends,num)
    stop=np.cumsum(num)
    residual=np.arange(stop[-1])-np.repeat(stop-num,num)
    s=n-k*j[c]-residual
    ok=(s>=c)&(s>=n//(k+1))&(s<n)&(s-c<=n-m)
    s,c,residual=s[ok],c[ok],residual[ok]
    p=probability(n,m,s,c)*np.where(residual==0,1.,(m-c)/(n-s))
    if abs(p.sum()-1)>max(1.e-11,n*3.e-14):raise ArithmeticError((n,k,m,p.sum()))
    take=p>0
    p=p[take];s=s[take];c=c[take]
    return s,c,j[c],p/p.sum(),(residual[take]>0).astype(int)


def coefficients(n,k,m):
    """MSE for one coordinate is A*u^2+B*u*(1-u) with u=T/m."""
    s,c,j,p,terminal=states(n,k,m)
    rate=c/s
    A=float(p@((rate-m/n)**2))
    B=float((p@(rate**2*(m-j)/np.maximum(j,1)))/max(1,m-1))
    bias=float(p@rate-m/n)
    if abs(bias)>max(1e-10,n*3e-14):raise ArithmeticError((n,k,m,bias))
    if min(s)>1:
        # Mean of the full latent binary regression score on the prefix
        # with u=1, checked using its sample-variance estimator.
        np.testing.assert_allclose(A,p@((1/s-1/n)*rate*(1-rate)*s/(s-1)),rtol=3e-9,atol=3e-16)
    return dict(A=A,B=B,bias_y=bias,accepted=float(p@s),screened=float(p@(s+terminal)),
                failures=float(p@c),checked=float(p@j),rejected=float(p@terminal),
                calls=float(p@(s+terminal+k*j)),unused=float(p@(n-s-terminal-k*j)))


def moments(n,m,overlap):
    """Exact moments of all estimated regression rates at a fixed table."""
    g=np.asarray(overlap,dtype=float)
    t=np.diag(g);k=len(t)
    if g.shape!=(k,k) or not np.array_equal(g,g.T) or np.any(g<0) or np.any(g>t[None,:]) or np.any(t>m):raise ValueError
    design=coefficients(n,k,m)
    r=t/max(m,1)
    pairs=np.outer(r,r)
    return dict(mse=design['A']*pairs+design['B']*(g/max(1,m)-pairs),
                bias=design['bias_y']*r,**design)
