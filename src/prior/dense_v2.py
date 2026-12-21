"""Two-batch and one-batch designs for regression audits, notes 71.

Use cache-free individual model calls, the same hard budget in both arms.
Dominance is a worst-case asymptotic statement at a fixed prevalence bound.
No finite-population, pointwise dominance claim is made for these rules.
"""
import math
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from scipy.stats import hypergeom


def saddle(k,e,gamma=1.,adaptive=True):
    """Return fractions a,z, least-favorable u, and limiting n times MSE.

    a is the fraction of all examples received by Y. In one batch z is
    the fraction of all examples whose full profiles are acquired. In two
    batches e*z is the number of requested full profiles divided by n at
    the least-favorable error cap. Assumes fixed 0<e<=.5 and 0<gamma<=1.
    """
    if not 0<gamma<=1 or not 0<e<=.5 or k!=int(k) or k<1:raise ValueError
    h=k*e if adaptive else k
    def maximize(r):
        # r(1-a)/(1-z) evaluated without cancellation near the critical budget.
        s=r*((1-gamma)+h*r)/((1-r)+(1-gamma)*r+h*r)
        return 1./max(1.,2*((1-s)+e*s))
    def gap(r):return maximize(r)-1/(1+h*(1-e)*r*r)
    r=brentq(gap,0.,1.,xtol=5e-15)
    a=gamma/(1+h*r)
    z=r*a
    u=1/(1+h*(1-e)*r*r)
    value=e*((1-e)*u*u*((1-gamma)+h*r)+u*(1-u)*((1-r)+(1-gamma)*r+h*r)/r)/gamma
    return a,z,u,value


def sizes(n,budget,k,e,adaptive):
    if not n>=budget>=k+1 or int(budget)!=budget or int(n)!=n:raise ValueError
    a,z,u,v=saddle(k,e,budget/n,adaptive)
    if adaptive:
        ny=min(budget-k,max(1,math.floor(n*a)))
        nx=(budget-ny)//k
    else:
        nx=min(budget//(k+1),max(1,math.floor(n*z)))
        ny=budget-k*nx
    assert nx>=1 and ny>=1 and ny+k*nx<=budget and (adaptive or nx<=ny)
    return ny,nx,u


@dataclass(frozen=True)
class TwoWave:
    estimates: tuple
    screen: int
    failures: int
    verified: int
    budget: int
    adaptive: bool

    @property
    def calls(self):
        return self.screen+len(self.estimates)*self.verified


def audit(n,budget,ask_y,predecessors,rng,*,cap,adaptive=True):
    """Return unbiased regression rates given zero/one error callbacks.

    Pass cap in (0,.5]. This is a design input, not needed for validity.
    Capping model errors below their actual values changes the variance,
    never the logical call bound or design-unbiasedness at a fixed table.
    """
    old=tuple(predecessors)
    ny,nx,u=sizes(n,budget,len(old),cap,adaptive)
    y_rows=rng.permutation(n)[:ny]
    x_rows=y_rows[:nx]
    def get(fn,ix):
        z=np.asarray(fn(ix.copy()))
        if z.shape!=ix.shape or not np.isin(z,[0,1]).all():raise ValueError('Expected 0/1 errors')
        return z.astype(bool)
    y=get(ask_y,y_rows)
    if adaptive:x_rows=y_rows[y][:nx]
    # The first nx of the Y errors form a uniform sample conditional on the
    # unordered screened group. There is no ordering by severity or features.
    def one(fn):
        if not len(x_rows):return 0.
        right=~get(fn,x_rows)
        if adaptive:return float(y.mean()*right.mean())
        return float((y[:nx]&right).mean()+u*(y.mean()-y[:nx].mean()))
    result=TwoWave(tuple(one(fn) for fn in old),ny,int(y.sum()),len(x_rows),budget,adaptive)
    assert result.calls<=budget
    return result


def screen(n,t,m,ny,nx):
    """Exact finite risk at a fixed #Y queries and maximum #full verifications.

    Returns proportion MSE, broadcasting over choices of ny and nx.
    """
    if not 0<=t<=m<=n or n<2:raise ValueError('Invalid table')
    s,c=np.broadcast_arrays(np.asarray(ny,dtype=np.int64),np.asarray(nx,dtype=np.int64))
    if np.any(c<1) or np.any(s<1) or np.any(s>n):raise ValueError('Invalid design')
    p=t/n
    base=(n-s)/(s*(n-1))*p*(1-p)
    if t==m or not t:return base
    mask=np.minimum(m,s)>c
    z=np.zeros(s.shape)
    if np.any(mask):
        a=s[mask].astype(float)
        b=c[mask].astype(float)
        mass=m*(m-1)*a*(a-1)/(n*(n-1))*hypergeom.sf(b-2,n-2,m-2,a-2)
        mass-=(b-1)*a*m/n*hypergeom.sf(b-1,n-1,m-1,a-1)
        z[mask]=np.maximum(0.,mass)/(b*a*a)
    return base+t*(m-t)/(m*(m-1))*z


def best_screen(n,m,ts,budget):
    """Hindsight fixed screen for the largest marginal variance on one table.

    The integer search uses a rigorous lower bound to avoid evaluating
    hypergeometric tails for clearly inferior allocations.
    """
    k=len(ts)
    if k<1 or not k+1<=budget<=n*(1+k):raise ValueError
    first=max(1,(budget-n+k-1)//k)
    last=min((budget-1)//k,max(first,m))
    nx=np.arange(first,last+1,dtype=np.int64)
    ny=np.minimum(n,budget-k*nx)
    mu=ny.astype(float)*m/n
    var=mu*(1-m/n)*(n-ny)/(n-1)
    z=np.maximum(0.,var+mu*(mu-nx))/(nx*ny.astype(float)**2)
    def lb(t):
        return (n-ny)/(ny*(n-1))*(t/n)*(1-t/n)+t*(m-t)/max(1,m*(m-1))*z
    lower=np.maximum.reduce([lb(t) for t in ts])
    j=int(lower.argmin())
    candidate=max(float(screen(n,t,m,ny[j],nx[j])) for t in ts)
    assert lower[j]<=candidate+1e-13
    if candidate==0.:
        return int(ny[j]),int(nx[j]),np.zeros(k)
    good=lower<=candidate+1e-13
    ny,nx=ny[good],nx[good]
    exact=np.array([screen(n,t,m,ny,nx) for t in ts])
    ix=int(exact.max(0).argmin())
    return int(ny[ix]),int(nx[ix]),exact[:,ix]
