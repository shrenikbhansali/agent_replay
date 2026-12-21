"""Budgeted second labels by stratified sampling after randomized first labels.
All optimization and sampling APIs are blind to the true pair.
"""
from dataclasses import dataclass
import math
import numpy as np
from audit import Audit,Score,safe_div
from finite import population_rate

EPS=1e-9


def box_rates(scale,mass,p,floor):
    """Capped proportional allocation with optional floor; total mass one."""
    assert floor<=p<=1 and floor>0
    weights=np.where(mass>0,scale,0.)
    cap=(mass*np.where(weights>0,1.,floor)).sum()
    if cap<=p+1e-13:return np.where(weights>0,1.,floor)
    a=0.;b=1./max(1e-30,float(weights.max()))
    def cost(x):return (mass*np.clip(weights*x,floor,1.)).sum()
    for _ in range(120):
        if cost(b)>=p:break
        b*=2
    for _ in range(42):
        k=(a+b)/2
        if cost(k)>p:b=k
        else:a=k
    rate=np.clip(weights*a,floor,1.)
    assert abs((mass*rate).sum()-p)<1e-8
    return rate


def linear_gain(val,mass,p):
    """Maximum of sum(w*v*q) for 0<=q<=1 and sum(w*q)<=p."""
    m=mass.ravel()
    v=val.ravel()
    order=np.argsort(-v)
    w=m[order]
    take=np.minimum(w,np.maximum(0.,p+w-np.cumsum(w)))
    return take@v[order]


def solve_positive(a,q):
    M=a.operator(q)
    rhs=(a.root*a.f)[:,:,None]
    z=safe_div(np.linalg.solve(M,rhs)[:,:,0],a.root)
    rule=Score(a.condition(z),z,q)
    a.check(rule)
    return rule


def joint_alloc(a,p,max_iter=48,tol=.0003,floor=1e-6):
    """Convex design with an a posteriori suboptimality gap to unrestricted rates."""
    assert 0<floor<=p<=1
    mass=a.mass/(2*a.n)
    rate=np.full_like(mass,p)
    history=[]
    for i in range(max_iter+1):
        sol=solve_positive(a,rate)
        var=((a.optimal_variance(sol)*a.mu).sum()/a.n)
        # Conditional variance computed by explicitly centering to avoid cancellation.
        dz=sol.both[:,:,None]-sol.one[:,None,:]
        local=safe_div(np.sum((a.mu[:,:,None]*a.W[None,:,:])*dz**2,axis=1),a.mass)
        gap=max(0.,linear_gain(local,mass,p)-np.sum(local*mass*rate))
        history.append((var,gap,np.sum(mass*rate)))
        if i:assert var<=history[-2][0]+2e-7*max(1.,var)
        if gap<=tol*max(1e-10,var) or i==max_iter:break
        rate=box_rates(rate*np.sqrt(np.maximum(0.,local)),mass,p,floor)
    return sol,np.array(history)


@dataclass
class Second:
    idx:np.ndarray
    class_id:np.ndarray
    sizes:np.ndarray
    draws:np.ndarray
    order:np.ndarray
    gamma:float=1.

    @property
    def spent(self):return int(self.draws.sum())

    def select(self,rng):
        chosen=[]
        for ids,b in zip(np.split(self.idx,np.cumsum(self.sizes)[:-1]),self.draws):
            chosen.append(rng.choice(ids,size=int(b),replace=False))
        return np.concatenate(chosen) if chosen else np.zeros(0,dtype=int)

    def inclusion(self,selected):
        if len(selected)==0:return np.ones(0)
        s=self.order[selected]
        assert (s>=0).all()
        return self.draws[s]/self.sizes[s]

    def conditional_error(self,resid,n):
        """Exact design variance and bias conditional on first logs (offline evaluation)."""
        if not len(self.idx):return 0.,0.
        z=resid[self.idx]
        total=np.bincount(self.class_id,z)
        sq=np.bincount(self.class_id,z*z)
        N=self.sizes
        if self.spent==0:return -total.sum()/n,0.
        b=self.draws
        # SRS variance of a stratum total using its own unbiased finite-population variance.
        ss=np.maximum(0.,sq-total**2/N)
        v=(N*(N-b)/b*safe_div(ss,N-1)).sum()/n**2
        return (self.gamma-1)*total.sum()/n,self.gamma**2*v


def allocate_counts(n_s,totals,b):
    """Exact optimum for independent within-stratum deviations with known second moments."""
    assert len(n_s)<=b<=n_s.sum()
    if b==n_s.sum():return n_s.copy()
    m=len(n_s)
    # Marginal benefit of increasing k to k+1 is N times the sum of variance proxies / (k(k+1)).
    extra=b-m
    if not extra:return np.ones_like(n_s)
    if m==1:return np.array([b])
    k=np.arange(1,min(extra,int(n_s.max()-1))+1)
    gains=(n_s*totals)[:,None]/(k*(k+1))[None,:]
    gains[k[None,:]>=n_s[:,None]]=-np.inf
    chosen=np.argpartition(-gains.ravel(),extra-1)[:extra]
    b_s=1+np.bincount(chosen//len(k),minlength=m)
    assert (b_s<=n_s).all() and b_s.sum()==b
    return b_s


def stratify(eligible,priority,moment,budget,groups=6,shrink=False):
    n=len(eligible)
    e=np.flatnonzero(eligible)
    count=len(e);b=min(budget,count)
    order=np.full(n,-1,dtype=int)
    if count==0:
        return Second(e,e,e,e,order)
    if not b and not shrink:raise ValueError('An unidentifiable conditional mean needs a positive query budget')
    if shrink:assert groups==1
    m=max(1,min(groups,b,count))
    if m>1 and b<count:e=e[np.argsort(priority[e],kind='stable')]
    else:m=1
    size=count//m+(np.arange(m)<count%m).astype(int)
    classes=np.repeat(np.arange(m),size)
    order[e]=classes
    totals=np.bincount(classes,moment[e])
    draw=allocate_counts(size,totals,b) if b else np.zeros(m,dtype=int)
    return Second(e,classes,size,draw,order,(1-population_rate(count,b)) if shrink else 1.)


class Surrogate:
    def __init__(self,a,G,centering='mean'):
        self.n=a.n
        self.q=a.q
        # Dimensions: cases x edges x possible logged vertices.
        ok=(a.mu>0)[:,:,None]&(a.W[None,:,:]>0)
        self.G=np.where(ok,G,0.)
        assert np.isfinite(self.G).all()
        self.gap=float(abs(.5*self.G.sum(2)-a.f).max())
        assert self.gap<2e-7
        valid=a.mass>0
        self.minimum=np.where(valid,np.where(ok,self.G,np.inf).min(1),0.)
        self.maximum=np.where(valid,np.where(ok,self.G,-np.inf).max(1),0.)
        self.width=self.maximum-self.minimum
        self.eligible=self.width>EPS
        self.mean=safe_div((a.mu[:,:,None]*self.G).sum(1),a.mass)
        self.variance=safe_div(((a.mu[:,:,None]*ok)*(self.G-self.mean[:,None,:])**2).sum(1),a.mass)
        self.center=self.mean if centering=='mean' else (self.minimum+self.maximum)*.5
        self.used=ok
        self.ix=np.arange(a.n)

    def design(self,log,budget,ordering='variance',bins=6,shrink=False):
        assert 0<=budget<=self.n
        idx=(self.ix,log)
        eligible=self.eligible[idx]
        if ordering=='variance':
            priority=self.variance[idx];mom=priority
        elif ordering=='mean':
            priority=self.mean[idx];mom=self.variance[idx]
        elif ordering=='width':
            priority=self.width[idx];mom=priority**2/4
        elif ordering=='uniform':
            priority=self.width[idx];mom=priority**2/4;bins=1
        else:raise ValueError(ordering)
        if shrink and eligible.any():
            if np.ptp(self.width[idx][eligible])>EPS:raise ValueError('This shrinkage guarantee requires equal widths')
            assert np.max(np.abs(self.center[idx]-.5*(self.minimum[idx]+self.maximum[idx])))<EPS
        return stratify(eligible,priority,mom,budget,bins,shrink)

    def estimate(self,log,design,selected,missing):
        """Uses only one integer response per distinct selected case."""
        assert len(missing)==len(selected)==len(np.unique(selected))==design.spent
        result=self.center[self.ix,log].sum()
        if len(selected)==0:return result/self.n
        assert ((missing>=0)&(missing<self.q)).all()
        vertices=log[selected]
        e=np.where(vertices<self.q,self.q*vertices+missing,missing*self.q+vertices-self.q)
        assert self.used[selected,e,vertices].all()
        assert np.array_equal(np.bincount(design.order[selected],minlength=len(design.draws)),design.draws)
        residual=self.G[selected,e,vertices]-self.center[selected,vertices]
        return (result+design.gamma*np.sum(residual/design.inclusion(selected)))/self.n

    @classmethod
    def conditional(cls,a,midpoint=False):
        return cls(a,a.f[:,:,None],'midpoint' if midpoint else 'mean')

    @classmethod
    def inverse(cls,a,sol):
        z=sol.both[:,:,None];c=sol.one[:,None,:]
        return cls(a,c+sol.rate[:,None,:]*(z-c))

    @classmethod
    def projected(cls,a,h):
        saved=(h@a.W.T)/2
        return cls(a,(a.f-saved)[:,:,None]+h[:,None,:])


def offline_variances(s,c):
    """Exact first-stage conditional variance given every true pair. No planning here."""
    first=s.G[s.ix,c.edge]
    g=first[s.ix[:,None],c.vertices]
    return np.square(g[:,0]-g[:,1])*.25
