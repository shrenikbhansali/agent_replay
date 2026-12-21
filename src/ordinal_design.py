"""Procedures for two marginal risks under a hard review budget.

All design functions consume the known type sizes, score tables, planning
probabilities or paid pilot counts. Offline risk functions are kept separate.
"""
import numpy as np
from dataclasses import dataclass
from missed import instance,ACTIVE


def fit_rates(moments,count,reserve=0.):
    """Vectorized convex allocation for two objectives, arbitrary many strata.

    The input arrays have shapes (replicate,type,metric) and (type,).
    Work in angle to handle optimum arbitrarily close to either endpoint.
    """
    assert 0<=reserve<=1 and moments.ndim==3 and moments.shape[1:]==(len(count),2)
    assert np.min(moments)>=-1e-11 and (count>0).all()
    v0,v1=np.maximum(0.,moments).transpose(2,0,1)
    w=count/count.sum()
    lo=np.zeros((len(v0),1));hi=lo+np.pi/2
    for _ in range(46):
        t=(lo+hi)/2
        r=np.sqrt(v0*np.cos(t)**2+v1*np.sin(t)**2)
        pos=np.sum((v1-v0)*w/np.maximum(r,1e-30),axis=1,keepdims=True)>0
        lo=np.where(pos,t,lo)
        hi=np.where(pos,hi,t)
    t=.5*(lo+hi)
    r=w*np.sqrt(v0*np.cos(t)**2+v1*np.sin(t)**2)
    s=r.sum(1,keepdims=True)
    z=np.where(s>0,r/np.maximum(s,1e-30),w)
    return (1-reserve)*z+reserve/len(w)


def spend(rate,count,budget):
    """Round a capped proportional allocation with at least one draw per type."""
    assert len(count)<=budget<=np.sum(count) and (rate>0).all() and np.allclose(rate.sum(1),1.)
    if np.sum(count)==budget:return np.broadcast_to(count,rate.shape)
    low=np.zeros((len(rate),1));high=(count/rate).max(1,keepdims=True)
    for _ in range(50):
        mid=(low+high)/2
        little=np.clip(mid*rate,1,count).sum(1,keepdims=True)<budget
        low=np.where(little,mid,low)
        high=np.where(little,high,mid)
    ideal=np.clip(high*rate,1,count)
    ns=np.floor(ideal).astype(np.int64)
    extra=budget-ns.sum(1,keepdims=True)
    rank=np.argsort(np.argsort(np.where(ns<count,ns-ideal,2.),axis=1,kind='stable'),axis=1,kind='stable')
    ns+=(rank<extra)
    assert (ns.sum(1)==budget).all() and np.all((1<=ns)&(ns<=count)),(rate,ns,count,budget)
    return ns


def weighted_fit(A,f,law,gamma):
    """A is log-by-state, f is type-by-state-by-metric, law is draw-by-type-by-state."""
    assert 0<gamma<=1 and law.ndim==3 and law.shape[1:]==f.shape[:2]
    assert law.min()>0 and np.allclose(law.sum(-1),1.)
    weighted_A=A*law[:,:,None,:]
    left=(1-gamma)*weighted_A@A.T+gamma*(law@A.T)[...,None]*np.eye(len(A))
    return np.linalg.solve(left,weighted_A@f)


def moments(A,f,h,law):
    """Type-level population variance of the residual and variance from the logged side."""
    proj=A.T@h
    residual=f-proj
    var=(A.T@(h*h)-proj*proj).clip(0.)
    def ave(z):return np.einsum('...ts,...tsj->...tj',law,z)
    m=ave(residual);v=ave(residual**2)
    return ave(var),v,m,(v-m**2).clip(0.)


@dataclass(frozen=True)
class Parameters:
    q:int
    counts:np.ndarray       # all three directions, including possible zero counts
    budget:int

    def __post_init__(self):
        assert len(self.counts)==3 and self.q in (2,3) and len(self.N)<=self.budget<=self.n
    @property
    def ix(self):return self.counts>0
    @property
    def N(self):return self.counts[self.ix]
    @property
    def n(self):return self.counts.sum()

    @property
    def table(self):
        A,f,g,h,hb=instance(self.q)
        return A,f[self.ix],g,h,hb[self.ix]

    @property
    def active(self):return ACTIVE[self.ix]

    def pilot(self,kind,wr=False):
        per=0 if kind=='none' else (1 if kind=='one' else int(np.sqrt(self.budget)))
        b=min(per,self.budget//(2*len(self.N)))
        return np.array([b]*len(self.N)) if wr else np.minimum(b,self.N-1)

    def batch(self,count):
        h=self.table[4]
        v=(self.active*((self.q-1)/(2*self.q))**2)[None,:,:]
        return h[None,:,:,:],fit_rates(v,count)

    def cyclic(self,law):
        """Learn only the distribution of the mod-q shift, with additive part fixed."""
        g,h=self.table[2:4]
        avg=law@g
        v=self.active*(law@(g*g)-avg*avg).clip(0.)
        return (h+avg[:,:,None,:])*self.active[:,None,:],v

    def regressed(self,law):
        A,f=self.table[:2]
        gamma=self.budget/self.n
        h=weighted_fit(A,f,law,gamma)
        a,_,_,v=moments(A,f,h,law)
        return h,v+gamma*a

    def learn(self,pilot,proxy=None,eta=.05):
        """Make a planning law from paid counts; optional proxy for strata with no pilot."""
        n=pilot.sum(-1,keepdims=True)
        base=1/self.q**2 if proxy is None else proxy
        law=(1-eta)*np.where(n>0,pilot/np.maximum(n,1),base)+eta/self.q**2
        assert law.min()>0 and np.allclose(law.sum(-1),1.)
        return law

    def decisions(self,count,pilot,method='cyclic',proxy=None,reserve=.02):
        """Return first-log correction h and nominal type allocation p."""
        fixed,rates=self.batch(count)
        if method=='batch':return fixed,rates
        if method=='proportional':return fixed,count[None,:]/count.sum()
        if method=='proxy':
            law=.95*proxy[None,:,:]+.05/self.q**2
        elif method=='oracle':
            # Design reference only. Strict positivity enforces a unique gamma>0 solution.
            law=(1-1e-9)*proxy[None,:,:]+1e-9/self.q**2
        else:law=self.learn(pilot)
        if method in ('cyclic','allocate','oracle_cyclic'):
            h,v=self.cyclic(law)
            if method=='allocate':h=fixed
        else:
            assert method in ('full','full_fixed','full_prop','proxy','oracle')
            h,v=self.regressed(law)
        if method=='full_fixed':return h,rates
        if method=='full_prop':return h,count[None,:]/count.sum()
        return h,fit_rates(v,count,reserve=reserve)


def score_srs(params,assignment,pilot_ids,pilot_states,chosen,states,h):
    """One realization of the post-pilot stratified estimator.

    Arguments are lists by nonempty stratum; selected state numbers encode
    the pair in row-major order. 'assignment' contains only first symbols.
    """
    A,f=params.table[:2]
    assert len(h)==len(f)==len(assignment)
    estimate=np.zeros(2);paid=0
    for t,M in enumerate(params.N):
        first=assignment[t];ids=np.array(pilot_ids[t],int);S=np.array(chosen[t],int)
        p=np.array(pilot_states[t],int);s=np.array(states[t],int)
        assert len(first)==M and len(S)>0 and len(ids)==len(p) and len(S)==len(s)
        assert len(np.unique(np.r_[ids,S]))==len(ids)+len(S)
        assert np.all(A[first[S],s]>0) and np.all(A[first[ids],p]>0)
        unobserved=np.ones(M,bool)
        unobserved[np.r_[ids,S]]=False
        adjusted=A[:,s].T@h[t]
        estimate+=f[t,p].sum(0)+h[t,first[unobserved]].sum(0)+adjusted.sum(0)
        estimate+=(M-len(ids))*(f[t,s]-adjusted).mean(0)
        paid+=len(ids)+len(S)
    assert paid<=params.budget
    return estimate/params.n
