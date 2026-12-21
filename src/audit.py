"""Estimate a score of paired outcomes from a randomized first label and optional audit.

Rows are independent cases. An edge is a pair (old queue, new queue), indexed by
q*old + new. The reference can be inaccurate but must put strictly positive mass
on *every feasible* edge. No audit routine that designs a score needs the truth.
"""
import numpy as np
from dataclasses import dataclass


def incidence(q):
    x,y=np.indices((q,q)).reshape(2,-1)
    return np.hstack((np.eye(q)[x],np.eye(q)[y]))


def bmv(A,v):
    return np.einsum('nij,nj->ni',A,v,optimize=False)


def safe_div(x,y):
    return np.divide(x,y,out=np.zeros(np.broadcast(x,y).shape,dtype=float),where=y!=0)


def allocate(weights,unit_mass,budget):
    """Capped proportional allocation with weighted cost. Zero weights stay zero."""
    assert 0<=budget<=1
    w=np.where(unit_mass>0,weights,0.)
    possible=np.sum(unit_mass*(w>0))
    if possible<=budget+1e-13:return (w>0).astype(float)
    if budget==0:return np.zeros_like(w,dtype=float)
    u=0.
    v=1./w[w>0].min()
    for _ in range(64):
        mid=.5*(u+v)
        cost=np.sum(unit_mass*np.minimum(1.,mid*w))
        if cost>budget:v=mid
        else:u=mid
    return np.minimum(1.,u*w)


@dataclass
class Score:
    """Value given unqueried endpoint, queried edge, and query probability for each endpoint."""
    one:np.ndarray
    both:np.ndarray
    rate:np.ndarray


class Audit:
    def __init__(self,mu,f):
        mu=np.array(mu,dtype=float)
        self.n,k=mu.shape
        self.q=int(np.sqrt(k))
        assert self.q**2==k
        assert mu.shape==f.shape and np.isfinite(mu).all() and np.isfinite(f).all()
        assert (mu>=0).all() and np.allclose(mu.sum(1),1,atol=1e-7)
        self.W=W=incidence(self.q)
        self.mu=mu/mu.sum(1,keepdims=True)
        self.root=np.sqrt(self.mu)
        self.used=self.mu>0
        self.f=np.where(self.used,f,0.).astype(float)
        self.mass=self.mu@W
        self.mean=self.condition(self.f)
        self.spread=np.sqrt(np.maximum(0.,self.condition(self.f**2)-self.mean**2))
        available=self.used[:,:,None] & W[None,:,:].astype(bool)
        self.maximum=np.where(available,self.f[:,:,None],-np.inf).max(1)
        self.minimum=np.where(available,self.f[:,:,None],np.inf).min(1)
        self.ambiguous=self.maximum>self.minimum
        self.spread[~self.ambiguous]=0.
        self._spectral=None

    def condition(self,vec):
        return safe_div((self.mu*vec)@self.W,self.mass)

    def expected_cost(self,rates):
        return np.sum(rates*self.mass)/(2*self.n)

    def rates(self,p,kind='fixed'):
        """For fixed, use n x 1 or scalar. Other designs have target *mean* budget p."""
        if kind=='fixed':return np.broadcast_to(p,self.mass.shape).copy()
        weights={'conditional':self.spread,'ambiguous':self.ambiguous.astype(float),
                 'relevant':np.repeat(self.ambiguous.any(1)[:,None],2*self.q,axis=1).astype(float),
                 'record':np.repeat(np.sqrt(.5*(self.mass*self.spread**2).sum(1,keepdims=True)),2*self.q,axis=1)}
        return allocate(weights[kind],self.mass/(2*self.n),p)

    def operator(self,rates):
        """Symmetric representative in sqrt(mu) coordinates. Infeasible edges have zero RHS."""
        assert rates.shape==self.mass.shape and (rates>=0).all() and (rates<=1).all()
        B=self.root[:,:,None]*self.W[None,:,:]
        A=(B*(.5*safe_div(1.-rates,self.mass))[:,None,:])@B.transpose(0,2,1)
        ix=np.arange(self.q**2)
        A[:,ix,ix]+=.5*(rates@self.W.T)
        return A

    def spectral(self):
        """Eigenvalues of the original one-label operator P, and expansion of f."""
        if self._spectral is None:
            eig,vec=np.linalg.eigh(self.operator(np.zeros_like(self.mass)))
            assert eig.min()>-1e-8 and eig.max()<1+1e-8
            eig=np.where(eig<1e-11,0.,np.where(eig>1-1e-11,1.,eig))
            coord=bmv(vec.transpose(0,2,1),self.root*self.f)
            self._spectral=(eig,vec,coord)
        return self._spectral

    def cycle_energy(self):
        val,_,c=self.spectral()
        return ((val==0)*c**2).sum(1)

    def variance_curve(self,p):
        """Minimum expected conditional variance under mu, per record."""
        val,_,c=self.spectral()
        denom=val+(1-val)*p
        val0=(denom==0)&(np.abs(c)>1e-9)
        return np.where(val0,np.inf,safe_div((1.-p)*(1.-val)*c*c,denom)).sum(1)

    def optimal(self,rates):
        """Minimum reference second moment among case-wise, design-unbiased estimators."""
        if (rates==rates[:,0:1]).all():
            val,vec,c=self.spectral()
            den=val+(1-val)*rates[:,0:1]
            part=safe_div(c,den)
        else:
            val,vec=np.linalg.eigh(self.operator(rates))
            c=bmv(vec.transpose(0,2,1),self.root*self.f)
            part=safe_div(c,np.where(val>1e-11,val,0.))
        z=safe_div(bmv(vec,part),self.root)
        out=Score(self.condition(z),z,rates)
        # Unbiasedness is checked for every possible edge, not only the realized one.
        self.check(out)
        return out

    def check(self,rule,tol=1e-7):
        assert rule.one.shape==rule.rate.shape==self.mass.shape and rule.both.shape==self.f.shape
        assert np.isfinite(rule.one).all() and np.isfinite(rule.both).all()
        expectation=.5*(((1.-rule.rate)*rule.one)@self.W.T+(rule.rate@self.W.T)*rule.both)
        gap=np.abs(expectation[self.used]-self.f[self.used]).max()
        if gap>tol:raise ValueError(f'Score is not identifiable at these rates or solver failed, max bias {gap:.4g}')
        return gap

    def optimal_variance(self,rule):
        """Exact variance, conditional on each possible realized edge."""
        no=.5*(((1-rule.rate)*rule.one**2)@self.W.T)
        yes=.5*(rule.rate@self.W.T)*rule.both**2
        return np.where(self.used,np.maximum(0.,no+yes-self.f**2),0.)

    def aipw_variance(self,rates):
        """Conditional-mean imputation plus inverse-probability residual, with identical rates."""
        assert not ((rates==0)&self.ambiguous).any()
        odds=safe_div(1.-rates,rates)
        # Expand the two squared differences in a way that avoids cancellation at p~0.
        return .5*np.where(self.used,np.sum(self.W[None,:,:]*odds[:,None,:]*
                 (self.f[:,:,None]-self.mean[:,None,:])**2,axis=2),0.)

    def fixed_alloc(self,budget,outer=35,inner=24):
        """Allocate before seeing the endpoint by equalizing predicted marginal variance reduction."""
        val,_,c=self.spectral()
        a=c*c*(1-val)
        a[np.abs(c)<1e-10]=0.
        keep=a.sum(1)>0
        if keep.mean()<=budget:return keep.astype(float)[:,None]
        assert 0<budget<1
        v=val[keep]
        w=a[keep]
        high=max(1.,np.max(w.sum(1))/budget**2)
        low=0.
        for _ in range(outer):
            price=.5*(high+low)
            u=np.zeros(len(v)); t=np.ones(len(v))
            for _ in range(inner):
                mid=.5*(u+t)
                mv=(w/(v+(1-v)*mid[:,None])**2).sum(1)
                u=np.where(mv>price,mid,u)
                t=np.where(mv>price,t,mid)
            ps=np.where(t<2**(-inner+1),0.,.5*(u+t))
            ps=np.where(u>1-2**(-inner+1),1.,ps)
            if ps.sum()>self.n*budget:low=price
            else:high=price
        out=np.zeros((self.n,1))
        out[keep,0]=ps
        assert abs(out.mean()-budget)<1e-5
        return out

    def sampled(self,estimated,observed,queried,other_side):
        """Deployment API. observed contains endpoint id (0..2q-1); only provide other_side for queried rows."""
        observed=np.asarray(observed)
        ix=np.arange(self.n)
        resp=estimated.one[ix,observed].copy()
        i=ix[queried]; j=observed[i]
        missing=np.asarray(other_side,dtype=int)
        assert len(missing)==len(i) and ((missing>=0)&(missing<self.q)).all()
        pair=np.where(j<self.q,self.q*j+missing,self.q*missing+j-self.q)
        assert self.used[i,pair].all()
        resp[i]=estimated.both[i,pair]
        return resp
