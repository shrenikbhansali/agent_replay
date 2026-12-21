"""Hard-cap audit design, signed-world lower certificate, exact finite truth evaluation.

The score is fixed before first labels are seen. All planning and requesting
functions work without paired truth. Estimates accept only paid reveals.
"""
import math
import numpy as np
from minimax import AuditPlan,Request,Projection
from collections import defaultdict


def population_rate(m,b):
    if not (0<=b<=m):raise ValueError((m,b))
    if b==0:return 1.
    if b==m:return 0.
    return math.sqrt(m-b)/(math.sqrt(m-b)+math.sqrt(b*(m-1)))


def prior_concentration(m,b):
    if b==0:return 0.
    if b==m-1:return math.inf
    if not 0<b<m-1:raise ValueError((m,b))
    gamma=1-population_rate(m,b)
    return m*b*(1-gamma)/(m*gamma-b)


def gap_table(p):
    """Symbol probabilities and conditional half-gaps under indistinguishable experiments."""
    assert p.delta>0
    plus=2*np.maximum(0.,p.witness)
    minus=2*np.maximum(0.,-p.witness)
    mass=p.channel@plus
    keep=mass>1e-14
    assert np.allclose(1.,mass.sum()) and np.allclose(p.channel@minus,mass)
    kval=(p.channel@(p.witness*p.f))[keep]/mass[keep]
    mass=mass[keep]
    assert abs(mass@kval-p.delta)<1e-8
    assert np.max(np.abs(kval))<=.5*np.ptp(p.f)+1e-7
    return mass,kval


def upper_tail(mass,values,b):
    """Expected upper order-statistic sum bound from the pooled symbol law of total mass m."""
    assert -1e-12<=b<=mass.sum()+1e-7
    order=np.argsort(-values)
    w=mass[order]
    taken=np.clip(b-(np.cumsum(w)-w),0,w)
    assert abs(taken.sum()-b)<1e-6
    return taken@values[order]


class FinitePlan(AuditPlan):
    def __init__(self,plans):
        super().__init__(plans)
        self.active=np.flatnonzero(self.delta>0)
        self.m=len(self.active)
        self.kappa2=np.array([a.kappa2 for a in plans])
        self.same=(self.m==0 or np.ptp(self.delta[self.active])<1e-12)
        self.ranges=np.array([np.ptp(p.f) for p in plans])
        self.F=float(self.ranges.max())
        self.tail=None

    def make_tail(self):
        if self.tail is not None:return self.tail
        by_id=defaultdict(int)
        for i in self.active:by_id[id(self.plans[i])]+=1
        dense={}
        for i in self.active:
            p=self.plans[i]
            if id(p) in dense:continue
            mass,kval=gap_table(p)
            dense[id(p)]=(mass*by_id[id(p)],kval)
        vals,w=[],[]
        for prob,v in dense.values():
            w.extend(prob);vals.extend(v)
        self.tail=np.array(w),np.array(vals)
        return self.tail

    def lower(self,b,tight=True):
        if not isinstance(b,(int,np.integer)) or b<0:raise ValueError(b)
        if b>=self.m:return 0.
        if b==0:return self.d
        z=upper_tail(*self.make_tail(),b) if tight else .5*b*self.F
        return population_rate(self.m,b)/(1-b/self.m)*max(0.,self.d-z/self.n)

    def design(self,b,replace=None):
        if not isinstance(b,(int,np.integer)) or not 0<=b<=self.n:raise ValueError(b)
        if b>=self.m:
            free=np.flatnonzero(self.delta==0)
            more=free[np.argsort(-self.kappa2[free])[:b-self.m]]
            take=np.r_[self.active,more]
            missed=np.ones(self.n);missed[take]=0.
            return 'verify',0.,missed,take
        if b==0:return 'none',1.,np.ones(self.n),None
        if replace is False and not self.same:raise ValueError('Unequal radii need a different design')
        if self.same and not replace:
            miss=np.ones(self.n)
            miss[self.active]=1-b/self.m
            return 'srs',population_rate(self.m,b),miss,None
        return 'pps',1/(1+math.sqrt(b)),(1-self.prob)**b,None

    def certificate(self,b):
        method,r,miss,_=self.design(b)
        h2=miss@self.kappa2/self.n**2
        weak=self.lower(b,False);low=self.lower(b,True)
        upper=math.sqrt((self.d*r)**2+h2)
        assert weak<=low+1e-7 and low<=upper+1e-7
        return dict(n=self.n,m=self.m,b=b,method=method,d=self.d,active=self.m/self.n,
             leading=self.d/(1+math.sqrt(b)),H=math.sqrt(self.H2),Hrem=math.sqrt(h2),weak=weak,
             lower=low,upper=upper,ratio=low/upper if upper else 1.,
             expected_unique=(1-miss).sum(),equal_delta=self.same)

    def sample(self,b,rng,shrink=True,replace=None):
        method,r,_,exact=self.design(b,replace)
        if method=='verify':ix=exact
        elif method=='none':ix=np.array([],dtype=int)
        elif method=='srs':ix=rng.choice(self.active,size=b,replace=False)
        else:ix=rng.choice(self.n,size=b,replace=True,p=self.prob)
        return Request(ix,np.unique(ix),1-r if shrink else 1.)

    def estimate(self,logs,request,reveals):
        assert len(logs)==self.n
        assert set(reveals)==set(request.unique)==set(request.indices)
        base=np.array([p.h[i] for p,i in zip(self.plans,logs)])
        values={}
        for i,z in reveals.items():
            p=self.plans[i]
            assert 0<=z<len(p.f) and p.channel[logs[i],z]>0
            base[i]=p.channel[:,z]@p.h
            values[i]=p.residual[z]
        if len(reveals)>=self.m and all(i in reveals for i in self.active) and len(request.indices)==len(reveals):
            return (base.sum()+sum(values.values()))/self.n
        if not len(request.indices):return base.mean()
        weights=[values[i]/(self.n*self.prob[i]) for i in request.indices]
        return base.mean()+request.gamma*np.mean(weights)

    def moments(self,truth):
        """Offline evaluation. Verify truth is feasible before evaluating conditional variance."""
        assert len(truth)==self.n
        var=np.empty(self.n);res=np.empty(self.n)
        for i,(p,z) in enumerate(zip(self.plans,truth)):
            assert 0<=z<len(p.f)
            a=p.channel[:,z]
            var[i]=max(0.,a@p.h**2-(a@p.h)**2)
            res[i]=p.residual[z]
        return var,res

    def offline(self,moments,b,shrink=True,replace=None):
        var,res=moments
        method,r,miss,_=self.design(b,replace)
        first_var=miss@var/self.n**2
        gamma=1-r if shrink else 1.
        mu=res.mean()
        resid_var=0.;bias=0.
        if method=='none':bias=-mu
        if method in ('srs','pps'):
            bias=(gamma-1)*mu
            mom=np.square(res[self.active])@(1/self.prob[self.active])/self.n**2
            factor=(self.m-b)/(self.m-1) if method=='srs' else 1.
            resid_var=gamma**2*factor*max(0.,mom-mu**2)/b
        return dict(bias=bias,first_var=first_var,resid_var=resid_var,rmse=math.sqrt(first_var+resid_var+bias**2))

    def bound_alpha(self,b,alpha=.05,shrink=False):
        """Hoeffding: remaining first-symbol error plus independent signed residual mean.
        SRS uses the without-replacement convex-order comparison. Widths are worst over states.
        """
        assert 0<alpha<1
        method,r,_,_=self.design(b)
        bias=self.d*(r if shrink or b==0 else 0.)
        if method=='verify':
            return math.sqrt(2*math.log(2/alpha)*np.dot(self.design(b)[2],self.symbol_proxy())/self.n**2)
        var=sum(self.symbol_proxy())/self.n**2
        if b>0:var+=(self.d*(1-r if shrink else 1))**2/b
        return bias+math.sqrt(2*math.log(2/alpha)*var)

    def symbol_proxy(self):
        return np.array([max(np.ptp(p.h[z>0])**2/4 for z in p.channel.T) for p in self.plans])
