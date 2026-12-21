"""Finite information vs imperfect visits, with exact past-type disclosure.

The histogram reduction uses the symmetry of a uniformly drawn multiset permutation.
All local program distributions are independent of neural training or model scores.
"""
from functools import lru_cache
from math import log2
from visit_codes import options,risk,space,advance,mass
from itertools import product
import numpy as np

def categorical(p,beta):
    """Rows are true types, columns are guessed types."""
    p=np.asarray(p,float)
    assert beta>=0 and abs(sum(p)-1.)<1e-10 and min(p)>0
    x=2.**(-beta)
    if x==1:
        q=np.zeros(len(p));q[np.argmax(p)]=1
    else:
        active=np.ones(len(p),bool)
        for _ in range(len(p)):
            level=(1+(active.sum()-1)*x)/p[active].sum()
            other=p*level>x
            if (other==active).all():break
            assert other.any() and (other<=active).all()
            active=other
        q=np.maximum(p*level-x,0)/(1-x)
    q/=q.sum()
    err=1-np.eye(len(p))
    z=np.power(x,err)@q
    channel=q[None,:]*np.power(x,err)/z[:,None]
    dist=np.sum(p[:,None]*channel*err)
    f=-p@np.log2(z)
    assert abs(np.sum(p[:,None]*channel)-1)<1e-8
    assert np.max(abs(p@channel-q))<1e-8
    assert np.max((p/z)@np.power(x,err))<1+1e-8
    return f,dist,q,channel,z

@lru_cache(None)
def reach(root):
    """Expected number of visits to each nonempty prefix histogram."""
    states={root:1.}
    for m in reversed(range(1,sum(root)+1)):
        for c in [c for c in states if sum(c)==m]:
            for j,a in enumerate(c):
                child=advance(c,j)
                states[child]=states.get(child,0)+states[c]*a/m
    assert abs(states.pop(())-1)<1e-9 and abs(sum(states.values())-sum(root))<1e-9
    return tuple(states.items())

@lru_cache(None)
def frontier(root,beta):
    f=d=0
    for c,w in reach(root):
        p=np.array(c)/sum(c)
        u,v,*_=categorical(p,beta)
        f+=w*u
        d+=w*v
    return d,f-beta*d,f

def at_cost(c,mean_k):
    if mean_k>=risk(c)/space(c)-1e-10:return 0.,0.
    if mean_k<1e-11:return log2(space(c)),float('inf')
    lo=0.;hi=60.
    for _ in range(46):
        mid=(lo+hi)/2
        if frontier(c,mid)[0]>mean_k:lo=mid
        else:hi=mid
    beta=(lo+hi)/2
    d,info,f=frontier(c,beta)
    assert abs(d-mean_k)<1e-8
    return f-beta*mean_k,beta

def weighted_choice(weights,partitions,x):
    """Highest return decision tree. Supports partially separating exogenous requests."""
    n=len(weights)
    @lru_cache(None)
    def node(t,live):
        idx=[i for i in range(n)if live>>i&1]
        if t==len(partitions)or len(idx)<=1:
            return sum(weights[i]for i in idx),np.zeros(n,int)
        best=-1
        for mask in partitions[t]:
            yes=live&mask
            if not yes:continue
            if yes==live:return node(t+1,live)
            no=live^yes
            a,v=node(t+1,yes)
            b,w=node(t+1,no)
            val=a+x*b
            if val>best:
                best=val
                opt=v+w+np.array([no>>i&1 for i in range(n)])
        assert best>=0
        return best,opt
    best,cost=node(0,(1<<n)-1)
    assert abs(weights@np.power(x,cost)-best)<1e-9
    return best,cost

def solve(p,parts,beta,tol=1e-6,steps=64):
    """Fully corrective column generation. A primal value and verified lower bound in bits."""
    from scipy.optimize import minimize
    p=np.array(p,float);p=p/p.sum()
    x=2.**(-beta)
    first=[weighted_choice(np.eye(len(p))[i],parts,x)[1]for i in range(len(p))]
    d=np.unique(first,axis=0)
    q=np.full(len(d),1./len(d))
    for j in range(steps):
        a=np.power(x,d)
        def obj(u):
            z=u@a
            return -p@np.log(z),-a@(p/z)
        result=minimize(obj,q,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(q),
                      constraints=[dict(type='eq',fun=lambda u:u.sum()-1,jac=lambda u:np.ones_like(u))],
                      options={'ftol':1e-13,'maxiter':250})
        q=np.maximum(0,result.x);q=q/q.sum()
        z=q@a
        g,opt=weighted_choice(p/z,parts,x)
        gap=log2(g)
        assert gap>=-1e-8 and np.isfinite(gap)
        value=float(-p@np.log2(z))
        dist=(q*(d*a@(p/z))).sum()
        if gap<tol or (d==opt).all(1).any()or j==steps-1:break
        d=np.vstack([d,opt])
        q=np.r_[q*.999,.001]
    return dict(upper=value,lower=value-max(0.,gap),distortion=dist,steps=j+1,weights=q,d=d,Z=z,G=max(g,1.))

