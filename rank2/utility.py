"""Exact marginal grade and paired grade disagreement on random K-subsets."""
import math
from functools import lru_cache
import numpy as np

@lru_cache(None)
def prob(t,k):
    """p[d] is probability that all slots lie in a fixed d-set."""
    if not 1<=k<=t:raise ValueError(k)
    return np.array([math.comb(d,k)/math.comb(t,k) for d in range(t+1)])

def utility(y,s,k):
    """Return n x J probabilities. Ties split uniformly by slot, no jitter."""
    n,t,j=s.shape
    assert y.shape==(n,t)
    divisor=prob(t,k)
    order=np.argsort(s,axis=1,kind='stable')
    g=np.take_along_axis(y[:,:,None],order,axis=1)
    v=np.take_along_axis(s,order,axis=1)
    left=np.concatenate([np.ones((n,1,j),bool),np.diff(v,axis=1)!=0],1)
    right=np.concatenate([left[:,1:],np.ones((n,1,j),bool)],1)
    pos=np.arange(t)[None,:,None]
    a=np.maximum.accumulate(left*pos,axis=1)
    b=np.minimum.accumulate(np.where(right,pos+1,t)[:,::-1],axis=1)[:,::-1]
    weight=(divisor[b]-divisor[a])/(b-a)
    return (weight*g).sum(1)

def _grid(g,sa,sb,t):
    # Bucket by the two weak rank indices. Unused levels are harmless.
    def ranks(s):
        o=np.argsort(s,axis=1,kind='stable')
        z=np.take_along_axis(s,o,axis=1)
        codes=np.zeros(s.shape,np.int32); codes[:,1:]=(np.diff(z,axis=1)!=0).cumsum(1)
        ix=np.empty_like(codes); np.put_along_axis(ix,o,codes,axis=1)
        return ix
    a=ranks(sa);b=ranks(sb)
    n=len(g)
    hit=np.arange(n)[:,None]*t*t+a*t+b
    def reduce(weight):
        c=np.bincount(hit.ravel(),weights=weight,minlength=n*t*t).reshape(n,t,t).astype(np.int32)
        ar=c.cumsum(2,dtype=np.int32)
        br=c.cumsum(1,dtype=np.int32)
        return c,ar-c,br-c,ar.cumsum(1,dtype=np.int32)
    both,a_only,b_only,d=reduce(None)
    gp,ap,bp,_=reduce(g.ravel())
    return both,a_only,b_only,d,ap,bp,gp

def different(y,sa,sb,k,check=False):
    """Exact per-row P(grade differs) with shared K-set and shared uniform priority."""
    n,t=sa.shape
    assert y.shape==sb.shape==sa.shape
    p=prob(t,k)
    def chunk(g,a,b):
        h,x,z,d,x1,z1,h1=_grid(g,a,b,t)
        u=h+x+z
        # A selected item among the union of the two boundary tie groups must
        # rank first by priority in that union. Given it belongs only to A, a
        # selected B item must also exist and its first is uniform by symmetry.
        total=p[d]-p[d-u]
        each=total/np.maximum(u,1)
        def first(r,r1,s,s1):
            other=h+s
            alone=p[d-other]-p[d-u]
            mass=np.where((r>0)&(other>0),each*r-alone,0.)
            f=r1/np.maximum(r,1)
            w=(s1+h1)/np.maximum(other,1)
            return mass*(f*(1-w)+(1-f)*w),mass
        ax,am=first(x,x1,z,z1)
        bz,bm=first(z,z1,x,x1)
        if check:
            np.testing.assert_allclose((each*h+am+bm).sum((1,2)),1,atol=1e-12,rtol=0)
            assert min(am.min(),bm.min())>-1.e-14
        return (ax+bz).sum((1,2))
    return np.concatenate([chunk(y[r:r+24],sa[r:r+24],sb[r:r+24]) for r in range(0,n,24)])

def paired(y,s,k):
    n,t,j=s.shape
    u=utility(y,s,k)
    d=np.zeros((n,j,j))
    for a in range(j):
        for b in range(a):
            q=different(y,s[:,:,a],s[:,:,b],k,check=True)
            d[:,a,b]=d[:,b,a]=q
    delta=u[:,:,None]-u[:,None,:]
    assert np.min(d-np.abs(delta))>-1.e-12 and d.max()<1+1e-12
    return u,d

def mix(y,k):
    n,t=y.shape
    p=prob(t,k)
    a=y.sum(1).astype(int)
    return np.maximum(0,1-p[a]-p[t-a])

def auc(y,s):
    """P(pass > fail) with half ties, NaN off mixed lists."""
    n,t,j=s.shape
    o=np.argsort(s,axis=1,kind='stable')
    v=np.take_along_axis(s,o,axis=1)
    g=np.take_along_axis(y[:,:,None],o,axis=1).astype(bool)
    left=np.concatenate([np.ones((n,1,j),bool),np.diff(v,axis=1)!=0],1)
    right=np.concatenate([left[:,1:],np.ones((n,1,j),bool)],1)
    pos=np.arange(t)[None,:,None]
    a=np.maximum.accumulate(left*pos,axis=1)
    b=np.minimum.accumulate(np.where(right,pos+1,t)[:,::-1],axis=1)[:,::-1]
    cnt=g.sum(1)
    denom=cnt*(t-cnt)
    return np.divide((((a+b-1)*g).sum(1)-cnt*(cnt-1))*.5,denom,
                     out=np.full((n,j),np.nan),where=denom>0)
