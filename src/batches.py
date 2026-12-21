"""Screening with a hard budget of n units and a fixed number of rounds.

See notes 77 and 78. Each Y grade costs one, each previous checkpoint costs
an integer w>=1. The distribution of requests cannot depend on any grade
returned in that same round. The two- and three-round rules are biased,
constructed to control worst normalized squared error over unknown caps.
The four-round rule is design-unbiased on every fixed population. It trades
parallelism against the need to return to a checkpoint loaded earlier.

Use 'audit' with callbacks, or 'requests' with a remote batch interface.
The library has no model, reference label or task-specific dependency.
"""
from dataclasses import dataclass
import math
import numpy as np


def prices(old_cost):
    w=tuple(int(v) for v in old_cost)
    if not w or min(w)<1 or any(i!=j for i,j in zip(w,old_cost)):raise ValueError('Integer costs >=1 required')
    return w


def pilot(n,W):
    return min(int(math.isqrt(math.isqrt(n**3))),n//(4*W))


def threshold(n):
    return n**(-1/12)/32


def min_rate(n):
    return .2*n**(-1/32)


def _slope(x,v,n,W):
    x=np.asarray(x,dtype=float)[...,None]
    v=np.asarray(v,dtype=float)
    x,v=np.broadcast_arrays(x,v)
    floor=min_rate(n)
    A=W*x*x*(1-x)*v*v
    B=x*v*(1-v)
    C=(W*x-1)*B
    if A.shape[-1]==1:
        u,d=A[...,0],B[...,0]
        return np.clip(np.sqrt(np.divide(d,u,out=np.ones_like(d),where=u>0)),floor,1.)
    lo=np.full(A.shape[:-1],floor);hi=np.ones_like(lo)
    for _ in range(55):
        mid=(lo+hi)/2
        r=mid[...,None]
        v0=A*r+B/r+C
        # If all active derivatives are positive, move left. Otherwise the
        # largest optimum is at the point or to its right.
        gt=np.all((A*r*r>B)|(v0<v0.max(axis=-1,keepdims=True)),axis=-1)
        hi=np.where(gt,mid,hi);lo=np.where(gt,lo,mid)
    return np.where(lo==floor,floor,hi)


def rate(x,v,n,W):
    """Largest minimizer of max_i A_i*r+B_i/r+C_i. Last axis holds old models."""
    if int(W)!=W or W<1:raise ValueError
    x=np.asarray(x,dtype=float);v=np.asarray(v,dtype=float)
    if v.ndim==0 or not v.shape[-1]:raise ValueError
    if not np.isfinite(x).all() or np.any(x<0) or np.any(x>1):raise ValueError
    if not np.isfinite(v).all() or np.any(v<0) or np.any(v>1):raise ValueError
    return _slope(x,v,n,W)


def screen_size(n,W,p,H,r):
    """Number of Y calls after a fully verified pilot of size p."""
    rem=n-p-W*np.asarray(H)
    size=np.floor(rem/(1+W*np.asarray(H)*r/p)).astype(np.int64)
    return np.maximum(1,np.minimum(size,rem-W))


def tail_size(n,W,p,H):
    short=np.asarray(H)<=math.log(n)
    extra=(4*W*(np.asarray(H)+1)*n+p-1)//p
    a=max(2*W,math.ceil(n**(1/3)))
    b=max(2*W,math.ceil(n**(23/24)))
    return np.minimum(n-p,np.where(short,np.maximum(a,extra),b))


def sparse_reserve(n,W,H,L,c):
    c=np.asarray(c)
    b=np.where(np.asarray(H)<=math.log(n),1,np.ceil(c**.75+c*n**(-1/48)).astype(np.int64)+1)
    return np.minimum(np.asarray(L)//2,W*(c+b))


def two_parameters(n,W):
    """Reserve d for batch two. Use all n as the charge cap."""
    return min(n-1,max(W,1+math.isqrt(W*n-1)))


def three_parameters(n,W,delta=.25):
    """Finite clamps retain the asymptotic description as n grows."""
    d=max(2,int(math.ceil((1+delta)*math.log(n)/max(.5,math.log(math.log(n))))))
    L=max(2*W,int(math.ceil(n*math.log(d)/d)))
    return min(n-1,L),d,1./math.log(d)


def three_reserve(W,L,d,alpha,c0):
    return np.minimum(L//2,W*(d+np.ceil((1.+alpha)*np.asarray(c0)).astype(np.int64)))


@dataclass(frozen=True)
class Request:
    """Row indices for Y and the common set for all old checkpoints."""
    current:np.ndarray
    previous:np.ndarray
    phase:str


@dataclass(frozen=True)
class Result:
    n:int
    count:np.ndarray
    current:int
    previous:int
    price:int
    rounds:int
    branch:str
    info:dict

    @property
    def fraction(self):
        return self.count/self.n

    @property
    def cost(self):
        return self.current+self.previous*self.price


def checked(value,shape):
    out=np.asarray(value)
    if out.shape!=shape or not np.isin(out,[0,1]).all():raise ValueError('Expected binary grades with shape '+str(shape))
    return out.astype(bool)


def requests(n,old_cost,rng,rounds=4):
    """Generator of Requests. Send back (Y_errors, previous_errors).

    Order within each requested array is part of the protocol. Previous
    errors must have shape (k, len(request.previous)). Either unused panel
    can be None. The StopIteration.value is the Result. Columns with a 1
    are model errors. Uniform randomness must be independent of outcomes.
    """
    w=prices(old_cost);W=sum(w);k=len(w)
    if int(n)!=n or n<1+W:raise ValueError('At least one complete profile must fit')
    if rounds not in (1,2,3,4):raise ValueError
    n=int(n)
    perm=rng.permutation(n)
    used=[0,0,0]
    empty=np.empty(0,dtype=np.int64)
    def ask(phase,Y=empty,X=empty):
        rows=np.asarray(Y,dtype=np.int64);ix=np.asarray(X,dtype=np.int64)
        if not (len(rows) or len(ix)):return np.zeros(0,bool),np.zeros((k,0),bool)
        used[0]+=len(rows);used[1]+=len(ix);used[2]+=1
        assert used[0]+W*used[1]<=n and used[2]<=rounds
        a,b=yield Request(rows.copy(),ix.copy(),phase)
        return (checked(a,(len(rows),)) if len(rows) else np.zeros(0,bool),
                checked(b,(k,len(ix))) if len(ix) else np.zeros((k,0),bool))
    def done(count,branch,**info):
        z=Result(n,np.asarray(count,dtype=float),used[0],used[1],W,used[2],branch,info)
        assert z.count.shape==(k,) and np.isfinite(z.count).all() and z.cost<=n
        return z
    if rounds==1 or rounds==4 and pilot(n,W)<1 or rounds==3 and n<2*W+1:
        rows=perm[:n//(1+W)]
        Y,X=yield from ask('uniform',rows,rows)
        return done((Y&~X).mean(axis=1)*n,'uniform')
    def low(H,d,branch):
        c=len(H);j=min(c,d//W)
        u=d-W*c if c==j else 0
        ix=H if c==j else rng.choice(H,size=j,replace=False)
        y,x=yield from ask('verify',perm[n-d:n-d+u],ix)
        return done((~x).sum(axis=1)*(c/max(1,j))+.5*y.sum(),branch,c=c,j=j,h=d,imputed=len(y))
    def high(positions,L,h,branch,**info):
        c=len(positions);j=min(c,h//W)
        q=positions if j==c else rng.choice(positions,size=j,replace=False)
        mult=np.where(q<n-L,1.,L/(L-h))
        _,x=yield from ask('verify',X=perm[q])
        return done(((~x)*mult).sum(axis=1)*(c/max(1,j)),branch,c=c,j=j,L=L,h=h,**info)
    if rounds==2:
        d=two_parameters(n,W)
        y,_=yield from ask('screen',perm[:n-d])
        return (yield from low(perm[:n-d][y],d,'two'))
    if rounds==3:
        L,d,alpha=three_parameters(n,W)
        y1,_=yield from ask('pilot',perm[:n-L])
        c0=int(y1.sum())
        h=int(three_reserve(W,L,d,alpha,c0))
        y2,_=yield from ask('screen',perm[n-L:n-h])
        hits=np.flatnonzero(np.r_[y1,y2])
        if c0<d and W*len(hits)<=h:
            return (yield from low(perm[hits],h,'three-impute'))
        return (yield from high(hits,L,h,'three-weight',c0=c0))
    p=pilot(n,W)
    y0,_=yield from ask('pilot',perm[:p])
    H=int(y0.sum())
    if H/p<=threshold(n):
        L=int(tail_size(n,W,p,H))
        y1,_=yield from ask('extend',perm[p:n-L])
        h=int(sparse_reserve(n,W,H,L,H+int(y1.sum())))
        y2,_=yield from ask('screen',perm[n-L:n-h])
        hits=np.flatnonzero(np.r_[y0,y1,y2])
        return (yield from high(hits,L,h,'four-sparse',H=H,p=p))
    _,x0=yield from ask('pilot-review',X=perm[:p][y0])
    first=(~x0).sum(axis=1)
    r=float(rate(H/p,first/H,n,W))
    s=int(screen_size(n,W,p,H,r));h=n-p-W*H-s
    y1,_=yield from ask('screen',perm[p:p+s])
    hits=perm[p:p+s][y1];c=len(hits);j=min(c,h//W)
    q=hits if j==c else rng.choice(hits,size=j,replace=False)
    _,x1=yield from ask('verify',X=q)
    count=first+(n-p)*(c/s)*(~x1).sum(axis=1)/max(1,j)
    return done(count,'four-pilot',H=H,p=p,r=r,s=s,h=h,c=c,j=j)


def audit(n,ask_y,predecessors,rng,rounds=4,old_cost=None):
    """Local callback interface, issuing disjoint batches of row ids."""
    old=tuple(predecessors)
    costs=(1,)*len(old) if old_cost is None else tuple(old_cost)
    if len(costs)!=len(old):raise ValueError('Mismatch between prices and old checkpoints')
    job=requests(n,costs,rng,rounds)
    try:
        todo=next(job)
        while True:
            arr=ask_y(todo.current.copy()) if len(todo.current) else None
            previous=[fn(todo.previous.copy()) for fn in old] if len(todo.previous) else None
            todo=job.send((arr,previous))
    except StopIteration as end:
        if not isinstance(end.value,Result):raise RuntimeError('Interrupted callback') from end
        return end.value
