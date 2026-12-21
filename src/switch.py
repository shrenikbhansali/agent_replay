"""Audit fixed cases with all Y calls first and one verification batch.

Binary inputs are errors (True means wrong). Targets are Y & ~X_i. The
total hard budget is n, a Y costs one and old costs are positive integers.
No estimate of the error rate is needed. See notes 85 for caveats. Use
requests() for asynchronous jobs, audit() for local functions. Both return
a batches.Result. No model-specific dependency or free cached predictions.
"""
import numpy as np
import math
from batches import prices,Request,Result,checked


def pilot(n,W):
    return math.floor(n*min(.25,.5*(n/W)**(-1/8)))


def threshold(n,W):
    return min(.08,.25*(n/W)**(-1/12))


def sparse(n,W,p,H):
    return W*np.asarray(H,dtype=float)/p<=threshold(n,W)


def suffix(n,W,p,H):
    """Number of cases left after the second Y batch on the sparse branch."""
    f=(np.asarray(H,dtype=float)+.5)*(W/p)
    return np.clip(np.ceil(2*n*f**.75),2*W,n-p).astype(np.int64)


def reserve(n,W,L,c):
    """Reserve for predecessor calls, decided before the final Y screen."""
    L,c=np.broadcast_arrays(np.asarray(L),np.asarray(c))
    alpha=L.astype(float)/n
    rho=(n/W)*alpha**2
    extra=1+np.floor(c*alpha/(1-alpha)+.125*rho*np.log1p(c/rho)).astype(np.int64)
    return np.minimum(L//2,W*(c+extra))


def slope(y,x):
    """Capped saddle rate with effective charge y and prevalence term x.

    Solves the strictly bracketed root for the worst conditional composition.
    x>.5 uses the conservative value .5 only in the prevalence term.
    """
    x,y=np.broadcast_arrays(np.minimum(.5,np.asarray(x,float)),np.asarray(y,float))
    lo=np.zeros_like(y);hi=np.ones_like(y)
    for _ in range(60):
        r=(lo+hi)/2
        d=(1-r)+y*r
        above=(y*(1-x)*r*r)*(d+2)>=d
        lo=np.where(above,lo,r);hi=np.where(above,r,hi)
    return hi


def dense_reserve(n,W,p,H,simple=False):
    """Remaining old cost on the high-prevalence branch."""
    x=np.asarray(H,dtype=float)/p
    y=W*x
    r=np.minimum(y,1.) if simple else y*slope(y,x)
    a=np.maximum(math.sqrt(p/n),1/(1+r))
    K=np.floor(n*a).astype(np.int64)
    return np.clip(n-K,W,n-p-1)


def requests(n,old_cost,rng,simple=False):
    """Yield at most three current-grade requests and one old-grade request.

    For a current request send (Y, None), Y of length len(req.current).
    For a verification request send (None, X), X has k rows, one per old
    model, and len(req.previous) columns. Only nonempty requests are issued.
    """
    w=prices(old_cost);W=sum(w);k=len(w)
    if int(n)!=n or n<W+1:raise ValueError('need budget for a complete profile')
    n=int(n)
    order=rng.permutation(n)
    empty=np.empty(0,np.int64)
    if n<16*W:
        # Give every checkpoint a contiguous wave, even on small tables.
        rows=order[:n//(1+W)]
        y,_=yield Request(rows.copy(),empty,'uniform')
        y=checked(y,(len(rows),))
        hits=rows[y];c=len(hits)
        v=np.zeros(k,float)
        if c:
            _,x=yield Request(empty,hits.copy(),'verify')
            v=(~checked(x,(k,c))).sum(axis=1)*n/len(rows)
        return Result(n,v,len(rows),c,W,1+int(c>0),'switch-small',dict(c=c,j=c))
    p=pilot(n,W)
    y,_=yield Request(order[:p].copy(),empty,'pilot')
    first=checked(y,(p,));H=int(first.sum())
    rounds=1
    if sparse(n,W,p,H):
        L=int(suffix(n,W,p,H))
        if n-L>p:
            y,_=yield Request(order[p:n-L].copy(),empty,'extend')
            first=np.concatenate((first,checked(y,(n-L-p,))))
            rounds+=1
        c=int(first.sum())
        h=int(reserve(n,W,L,c))
        branch='switch-sparse'
    else:
        L=n-p;c=H
        h=int(dense_reserve(n,W,p,H,simple))
        branch='switch-simple' if simple else 'switch-saddle'
    assert W<=h<L
    y,_=yield Request(order[n-L:n-h].copy(),empty,'screen')
    late=checked(y,(L-h,))
    rounds+=1
    positions=np.flatnonzero(np.r_[first,late])
    C=len(positions);j=min(C,h//W)
    out=np.zeros(k,float)
    if j:
        q=positions if j==C else rng.choice(positions,size=j,replace=False)
        _,x=yield Request(empty,order[q].copy(),'verify')
        flags=~checked(x,(k,j))
        weights=np.where(q<n-L,1.,L/(L-h))
        out=(flags*weights).sum(axis=1)*(C/j)
        rounds+=1
    else:assert not C
    ans=Result(n,out,n-h,j,W,rounds,branch,dict(p=p,H=H,L=L,h=h,c=c,C=C,j=j))
    assert ans.cost<=n and ans.rounds<=4
    return ans


def audit(n,ask_y,predecessors,rng,old_cost=None,simple=False):
    """Evaluate the audit with indexed callbacks, one model at a time."""
    old=tuple(predecessors)
    costs=(1,)*len(old) if old_cost is None else tuple(old_cost)
    if len(costs)!=len(old):raise ValueError('need one price per predecessor')
    gen=requests(n,costs,rng,simple)
    try:
        request=next(gen)
        while True:
            if len(request.current):
                response=(ask_y(request.current.copy()),None)
            else:
                response=(None,[fn(request.previous.copy()) for fn in old])
            request=gen.send(response)
    except StopIteration as stop:
        if not isinstance(stop.value,Result):raise RuntimeError('interrupted query')
        return stop.value
