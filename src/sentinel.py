"""Unbiased two/three-round audits, companion to batches.py. See note 81."""
import numpy as np
import batches as b


def requests(n,old_cost,rng,rounds):
    """Use the same generator protocol as batches.requests."""
    w=b.prices(old_cost);W=sum(w);k=len(w)
    if int(n)!=n or n<W+1 or rounds not in [2,3]:raise ValueError
    n=int(n)
    if rounds==3 and n<2*W+1:
        return (yield from b.requests(n,w,rng,1))
    ix=rng.permutation(n);empty=np.empty(0,dtype=int)
    if rounds==3:
        L,d,alpha=b.three_parameters(n,W)
        y,_=yield b.Request(ix[:n-L].copy(),empty,'pilot')
        y=b.checked(y,(n-L,))
        c0=int(y.sum())
        h=int(b.three_reserve(W,L,d,alpha,c0))
        enable=c0<d
    else:
        L=n;h=b.two_parameters(n,W)
        c0=0;y=np.empty(0,bool);enable=True
    s=L-h
    y1,_=yield b.Request(ix[n-L:n-h].copy(),empty,'screen')
    y1=b.checked(y1,(s,));a=int(y1.sum())
    positions=np.flatnonzero(np.r_[y,y1])
    c=len(positions);j=min(c,h//W)
    assert c==c0+a
    take=positions if j==c else rng.choice(positions,size=j,replace=False)
    # Leave a uniformly chosen row out of the determination of B.
    if enable:
        hit=int(y1[rng.integers(s)])
        B=max(0,h-W*(c+1-hit))
        center=(a/s)*max(0,h-W*c)
    else:B=0;center=0.
    assert W*j+B<=h and (j>0 or c==0)
    value=np.zeros(k)
    if j or B:
        extra,x=yield b.Request(ix[n-h:n-h+B].copy(),ix[take].copy(),'verify')
        if j:
            z=b.checked(x,(k,j))
            value=(c/j)*((~z)*np.where(take<n-L,1.,L/s)).sum(axis=1)
        if B:value+=.5*b.checked(extra,(B,)).sum()
    value-=.5*center
    return b.Result(n,value,n-h+B,j,W,rounds-int(j+B==0),'centered-'+str(rounds),
                    dict(L=L,h=h,c0=c0,a=a,c=c,j=j,B=B,center=center))


def audit(n,ask_y,predecessors,rng,rounds,old_cost=None):
    old=tuple(predecessors)
    costs=(1,)*len(old) if old_cost is None else tuple(old_cost)
    if len(costs)!=len(old):raise ValueError
    job=requests(n,costs,rng,rounds)
    try:
        ask=next(job)
        while True:
            arr=ask_y(ask.current.copy()) if len(ask.current) else None
            other=[fn(ask.previous.copy()) for fn in old] if len(ask.previous) else None
            ask=job.send((arr,other))
    except StopIteration as end:
        if not isinstance(end.value,b.Result):raise RuntimeError('Interrupted callback') from end
        return end.value
