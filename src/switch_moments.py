"""Risk kernels for an audit with one wave of old-model calls (note 85).

For fixed m the full t-curve is determined by two coefficients P,Q.
They multiply t(m-t)/(m(m-1)) and t(t-1)/(m(m-1)) respectively.
Only the latter remains at t=m; for m=1 we instead use Q*t.
All risks are in counts. No grades from previous models are simulated.
"""
import math
import numpy as np
import switch
from batch_moments import hg
from round_synth import hyper


def kernel(m,L,h,c,a,j):
    """Condition on c early hits, a late hits and j verifications.

    The Y variance component is integrated over the entire late screen,
    so this kernel is averaged over a. The X component is conditional on
    both hit counts, averaged over their latent success indicators.
    """
    L,h,c,a,j=np.broadcast_arrays(*[np.asarray(v,dtype=float) for v in (L,h,c,a,j)])
    C=c+a
    assert np.all((0<=j)&(j<=C)&((j>0)|(C==0))&(C<=m))
    assert np.all((0<h)&(h<L)&(a<=L-h)&(m-c<=L))
    Z=m-c
    d=h/(L-h)
    V=Z*d
    q=V*(L-Z)/(L-1)
    r=(C-j)/np.maximum(j,1.)
    p=V+r*(c+a*(1+d)**2)
    q=q+r*c*a*d**2/np.maximum(C-1,1.)
    assert np.isfinite(p+q).all() and min(p.min(),q.min())>=0
    return p,q


def evaluate(m,t,p,q):
    if m<2:return q*t
    return p*(t*(m-t)/(m*(m-1)))+q*(t*(t-1)/(m*(m-1)))


def worst(m,p,q):
    """Maximize the finite curve on the integer lattice."""
    if m==0:return 0,0.
    if m==1 or p<=q:return m,q
    t=min(m,max(0,int(round((m*p-q)/(2*(p-q))))))
    return t,evaluate(m,t,p,q)


def design(n,W,H,c=None,simple=False):
    p=switch.pilot(n,W)
    islow=switch.sparse(n,W,p,H)
    L=np.where(islow,switch.suffix(n,W,p,H),n-p)
    if c is None:return islow,L
    h=np.where(islow,switch.reserve(n,W,L,c),switch.dense_reserve(n,W,p,H,simple))
    return h


def exact(n,W,m,simple=False):
    """Sum all Y count histories for a moderate hit count."""
    assert n>=16*W
    p=switch.pilot(n,W)
    history=[];suffix=[];early=[];chances=[]
    for H,p0 in zip(*hyper(n,m,p)):
        L=int(design(n,W,H)[1])
        k,mass=hyper(n-p,m-H,n-p-L)
        history.extend([H]*len(k));suffix.extend([L]*len(k))
        early.extend(H+k);chances.extend(p0*mass)
    H,L,c=map(np.asarray,[history,suffix,early])
    h=design(n,W,H,c,simple)
    total=py=pv=b=pr=0.
    for i,(l,skip,old,prob) in enumerate(zip(L,h,c,chances)):
        a,mass=hyper(l,m-old,l-skip)
        j=np.minimum(old+a,skip//W)
        P,Q=kernel(m,l,skip,old,a,j)
        py+=prob*(n-skip)
        pv+=prob*(mass@j)
        total+=prob
        b+=prob*mass[old+a>j].sum()
        pr+=prob*int(switch.sparse(n,W,p,H[i]))
        if i==0:u=v=0.
        u+=prob*(mass@P);v+=prob*(mass@Q)
    assert abs(total-1)<1.e-10 and py+W*pv<=n+1.e-6
    return dict(p=u,q=v,cost=py+W*pv,y=py,verified=pv,sparse=pr,share_partial=b)


def draws(n,W,m,reps,seed):
    """Common H, c counts. Suffix counts shared wherever designs match."""
    p=switch.pilot(n,W)
    rng=np.random.default_rng(seed)
    H=hg(rng,n,m,p,reps)
    low,L=design(n,W,H)
    c=H+hg(rng,n-p,m-H,n-p-L)
    out={}
    for simple,name in ((False,'switch'),(True,'simple')):
        h=design(n,W,H,c,simple)
        if simple:
            match=(h==previous)
            old=a
            a=old.copy();diff=~match
            if diff.any():a[diff]=hg(rng,L[diff],m-c[diff],L[diff]-h[diff])
        else:a=hg(rng,L,m-c,L-h)
        j=np.minimum(c+a,h//W)
        assert np.all(n-h+W*j<=n)
        P,Q=kernel(m,L,h,c,a,j)
        out[name]=dict(p=P,q=Q,cost=n-h+W*j,y=n-h,verified=j,sparse=low,share_partial=(j<c+a))
        previous=h
    return out


def rows(n,W,m,targets,reps=65536,seed=None):
    if seed is None:seed=[85113,n,W,m]
    if n<16*W:
        # v1 small-N fallback is uniform on Y and exhaustive on observed hits.
        s=n//(1+W)
        A=(n-s)/(s*(n-1))
        small=dict(p=m*(n-1)*A,q=m*(n-m)*A,cost=s*(1+W*m/n),y=s,verified=s*m/n,
                   sparse=0.,share_partial=0.)
        data={key:small for key in ('switch','simple')}
        reps=0
    elif m<=20:
        data={name:exact(n,W,m,simple) for name,simple in [('switch',False),('simple',True)]}
        reps=0
    else:data=draws(n,W,m,reps,seed)
    records=[]
    for name,item in data.items():
        p=item['p'];q=item['q']
        mu={k:float(np.mean(v)) for k,v in item.items()}
        best,loss=worst(m,mu['p'],mu['q'])
        risk=evaluate(m,best,p,q)
        sd=float(np.std(risk,ddof=1)/np.sqrt(reps)) if reps else 0.
        norm=n/(W*max(m,1)**2)
        base=dict(n=n,W=W,m=m,method=name,**mu,reps=reps,seed=str(seed) if reps else '',
               argmax=best,worst=loss*norm,worst_se=sd*norm)
        for i,number in enumerate(targets,1):
            t=int(number)
            v=evaluate(m,t,p,q)
            est=float(np.mean(v))
            se=float(np.std(v,ddof=1)/np.sqrt(reps)) if reps else 0.
            assert est<=loss+max(1.e-10,1.e-12*loss)
            records.append(dict(**base,side=i,t=t,mse=est/n**2,se=se/n**2,pp=100*math.sqrt(est)/n,
                            ratio=norm*est,ratio_se=norm*se))
    return records
