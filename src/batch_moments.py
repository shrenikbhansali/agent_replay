"""Risk at a fixed table by integrating out all predecessor subsets.

The remaining randomizations sample joint pilot counts and hypergeometric
screen sizes. MSEs in this module are in squared *counts*. Independent of the
callback code for charged outcomes. Design choices are shared via batches.
"""
import numpy as np
import batches as plan
import math


def hg(rng,n,m,k,size=None):
    return rng.hypergeometric(m,np.asarray(n)-m,k,size=size)


def ratios(m,t):
    """First and distinct ordered pair moments among all m screen errors."""
    m=np.asarray(m,dtype=float)[...,None]
    t=np.asarray(t,dtype=float)
    return t/np.maximum(m,1.),t*(t-1)/np.maximum(m*(m-1),1.)


def ascol(*args):
    return [np.asarray(v,float)[...,None] for v in args]


def prefix_mse(n,m,t,s,c,j,raw=False):
    """Unbiased MSE surrogate for the latent mean and its review subsample.

    s may be fixed or the accepted length of a monotone cost quota. For all
    attainable s>=2 use the sample variance identity in the latent prefix.
    If s can be 1, use raw=True for all attainable s at that pilot instead.
    t has last dimension for target. s,c,j,m are scalar or one vector per draw.
    """
    u,v=ratios(m,t)
    s,c,j=ascol(s,c,j)
    assert np.all((s>=1)&(s<=n)&(c<=s)&(j<=c)&((j>0)|(c==0)))
    if raw:
        # Conditional on s,c, the j verifications are uniform among m.
        return ((n*c/s-np.asarray(m)[...,None])*u)**2+(n*c/s)**2*(
                 1/np.maximum(j,1.)-1/np.maximum(np.asarray(m)[...,None],1.))*(u-v)
    assert s.min()>=2
    samplevar=c/s*u-c*(c-1)/(s*(s-1))*v
    added=(n/s)**2*c*(c-j)/np.maximum(j,1.)*(u-v)
    return (n*(n-s)/s)*samplevar+added


def weighted_mse(m,t,c,a,w,j):
    """Extra MSE from a subsample of c unit-weight and a reweighted hits."""
    u,v=ratios(m,t)
    c,a,w,j=ascol(c,a,w,j)
    q=c+a
    assert np.all((j<=q)&((j>0)|(q==0)))
    sq=c+w*w*a
    cross=(c+w*a)**2-sq
    ev=sq/np.maximum(q,1.)*u-cross/np.maximum(q*(q-1),1.)*v
    assert np.all(ev>=-1.e-11)
    return q*(q-j)/np.maximum(j,1.)*np.maximum(ev,0.)


def sparse_mse(m,t,L,h,c,a,j):
    """Unbiased short/long tail case of the four-batch estimator.

    c is the count through batch two, a in the next L-h, j verified overall.
    The first contribution integrates over both a and errors being regressions.
    Conditional on the first two *Y* counts the regressions are still uniform
    among all m hits because the sparse design never uses pilot X responses.
    """
    u,v=ratios(m,t)
    z,l,b=ascol(m-c,L,h)
    st=z/l*u-z*(z-1)/(l*(l-1))*v
    assert np.all((l>=2)&(b>=1)&(b<l))
    return l*b/(l-b)*st+weighted_mse(m,t,c,a,np.asarray(L)/(L-h),j)


def low_mse(m,t,h,c,W):
    """After verification of all c, impute half for extra observed Y hits."""
    u,v=ratios(m,t)
    b,f=ascol(h,c)
    z=m-f
    # D is the number of such extra Y hits in the h-W*c last probes.
    size=b-W*f
    assert np.all(size>=0)
    ED=z*size/b
    VD=ED*(1-z/b)*(b-size)/np.maximum(b-1,1.)
    mean=ED/2-z*u
    mse=mean**2+VD/4+z*(1-z/max(1,m))*(u-v)
    return mse,mean


def two_mse(n,m,t,W,d,c):
    cap=d//W
    u,v=ratios(m,t)
    count=ascol(c)[0]
    # For overload only the checked part of the prefix estimates T.
    loss=weighted_mse(m,t,c,0.,1.,np.minimum(c,cap))
    z=m-count
    mean=-z*u
    mse=loss+mean**2+z*(1-z/max(m,1))*(u-v)
    use=np.asarray(c)<=cap
    # A separate safe placeholder for unused entries.
    ell,local=low_mse(m,t,d,np.minimum(c,cap),W)
    return np.where(use[...,None],ell,mse),np.where(use[...,None],local,mean)


def three_mse(n,m,t,W,L,d,c0,h,a):
    """Condition on every Y count through batch two, including overload."""
    c=c0+a
    j=np.minimum(h//W,c)
    u,v=ratios(m,t)
    w=L/(L-h)
    extra=weighted_mse(m,t,c0,a,w,j)
    z,f,g=ascol(m-c0,w,a)
    first=f*g-z
    sq=(f-1)**2*g+(z-g)
    mse=extra+sq*(u-v)+first**2*v
    mean=first*u
    use=(np.asarray(c0)<d)&(W*c<=h)
    # On inactive entries, c may not be a plausible number of prefix hits
    # at the given h. Set c=m and h>=W*m there for a harmless placeholder.
    elow,local=low_mse(m,t,np.where(use,h,max(1,W*m)),np.where(use,c,m),W)
    return np.where(use[...,None],elow,mse),np.where(use[...,None],local,mean),use


def draw_prefix(rng,n,m,budget,W,r):
    """Exact hypergeometric bridge to the last position with K+W ceil(r*C)<=budget.

    Find the affordable prefix of a uniformly shuffled binary population by
    binary search, sampling counts at midpoints conditional on bracket counts.
    No Gaussian approximations. The terminal (excluded) Y probe is charged.
    """
    m,budget,r=np.broadcast_arrays(np.asarray(m),np.asarray(budget),np.asarray(r))
    assert np.all((m>=0)&(m<=n)&(budget<=n)&(budget>=W+1)&(r>0)&(r<=1))
    def check(c):return np.ceil(r*c).astype(np.int64)
    lo=np.where(n+W*check(m)<=budget,n,0)
    hi=np.full_like(m,n)
    c=np.where(lo==n,m,0)
    d=m.copy()
    while np.any(hi-lo>1):
        k=(lo+hi)//2
        trial=c+hg(rng,hi-lo,d-c,k-lo)
        ok=(k+W*check(trial)<=budget)
        lo=np.where(ok,k,lo);c=np.where(ok,trial,c)
        hi=np.where(ok,hi,k);d=np.where(ok,d,trial)
    j=check(c)
    extra=(lo+W*j<budget).astype(np.int64)
    assert np.all((lo>=1)&(lo+W*j<=budget))
    assert np.all((hi==lo)|(hi+W*check(d)>budget))
    assert np.all((extra==0)|(d==c+1))
    return lo,c,j,extra


def pilot_counts(rng,n,p,cells,reps):
    """cells[mask] counts Y hits with old successes exactly on mask."""
    cells=np.array(cells,dtype=np.int64)
    k=len(cells).bit_length()-1
    assert len(cells)==2**k and k and min(cells)>=0 and sum(cells)<=n
    success=(np.arange(len(cells))[:,None]>>np.arange(k))&1
    categories=np.r_[cells,n-cells.sum()]
    z=rng.multivariate_hypergeometric(categories,p,size=reps)[:,:-1]
    return int(cells.sum()),cells@success,z.sum(axis=1),z@success


def early_rounds(rng,n,m,t,W,reps):
    """Two- and three-round methods from the hierarchy, including bias."""
    out={}
    d=plan.two_parameters(n,W)
    c=hg(rng,n,m,n-d,reps)
    v,bias=two_mse(n,m,t,W,d,c)
    j=np.minimum(c,d//W);screen=n-d+np.maximum(0,d-W*c)
    out['two']=dict(mse=v,bias=bias,Y=screen,J=j,missing=c-j)
    if n<2*W+1:return out
    L,d,alpha=plan.three_parameters(n,W)
    c0=hg(rng,n,m,n-L,reps)
    h=plan.three_reserve(W,L,d,alpha,c0)
    a=hg(rng,L,m-c0,L-h)
    v,bias,use=three_mse(n,m,t,W,L,d,c0,h,a)
    j=np.minimum(c0+a,h//W)
    screen=n-h+use*(h-W*j)
    out['three']=dict(mse=v,bias=bias,Y=screen,J=j,missing=c0+a-j,imputed=use)
    return out


def compare(n,cells,W,reps,seed):
    """Common pilot for all pilot methods, plus independent two/three trials."""
    rng=np.random.default_rng(seed)
    p=plan.pilot(n,W)
    if p<1:raise ValueError('Pilot too small')
    m,t,H,t0=pilot_counts(rng,n,p,cells,reps)
    N=n-p
    mh=m-H;th=t-t0
    budget=N-W*H
    r=plan.rate(H/p,t0/np.maximum(1,H[:,None]),n,W)
    oracle=np.broadcast_to(plan.rate(m/n,t/max(1,m),n,W),r.shape)
    dense=H/p>plan.threshold(n)
    out={}
    unit=np.ones(len(r))
    raw=(budget.min()<2*(1+W))
    for name,rr in [('fit',r),('all',unit),('true_r',oracle)]:
        s=plan.screen_size(n,W,p,H,rr)
        cap=(budget-s)//W
        c=hg(rng,N,mh,s)
        j=np.minimum(c,cap)
        val=prefix_mse(N,mh,th,s,c,j,raw=raw or s.min()<2)
        out['fixed_'+name]=dict(mse=val,Y=p+s,J=H+j,missing=c-j,r=rr,dense=dense)
        if name=='fit':
            # Use the same fixed suffix randomization on the dense branch.
            alt={k:v.copy() for k,v in out['fixed_fit'].items()}
            if not np.all(dense):
                keep=~dense
                L=plan.tail_size(n,W,p,H[keep])
                c1=H[keep]+hg(rng,N,mh[keep],N-L)
                h=plan.sparse_reserve(n,W,H[keep],L,c1)
                a=hg(rng,L,m-c1,L-h)
                q=np.minimum(h//W,c1+a)
                alt['mse'][keep]=sparse_mse(m,t,L,h,c1,a,q)
                alt['Y'][keep]=n-h
                alt['J'][keep]=q
                alt['missing'][keep]=c1+a-q
            out['four']=alt
        s,c,j,extra=draw_prefix(rng,N,mh,budget,W,rr)
        val=prefix_mse(N,mh,th,s,c,j,raw=raw)
        out['rolling_'+name]=dict(mse=val,Y=p+s+extra,J=H+j,missing=c-j,r=rr,dense=dense)
    out.update(early_rounds(rng,n,m,t,W,reps))
    import sentinel_moments
    out.update(sentinel_moments.sample(rng,n,m,t,W,reps))
    return m,t,out


def summarize(n,cells,W,reps,seed):
    m,t,out=compare(n,cells,W,reps,seed)
    result=[]
    for method,stats in out.items():
        loss=stats['mse']
        assert loss.shape==(reps,len(t)) and np.isfinite(loss).all() and loss.min()>-1.e-8
        loss=loss/n**2
        cost=stats['Y']+W*stats['J']
        assert (cost<=n).all() and (stats['missing']>=0).all()
        data=dict(n=n,m=m,W=W,method=method,samples=reps,seed=str(seed),cost=cost.mean(),max_cost=cost.max(),
                  y=stats['Y'].mean(),verified=stats['J'].mean(),unverified=stats['missing'].mean(),
                  share_partial=(stats['missing']>0).mean())
        for k in ['dense','r','imputed']:
            if k in stats:data[k]=stats[k].mean()
        for i in range(len(t)):
            loss_i=loss[:,i]
            u=float(loss_i.mean())
            se=float(loss_i.std(ddof=1)/math.sqrt(reps))
            if 'bias' in stats:
                bias=stats['bias'][:,i]/n
                b=float(bias.mean());sig=float(bias.std(ddof=1)/math.sqrt(reps))
            else:b=sig=0.
            row=dict(**data,side=i+1,t=int(t[i]),mse=u,se=se,bias=b,bias_se=sig,pp=100*math.sqrt(max(0.,u)))
            result.append(row)
    return result
