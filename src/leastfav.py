"""377. Per-task minimax rejection offsets. Lower and upper certificates do not use the real grade."""
from onebit import layout,best,coverage,terms,exact_bias
from functools import lru_cache
from types import SimpleNamespace as NS
import numpy as np,itertools,math,collections
def ball(P):
    """Smallest ball for a small family in R^m within the centered hyperplane, with a mixture certificate."""
    n,m=P.shape
    assert m>=1 and n>=1
    scale=max(1.,np.max(np.abs(P)))
    x=P/scale
    radius=np.sum(x*x,axis=1);dist=radius[:,None]+radius-2*x@x.T
    if dist.max()<1.e-19:
        w=np.eye(n)[0]
        return P[0],w
    # Test the diameter first. A boundary support of at most m points suffices in an (m-1)-plane.
    diam=np.unravel_index(dist.argmax(),dist.shape)
    assert diam[0]!=diam[1]
    def candidates():
        yield diam
        for count in range(3,min(m,n)+1):yield from itertools.combinations(range(n),count)
    for u in candidates():
        U=x[list(u)]
        if len(u)==2:v=np.array([.5,.5])
        else:
            V=U[1:]-U[0]
            H=V@V.T
            try:v=np.linalg.solve(H,.5*np.diag(H))
            except np.linalg.LinAlgError:continue
            v=np.r_[1-v.sum(),v]
        if not np.isfinite(v).all()or v.min() < -1.e-8:continue
        v=np.maximum(0.,v);v/=v.sum()
        center=v@U
        d=np.sum((x-center)**2,axis=1)
        gap=d.max()-v@d[list(u)]
        if gap*scale**2<=1.e-8:
            w=np.zeros(n);w[list(u)]=v
            return center*scale,w
    raise AssertionError((P,dist.max()))
@lru_cache(maxsize=25000)
def solve(p,c,bags):
    p=np.asarray(p);c=np.asarray(c)
    k=len(c)
    assert k>0 and np.isclose(p.sum(),1.)and p.min()>=0 and np.all(c[p==0]==0)
    y=np.zeros((k+1+len(bags),k))
    y[1:k+1]=np.eye(k)
    for i,g in enumerate(bags):y[1+k+i,list(g)]=1.
    sel=p>0;q=p[sel];L=(y*c)[...,sel]
    r=np.sqrt(q)
    # In these coordinates the variance in each world is a squared Euclidean distance.
    Z=L/r-L.sum(1)[:,None]*r
    assert np.max(abs(Z@r))<1.e-9
    v,w=ball(Z)
    off=np.zeros_like(p);off[sel]=-v/r
    assert abs(p@off)<1.e-8
    qvar=np.sum((Z-v)**2,axis=1)
    U=w@y;mu=U@c
    lower=(U[sel]*(1-U[sel])*c[sel]**2/p[sel]).sum()-(w@(y@c)**2-mu**2)
    assert np.allclose(off[sel],mu-U[sel]*c[sel]/q,atol=1.e-8)
    assert np.isclose(lower,w@qvar,atol=1.e-8)
    rmax=qvar.max()
    assert -1.e-8<=rmax-lower<=2.e-8 and abs(w.sum()-1)<1.e-10 and np.all(w>=0)
    return NS(off=off,upper=rmax,lower=lower,weight=w)
def design(a,b,p):
    return solve(tuple(np.asarray(p,float)),tuple(b.coeff),tuple(tuple(t)for t in a.buckets))
def offsets(a,b,p):
    out=design(a,b,p)
    z=np.zeros(a.k)
    half=.5*(b.coeff.sum()-np.divide(b.coeff,p,out=np.zeros(a.k),where=p>0))
    # Zero out coordinates which are never used, including the constant offset.
    half[p==0]=0
    return dict(zero=z,half=half,optimal=out.off)
def check():
    import agent_signals
    from scipy.optimize import minimize
    def demo(b,t):
        a=layout([0,1],b)
        f=best(a,a.worlds[:,0]-a.worlds[:,1])
        r=design(a,f,np.full(2,.5))
        assert abs(r.upper-t)<1.e-10
        print('example',b,r.off,r.upper,r.weight)
    demo([0,1],.25);demo([0,0],1.)
    rng=np.random.default_rng(377)
    num=0;err=0.;gp=0.
    for k in range(1,8):
        for i in range(140):
            bag=rng.integers(0,max(1,k//2+1),k)
            a=layout(np.arange(k),bag)
            coeff=rng.integers(-4,5,k)
            b=best(a,a.worlds@coeff)
            p=rng.uniform(.3,2.,k);p[(coeff==0)&(rng.random(k)<.5)]=0.
            if p.sum()==0:p[0]=1
            p/=p.sum()
            r=design(a,b,p)
            g=r.upper-r.lower;gp=max(gp,g)
            idx=p>0
            # Independent epigraph solver on the raw estimator variables.
            gain=(a.worlds*coeff)[:,idx];q=p[idx]
            scale=max(1,(gain**2/q).sum(1).max())
            def variances(x):
                values=x[None,:-1]+gain/q
                return (q@np.square(values).T-np.square(gain.sum(1)))/scale
            y=np.zeros(len(q)+1);y[-1]=1.
            if len(q)==1:assert abs(r.upper)<1.e-8;continue
            result=minimize(lambda x:x[-1],y,method='SLSQP',
                constraints=[{'type':'eq','fun':lambda x:q@x[:-1]},
                     {'type':'ineq','fun':lambda x:x[-1]-variances(x)}],
                options={'ftol':1.e-11,'maxiter':500})
            val=variances(result.x).max()
            e=abs(val-r.upper/scale)
            assert abs(result.x[:-1]@q)<1.e-7 and e<1.e-6,(result,e,r)
            err=max(err,e);num+=1
        print('done',k,num,err,gp,flush=True)
    print('verified',num,err,gp)
if __name__=='__main__':check()
