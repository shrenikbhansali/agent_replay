"""Conditional risks of the unbiased fixed-round methods. Counts, not rates."""
import numpy as np
import batches as b
import batch_moments as a


def mse(m,t,L,h,c0,count,W,enable=True):
    # count is the positive count 'a' on the last pre-verification wave.
    c=c0+count;j=np.minimum(c,h//W)
    weight=L/(L-h)
    other=a.weighted_mse(m,t,c0,count,weight,j)
    u,v=a.ratios(m,t)
    s=L-h
    chance=count/s
    high=np.maximum(0,h-W*c)*enable
    low=np.maximum(0,h-W*(c+1))*enable
    ask=chance*high+(1-chance)*low
    ask2=chance*high*(high-1)+(1-chance)*low*(low-1)
    z=m-c
    center=chance*high
    hits=ask*z/h
    hits2=hits+ask2*z*(z-1)/np.maximum(h*(h-1),1)
    residual=hits-center
    square=hits2-center*(2*hits-center)
    np.testing.assert_array_less(-1.e-6,square)
    linear,diagonal,bias,second=a.ascol(count*weight-(m-c0),count*(weight-1.)**2+z,residual,square)
    val=other+diagonal*(u-v)+linear**2*v+u*linear*bias+second/4
    return val,u*linear+bias/2,ask


def sample(rng,n,m,t,W,reps):
    out={}
    h=b.two_parameters(n,W)
    c=a.hg(rng,n,m,n-h,reps)
    ell,bias,extra=mse(m,t,n,h,0,c,W)
    j=np.minimum(c,h//W)
    out['two_centered']=dict(mse=ell,bias=bias,Y=n-h+extra,J=j,missing=c-j)
    if n<2*W+1:return out
    L,d,alpha=b.three_parameters(n,W)
    c0=a.hg(rng,n,m,n-L,reps)
    h=b.three_reserve(W,L,d,alpha,c0)
    f=a.hg(rng,L,m-c0,L-h)
    ell,bias,extra=mse(m,t,L,h,c0,f,W,c0<d)
    j=np.minimum(c0+f,h//W)
    out['three_centered']=dict(mse=ell,bias=bias,Y=n-h+extra,J=j,missing=c0+f-j)
    return out
