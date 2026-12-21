"""One-score designs on a binary square. See note 54."""
import numpy as np
import square as sq

# Each column is d when f=1_01 and a pure orientation is used
D=sq.shift(sq.SCORE[:,:1],-np.eye(4))


def margin(count):
    z=(count[...,1::2]+.5)/(count[...,1::2]+count[...,::2]+1)
    return 1-z[...,0],z[...,1]


def single(x,y,alpha,method):
    """0 is X=0 and 3 is Y=1. Pure orientations, no discretization."""
    if method=='rare':return np.where(x<=y,0,3)
    fac=(1/alpha-2/np.stack([x,1-x,1-y,y],axis=-1)).clip(0.)
    def risk(t):
        p=np.stack([x-t,t,1-x-y+t,y-t],axis=-1)
        return p@(D*D)-(p@D)**2+fac*p[...,sq.PAIR].prod(-1)
    if method=='prod':r=risk(x*y)
    else:
        assert method=='minimax'
        lo=np.maximum(x+y-1,0.)
        hi=np.minimum(x,y)
        # Recover quadratic by its two endpoints and midpoint.
        l,h,m=risk(lo),risk(hi),risk((lo+hi)*.5)
        v=2*(l+h-2*m);b=h-l-v
        a=(-b/(2*np.minimum(v,-1e-22))).clip(0.,1.)
        r=l+a*(b+v*a)
    return r.argmin(-1)


def best(x,y,t,alpha):
    """Optimal a,b,w for the two direct orientations at an interior t."""
    assert np.all((np.minimum(x,y)>t)&(t>0))
    c=np.sqrt(t*(x-t));e=np.sqrt(t*(y-t))
    h=t*(1-t)
    w=(2*h-e*(c-e)/alpha-2*e*e/y)/(2*t*t*(1/x+1/y-2)+(c-e)**2/alpha)
    w=w.clip(0.,1.)
    goal=np.minimum(alpha,(x+y)*.5)
    z=goal*w*c/(w*c+(1-w)*e)
    small=z<goal-y/2
    big=z>x/2
    a=np.where(small,goal-y/2,np.where(big,x/2,z))
    b=np.where(small,y/2,np.where(big,goal-x/2,goal-z))
    both=alpha>=(x+y)*.5
    a=np.where(both,x/2,a).clip(0.)
    b=np.where(both,y/2,b).clip(0.)
    dx=c**2*(1/a.clip(1e-50)-2/x)
    dy=e**2*(1/b.clip(1e-50)-2/y)
    w=np.where(small|big|both,(2*h+dy)/(4*h+dx+dy),w)
    assert np.all((a>0)|(w<1e-10)) and np.all((b>0)|(1-w<1e-10))
    # Check rounding at inactive boundaries.
    w=np.where(a==0,0.,np.where(b==0,1.,w))
    return a,b,w


def parabola(x,y,a,b,w):
    """Return L,H for risk L*t−H*t^2."""
    u=(2*w-1)**2
    v=(w**2*(1/a.clip(1e-50)-2/x)).clip(0.)
    z=((1-w)**2*(1/b.clip(1e-50)-2/y)).clip(0.)
    return u+v*x+z*y,u+v+z


def solve(x,y,alpha,robust):
    l=np.maximum(0.,x+y-1)
    h=np.minimum(x,y)
    if robust:
        lo=l+(h-l)*1e-10
        hi=h-(h-l)*1e-10
        for _ in range(48):
            t=(lo+hi)*.5
            L,H=parabola(x,y,*best(x,y,t,alpha))
            p=L>2*H*t
            lo=np.where(p,t,lo)
            hi=np.where(p,hi,t)
        t=(lo+hi)*.5
    else:
        t=x*y
    a,b,w=best(x,y,t,alpha)
    L,H=parabola(x,y,a,b,w)
    s=np.clip(.5*L/H.clip(1e-50),l,h)
    return a,b,w,t,t*(L-H*t),s*(L-H*s)


def tables(alpha,robust):
    u=np.arange(1,100)*.01
    x,y=np.meshgrid(1-u,u,indexing='ij')
    a,b,w,t,v,Q=solve(x,y,alpha,robust)
    z=np.zeros_like(a)
    # If both eligible symbols are exhausted, leave the planned surplus on an
    # ineligible stratum using its own constant value. Ignore those draws.
    weights=np.stack([a,(alpha-a-b).clip(0.),z,b],axis=-1)/alpha
    coeff=np.stack([w,z,z,1-w],axis=-1)
    if robust:print('max dual gap',alpha,float(np.max(Q-v)),'median',float(np.median(np.maximum(0,Q-v))))
    return weights,coeff,Q,v,t


class Direct:
    def __init__(self,alpha,robust):
        self.weights,self.coef,self.Q,self.v,self.t=tables(alpha,robust)

    def set(self,count,budget):
        x,y=margin(count)
        # Use exactly the original rounding order for 51
        rate=(count[...,1::2]+.5)/(count[...,1::2]+count[...,::2]+1.)
        idx=np.rint(rate*100).astype(int).clip(1,99)-1
        i=idx[...,0];j=idx[...,1]
        weights=self.weights[i,j]
        coeff=self.coef[i,j]
        sizes=sq.shares(weights,budget)
        # Extra reviews held on a zero-weight symbol should never change
        # the estimator. Move a missing coefficient to the other direct edge.
        hole=(sizes[...,0]==0)&(sizes[...,3]==0)
        if hole.any():
            idx=np.where(x<=y,0,3)
            sizes[...,1]-=hole
            sizes[...,0]+=hole&(idx==0)
            sizes[...,3]+=hole&(idx==3)
        w=np.where(sizes[...,0]==0,0.,np.where(sizes[...,3]==0,1.,coeff[...,0]))
        return sizes,w


def conditional_plan(count,budget,which):
    """No folds required. Only X0/Y1 can have nonzero outcome."""
    x,y=margin(count)
    m=count[...,[0,3]]
    n=np.minimum(budget,m.sum(-1))
    if which=='equal':value=np.ones_like(x)*n/2
    else:
        sd=np.sqrt(np.stack([y*(1-y),x*(1-x)],-1)) if which=='neyman' else 1.
        w=m*sd
        value=w[...,0]*n/w.sum(-1).clip(1e-50)
    lower=np.maximum(m[...,0]>0,n-m[...,1])
    upper=np.minimum(n-(m[...,1]>0),m[...,0])
    num=np.rint(value).astype(int).clip(lower,upper)
    return np.stack([num,n-num],axis=-1)
