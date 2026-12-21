"""Minimax design for a finite menu of linear scores and known observation channels.

No method in this module reads outcomes except those supplied by the caller.
Use jobs/cone.sh when applying the conic and duality routines.
"""
from dataclasses import dataclass
import itertools
import math
import numpy as np
from scipy.optimize import minimize,linprog


@dataclass(frozen=True)
class Kind:
    A:np.ndarray      # alphabet x feasible states
    f:np.ndarray      # states x metrics

    def __post_init__(self):
        assert self.A.ndim==self.f.ndim==2
        assert self.A.shape[1]==len(self.f)>0 and self.f.shape[1]>=1
        assert np.allclose(self.A.sum(0),1.) and np.min(self.A)>=0 and np.isfinite(self.f).all()

    @property
    def nullity(self):
        return self.A.shape[1]-np.linalg.matrix_rank(self.A)

    @property
    def k(self):return self.f.shape[1]


def pair_channel(mask,p=.5):
    u,v=np.where(mask)
    a,b=mask.shape
    A=np.zeros((a+b,len(u)))
    A[u,np.arange(len(u))]=p
    A[a+v,np.arange(len(u))]=1-p
    return A


def shifts(a):
    """Worst-case example on a complete 2k x 2k bipartite support."""
    k=len(a);q=2*k
    i,j=np.indices((q,q)).reshape(2,-1)
    h=(j-i)%q
    score=np.diag(a)[h//2]*(1-2*(h%2))[:,None]
    return Kind(pair_channel(np.ones((q,q),bool)),score)


def grid(a,b):
    """Closed form for the table of all transition frequencies on complete supports."""
    u,v=np.indices((a,b)).reshape(2,-1)
    F=np.eye(a*b)
    A=pair_channel(np.ones((a,b),bool))
    h=np.empty((a+b,a*b))
    for i in range(a):h[i]=2*(u==i)/b-1/(a*b)
    for j in range(b):h[a+j]=2*(v==j)/a-1/(a*b)
    # A.T@h correct. Center gauges per cell for rectangular sides.
    kind=Kind(A,F)
    delta=math.sqrt((1-1/a)*(1-1/b))
    r=F-A.T@h
    assert np.allclose(np.linalg.norm(r,axis=1),delta)
    Y=r/(a*b*delta) if delta>0 else np.zeros_like(r)
    return kind,h,delta,Y


def conic(prob):
    import cvxpy as cp
    prob.solve(solver='CLARABEL',tol_gap_abs=1e-9,tol_feas=1e-9,tol_gap_rel=1e-9,max_iter=400)
    if prob.status not in (cp.OPTIMAL,cp.OPTIMAL_INACCURATE):
        raise ArithmeticError(prob.status)
    return prob.value


def vector_radius(t,lam=None,dual=True):
    import cvxpy as cp
    A=t.A
    f=t.f*np.sqrt(lam)[None,:] if lam is not None else t.f
    h=cp.Variable((len(A),t.k))
    p=cp.Problem(cp.Minimize(cp.max(cp.norm(f-A.T@h,axis=1))))
    value=conic(p)
    out=dict(value=value,h=h.value)
    if dual:
        y=cp.Variable(f.shape)
        q=cp.Problem(cp.Maximize(cp.sum(cp.multiply(y,f))),[A@y==0,cp.sum(cp.norm(y,axis=1))<=1])
        d=conic(q)
        assert abs(d-value)<2e-6 and np.abs(A@y.value).max()<1e-7
        assert np.linalg.norm(y.value,axis=1).sum()<1+2e-6
        out.update(lower=d,Y=y.value)
    return out


def scalar_opt(t):
    from minimax import channel_projection
    cols=[channel_projection(t.A,f) for f in t.f.T]
    return np.stack([c.h for c in cols],1),np.array([c.delta for c in cols])


def allocation(v,w,eps=1e-11):
    """Minimize the largest of k second moments. Return both dual and primal values."""
    v=np.asarray(v,dtype=float);w=np.asarray(w,dtype=float)
    m,k=v.shape
    assert len(w)==m and (v>=-1e-12).all() and (w>0).all() and np.isclose(sum(w),1.)
    v=np.maximum(v,0.)
    valid=np.max(v,axis=1)>eps**2
    if not valid.any():
        return dict(p=w.copy(),lam=np.ones(k)/k,lower=0.,upper=0.,moments=np.zeros(k))
    Z=v[valid];W=w[valid]
    def obj(lam):
        r=np.sqrt(np.maximum(Z@lam,1e-28))
        return -W@r,-.5*((W/r)@Z)
    if k>1:
        res=minimize(obj,np.ones(k)/k,method='SLSQP',jac=True,bounds=[(0.,1.)]*k,
                     constraints=[{'type':'eq','fun':lambda x:np.sum(x)-1,'jac':lambda x:np.ones(k)}],
                     options={'maxiter':500,'ftol':1e-13})
        lam=np.maximum(0.,res.x);lam/=lam.sum()
    else:lam=np.ones(1)
    # Sparse support can take SLSQP to a near-zero mixture weight with a
    # large directional derivative. Exchange mass along the largest KKT
    # violation, using a concave one-dimensional bisection until certified.
    for step in range(3000):
        q,neg=obj(lam)
        grad=-neg
        j=int(np.argmax(grad))
        i=int(np.argmin(np.where(lam>0,grad,np.inf)))
        if i==j or grad[j]-lam@grad<=max(1e-10,-2e-8*q):break
        dif=Z[:,j]-Z[:,i]
        def slope(delta):
            alt=lam.copy()
            alt[i]-=delta;alt[j]+=delta
            return (W/np.sqrt(np.maximum(Z@alt,1e-28)))@dif
        lo=0.;hi=lam[i]
        if slope(hi)<0:
            for _ in range(50):
                mid=.5*(lo+hi)
                if slope(mid)>0:lo=mid
                else:hi=mid
        lam[i]-=hi;lam[j]+=hi
    p=np.zeros(m)
    p[valid]=W*np.sqrt(np.maximum(Z@lam,1e-28))
    lb=-obj(lam)[0]
    p/=p.sum()
    moments=(W**2/p[valid])@Z
    ub=math.sqrt(max(0.,np.max(moments)))
    assert ub>=lb-2e-8 and ub-lb<=1e-5*max(lb,1.),(ub,lb)
    return dict(p=p,lam=lam,lower=lb,upper=ub,moments=moments)


def batch_blind(types,w):
    h,d=zip(*[scalar_opt(t) for t in types])
    return dict(h=list(h),**allocation(np.array(d)**2,w))


def projection(t,nu):
    """Least squares for a pilot distribution. The state universe can exceed pilot size."""
    assert len(nu)==len(t.f) and np.min(nu)>=0 and np.isclose(sum(nu),1.)
    d=np.sqrt(nu)[:,None]
    h=np.linalg.lstsq(d*t.A.T,d*t.f,rcond=1e-13)[0]
    v=nu@((t.f-t.A.T@h)**2)
    return h,v


def pilot_fit(types,w,empirical,smooth=.05,reserve=.02):
    assert 0<smooth<=1 and 0<=reserve<=1
    h,v=zip(*[projection(t,(1-smooth)*p+smooth/len(p)) for t,p in zip(types,empirical)])
    a=allocation(v,w)
    a['p']=(1-reserve)*a['p']+reserve*np.ones(len(types))/len(types)
    return dict(h=list(h),pilot_moments=v,**a)


def batch_at(types,w,m,floor=1e-6,max_rate=None):
    """Robust batch cone program at prescribed observable laws m_t. Returns squared value."""
    import cvxpy as cp
    assert len(types)==len(w)==len(m) and np.isclose(np.sum(w),1.)
    k=types[0].k
    z=[];h=[];dual=[]
    assert all(t.k==k for t in types)
    constraints=[]
    moment=0;cost=0
    for t,w0,mu in zip(types,w,m):
        assert len(t.A)==len(mu) and min(mu)>=0 and np.isclose(mu.sum(),1.)
        z0=cp.Variable(len(mu));h0=cp.Variable((len(mu),k));a0=cp.Variable((len(mu),k))
        z.append(z0);h.append(h0);dual.append(a0)
        constraints+=[z0>=floor]
        if max_rate is not None:constraints+=[z0<=max_rate]
        rho=t.A.T@z0
        r=t.f-t.A.T@h0
        slack=t.A.T@a0
        for j in range(k):
            constraints+=[cp.SOC(rho+slack[:,j],cp.vstack([2*r[:,j],rho-slack[:,j]]),axis=0)]
        moment+=w0*(mu@a0)
        cost+=w0*(mu@z0)
    constraints+=[cost==1]
    pr=cp.Problem(cp.Minimize(cp.max(moment)),constraints)
    val=conic(pr)
    assert abs(cost.value-1)<1e-6
    rates=[np.maximum(v.value,floor) for v in z]
    return dict(value=val,z=rates,h=[v.value for v in h],a=[v.value for v in dual],cost=cost.value)


def verify_batch(types,w,m,fit,tol=2e-5):
    """Check the allocations by directly optimizing over the hidden fiber with separate LPs."""
    K=types[0].k
    moment=np.zeros(K);cost=0.
    for t,weight,mu,z,h in zip(types,w,m,fit['z'],fit['h']):
        r=t.f-t.A.T@h;rho=t.A.T@z
        assert rho.min()>0
        cost+=weight*(mu@z)
        for j in range(K):
            val=linprog(-r[:,j]**2/rho,A_eq=t.A,b_eq=mu,bounds=(0,None),method='highs')
            assert val.success
            moment[j]-=weight*val.fun
    assert cost*moment.max()<=fit['value']+tol,(moment,cost,fit['value'])
    return cost*moment


def shift_constant(matrix,weights):
    """Exact nonconvex maximum for small signed-shift families by enumerating metric assignments."""
    A=np.array(matrix);m,k=A.shape
    assert k**m<=1000000
    best=0.
    for z in itertools.product(range(k),repeat=m):
        d=np.bincount(z,np.array(weights)*A[np.arange(m),z],minlength=k)
        value=np.linalg.norm(d)
        if value>best:
            best=value
            lam=(d/value)**2
    return best,lam


def residual_variance(types,w,truth_laws,fit):
    """Exact risk coefficient of the with-replacement estimator given a type-only design."""
    v=[];m=[];base=[]
    for t,nu,h in zip(types,truth_laws,fit['h']):
        r=t.f-t.A.T@h
        v.append(nu@r**2);m.append(nu@r)
        base.append(nu@(t.A.T@(h*h)-(t.A.T@h)**2))
    v=np.asarray(v);m=np.asarray(m);w=np.asarray(w)
    p=fit['p']
    assert (v[p==0]<1e-13).all()
    u=p>0
    moment=(w[u]**2/p[u])@v[u]
    return np.maximum(0.,moment-(w@m)**2),w@np.asarray(base)


def two_batch_indices(counts,pilot_per_type,rng):
    """Batched pilot sampling without knowledge of any labels."""
    assert np.min(counts)>0 and pilot_per_type>=1
    return [rng.integers(n,size=pilot_per_type) for n in counts]


def draw(types,logs,z,B,rng):
    """Only first logs and planned intensities required. z can also vary by case in a cross-fit."""
    u=np.concatenate([rate[L] if rate.ndim==1 else rate[np.arange(len(L)),L] for L,rate in zip(logs,z)])
    assert u.min()>=0 and u.sum()>0
    return rng.choice(len(u),size=B,replace=True,p=u/u.sum())


def estimate(types,logs,z,h,ids,reveals):
    """Fixed design estimator, accepting only revealed states keyed by global example index."""
    assert set(reveals)==set(ids)
    counts=np.asarray(list(map(len,logs)));n=counts.sum()
    offsets=np.r_[0,np.cumsum(counts)]
    base=sum(v[L].sum(0) for v,L in zip(h,logs))/n
    c=sum(v[L].sum() for v,L in zip(z,logs))/n
    adj=np.zeros_like(base)
    for i in ids:
        k=np.searchsorted(offsets,i,side='right')-1
        s=reveals[i]
        col=types[k].A[:,s]
        assert col[logs[k][i-offsets[k]]]>0
        adj+=(types[k].f[s]-col@h[k])/(col@z[k])
    return base+c*adj/len(ids)
