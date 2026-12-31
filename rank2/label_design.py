"""All-budget sampling plans from known scores. No human grades are inputs."""
from math import comb
import numpy as np
from scipy.optimize import minimize

def selection(s,w):
    """Winner probabilities including row weights. Return K x judge x flattened slot."""
    n,t,j=s.shape
    assert 2<=t<=64 and np.isfinite(s).all() and np.all(w>=0) and abs(w.sum()-1)<1.e-10
    # Count strictly higher and weakly higher candidates. For slots in [a,b)
    # the block receives the mass of hitting that block but no earlier block.
    a=(s[:,:,None,:]<s[:,None,:,:]).sum(2)
    b=(s[:,:,None,:]<=s[:,None,:,:]).sum(2)
    h=[]
    for k in range(2,t+1):
        c=np.array([comb(t-r,k) for r in range(t+1)],np.int64)
        q=(c[a]-c[b]).astype(float)/((b-a)*float(c[0]))
        assert np.max(abs(q.sum(1)-1))<1e-11
        h.append((q*w[:,None,None]).transpose(2,0,1).reshape(j,n*t))
    return np.array(h)

def rows(P):
    i,j=np.triu_indices(P.shape[1],1)
    return (P[:,i]-P[:,j]).reshape(-1,P.shape[2])

def cap(priority,b,lo=None):
    """Solve p_i = min(1,max(lo_i,c priority_i)) with integer size b."""
    h=np.asarray(priority,dtype=float)
    if lo is None:lo=np.zeros_like(h)
    lo=np.asarray(lo,dtype=float)
    assert h.ndim==1 and np.isfinite(h).all() and np.all(h>=0)
    assert 0<=lo.min()<=lo.max()<=1 and 0<b<=len(h) and lo.sum()<b+1e-9
    # Start with all free, then fix bounds only in direction of the new root.
    if b==len(h):return np.ones_like(h)
    live=h>0;p=lo.copy()
    if live.sum()+lo[~live].sum()<=b:
        p[live]=1
        remain=b-p.sum()
        if remain>1.e-12:p[~live]+=(1-p[~live])*remain/(1-p[~live]).sum()
    else:
        for _ in range(len(h)+1):
            idx=np.flatnonzero(live)
            if not len(idx):break
            c=(b-p[~live].sum())/h[idx].sum()
            v=c*h[idx]
            p[idx]=np.clip(v,lo[idx],1.)
            err=p.sum()-b
            if abs(err)<1e-11:break
            hit=v<lo[idx] if err>0 else v>1
            if not hit.any():
                if abs(err)<1.e-8:break
                raise ArithmeticError('no active threshold')
            live[idx[hit]]=False
    assert abs(p.sum()-b)<1.e-8 and np.all(p>=lo) and p.max()<=1
    return p

def dual(A,b,floor=None,tol=.002,rounds=24):
    """Fully corrective restricted dual, reporting a feasible solution and weak dual gap."""
    G=np.ascontiguousarray(A*A);m,n=G.shape
    if b==n:return np.ones(n),dict(upper=0.,lower=0.,steps=0,gap=0.)
    avg=G.mean(0)
    assert np.all(avg>0)
    if floor is None:floor=np.zeros(n)
    x=cap(np.sqrt(avg),b,floor)
    def costs(p):
        assert p.min()>0
        return G@((1-p)/p)
    z=costs(x);best=float(z.max());lower=0.
    if best<1.e-25:return x,dict(upper=best,lower=lower,steps=0,gap=0.)
    scale=best
    active=[];warm=[]
    delta=1.e-7
    for step in range(rounds):
        if lower>=best*(1-tol):break
        add=[int(i) for i in np.argsort(-z,kind='stable') if i not in active][:4]
        if step>0 and not add:break
        if len(warm):
            warm=np.r_[warm*.98,np.full(len(add),.02/len(add))]
        else:warm=np.full(len(add),1/len(add))
        active+=add
        h=G[active]
        def obj(lam):
            g=(1-delta)*(lam@h)+delta*avg
            p=cap(np.sqrt(np.maximum(g,0)),b,floor)
            a=(1-p)/p
            return -float(a@g)/scale,-(1-delta)*(h@a)/scale
        sol=minimize(obj,warm,method='SLSQP',jac=True,bounds=[(0,1)]*len(active),
            constraints=[dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones_like(v))],
            options=dict(ftol=1.e-10,maxiter=70))
        assert np.isfinite(sol.x).all()
        warm=np.maximum(sol.x,0.);warm/=warm.sum()
        g=(1-delta)*(warm@h)+delta*avg
        u=cap(np.sqrt(g),b,floor)
        z=costs(u)
        # Weak dual by a scalar Lagrange multiplier. This remains valid even if
        # the bound projection is imperfect or SLSQP ends early.
        free=(u<1)&(u>floor)
        if free.any():lam=float(np.median(g[free]/u[free]**2))
        else:lam=float(g[u==1].min()) if np.any(u==1) else 0.
        minimum=np.clip(np.sqrt(g/lam),floor,1.) if lam else np.ones_like(g)
        lb=float(np.sum(g*((1-minimum)/minimum)+lam*minimum)-lam*b)
        lower=max(lower,lb)
        if z.max()<best:best=float(z.max());x=u
    assert lower<=best+1.e-9
    return x,dict(upper=best,lower=lower,steps=step+1,gap=max(0.,(best-lower)/best))

def make(P,b,requested=None):
    A=rows(P);n=A.shape[1]
    env=np.max(abs(A),0);active=env>0
    raw=P.max(axis=(0,1))
    if not active.any():
        return dict(Uniform=(np.zeros(n),{}))
    aa=A[:,active]
    u=min(b,int(active.sum()))
    e=env[active]
    a=cap(e,u)
    def scatter(x):
        v=np.zeros(n);v[active]=x
        return v
    full=np.ptp(P[-1],axis=0)[active]
    if full.sum()>0:full=.9*full/full.sum()+.1*e/e.sum()
    else:full=e.copy()
    specs=dict(Uniform=np.ones_like(e),Norm=np.linalg.norm(aa,axis=0),Sum=abs(aa).sum(0),
        Envelope=e,Focus=full)
    out={k:(scatter(cap(r,u)),{}) for k,r in specs.items()}
    out['Absolute']=(cap(raw,b),{})
    for name,lo in [('Variance',None),('Range',.5*a)]:
        if requested is not None and name not in requested:continue
        p,info=dual(aa,u,lo)
        out[name]=(scatter(p),info)
    return out

def bernoulli(p,b):
    # Independent indicators with expectation at least a Bernstein safety buffer below b.
    # The root of mu + sqrt(2 mu log(1000)) + 2/3 log(1000) = b.
    a=np.log(1000.)
    if b<8:raise ValueError('small budget')
    mu=(np.sqrt(b-a/6)-np.sqrt(a/2))**2
    return p*(mu/p.sum()) if mu<p.sum() else p.copy()

def radii(A,p,alpha=.05):
    """Pivotal interval radii in normalized utility units."""
    assert np.max(abs(A[:,p==0]),initial=0)==0
    keep=(p>0)&(p<1)
    a=A[:,keep];q=p[keep]
    V=(a*a)@((1-q)/q)
    H=np.max(np.abs(a)/q,axis=1,initial=0)
    L=np.log(2*len(A)/alpha)
    return np.sqrt(L*V)+(L/3)*H,V

import ctypes as C
from functools import lru_cache
import tempfile,subprocess
from pathlib import Path

@lru_cache(None)
def lib():
    with tempfile.TemporaryDirectory() as root:
        so=Path(root)/'pivotal.so'
        subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-shared','-fPIC',
                        str(Path(__file__).with_name('pivotal.cpp')),'-o',str(so)],check=True)
        x=C.CDLL(str(so))
    x.pivotal.restype=C.c_int
    x.pivotal.argtypes=[C.c_int]*3+[C.c_uint64,C.c_void_p,C.c_void_p]
    return x

def draw(p,trials,seed):
    p=np.ascontiguousarray(p,dtype=float)
    assert p.ndim==1 and 0<=p.min()<=p.max()<=1 and trials>0
    b=int(round(p.sum()))
    assert abs(p.sum()-b)<1e-8
    out=np.empty((trials,len(p)),dtype=np.uint8)
    ret=lib().pivotal(len(p),trials,b,seed,p.ctypes.data,out.ctypes.data)
    if ret!=0:raise ArithmeticError(ret)
    return out
