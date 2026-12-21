"""Net service relative to an incumbent, including the cost of gathering training feedback.

Conditional upper prediction correction for all ranked deployments using exact integer walk counts.
"""
from math import comb
from functools import lru_cache
from fractions import Fraction
import numpy as np
@lru_cache(maxsize=32)
def reflected(d):
    """Triples (z,p,denominator exponent implicit) with p paths for each 0 <= m <= z."""
    assert isinstance(d,int)and d>=0
    mass=1;last=0;rows=[]
    for neg in range(0,d//2+1):
        z=d-2*neg
        if neg:mass=mass*(d-neg+1)//neg
        rows.append((z,mass-last))
        last=mass
    assert sum((z+1)*t for z,t in rows)==1<<d
    return tuple(rows)
def excess(d,x):
    """Number of paths above x and their total excess over x for R_D + M_D."""
    n=s=0
    for z,paths in reflected(d):
        lo=max(0,(x+z)//3+1)
        if lo>z:continue
        count=(z-lo+1)*paths
        n+=count;s+=count*(3*lo+z-2*x)//2
    return n,s
def seek(d,fn,alpha):
    d=int(d);a,b=alpha.as_integer_ratio()
    assert d>=0 and 0<a<b
    denominator=a*(1<<d)
    l,h=-2*d-1,2*d
    while h-l>1:
        x=(l+h)//2
        if fn(d,x)[0]*b<=denominator:h=x
        else:l=x
    x=h;n,s=fn(d,x)
    assert n*b<=denominator<fn(d,x-1)[0]*b
    loss=Fraction(s*b,denominator)
    return x,int(x+loss.numerator//loss.denominator),loss+x
@lru_cache(maxsize=128)
def rollout(d,alpha=Fraction(1,20)):
    """Subtract this integer for a simultaneous 1-alpha lower bound."""
    return seek(int(d),excess,alpha)[1]
@lru_cache(maxsize=32)
def coefficients(n):
    out=[1]
    for k in range(1,n+1):out.append(out[-1]*(n+1-k)//k)
    return tuple(out)
@lru_cache(maxsize=128)
def fixed(d,k,alpha=Fraction(1,20)):
    """Only k fixed switches, no vote-dependent choice. Dominating signs have weights 2 and 1."""
    d,k=int(d),int(k)
    assert 0<=k<=d
    if k==0:return seek(d,lambda d,x:bin_excess(d,x),alpha)[1]
    a,b=coefficients(k),coefficients(d-k)
    width=(d+8)//8
    pack=lambda y:int.from_bytes(b''.join(i.to_bytes(width,'little')for i in y),'little')
    A=[0]*(2*k+1);A[::2]=a
    h=(pack(A)*pack(b)).to_bytes(width*(d+k+1),'little')
    z=[int.from_bytes(h[p:p+width],'little')for p in range(0,len(h),width)]
    assert sum(z)==1<<d and z==z[::-1]
    def one(n,x):
        idx=max(0,(x+d+k)//2+1)
        return sum(z[idx:]),sum((2*i-d-k-x)*v for i,v in enumerate(z[idx:],idx))
    return seek(d,one,alpha)[1]
def bin_excess(n,x):
    z=coefficients(n);idx=max(0,(x+n)//2+1)
    return sum(z[idx:]),sum((2*i-n-x)*v for i,v in enumerate(z[idx:],idx))
def score(J,Y,rank,K,exclusive=True,alpha=Fraction(1,20)):
    """J=0 reference, 1 challenger, 2 pending. Y observed bit or -1 on pending.
    rank contains unresolved indices in switch order. K is the chosen prefix length.
    """
    j=np.asarray(J,int);y=np.asarray(Y,int);ix=np.asarray(rank,int)
    assert j.ndim==y.ndim==ix.ndim==1 and len(j)==len(y)
    assert np.isin(j,[0,1,2]).all()and np.isin(y,[-1,0,1]).all()and np.array_equal(y==-1,j==2)
    assert min(ix,default=0)>=0 and max(ix,default=0)<len(j) and len(set(ix))==len(ix)
    assert np.all(y[ix]!=1)and 0<=K<=len(ix)
    d=int(sum(y!=1))
    w=int(sum((y==1)&(j==1)))if exclusive else 0
    f=int(sum((y==0)&(j==0)))
    n=int(sum(j==2))
    ballots=(j==0).astype(int)-(j==1).astype(int)
    s=int(sum(ballots[ix[:K]]))
    a=w+f-n
    b=rollout(d,alpha)
    return dict(D=d,ranked=len(ix),k=int(K),pilot=w+f-n,pending=n,reference_fail=f,votes=s,
                switches=int(sum(j[ix[:K]]==2)),total=a+s,charge=b,lower=a+s-b)
