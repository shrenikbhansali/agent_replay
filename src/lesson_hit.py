"""Tight envelope for which successful proposal arrives first under fixed uniform service."""
from math import comb
import numpy as np
from scipy.optimize import linprog
from functools import lru_cache

@lru_cache(None)
def grouped(a,b,c,k):
    n=a+b+c
    def node(k):
        cells=[(x,y,k-x-y) for x in range(a+1)for y in range(b+1)if 0<=k-x-y<=c]
        masses=np.array([comb(a,x)*comb(b,y)*comb(c,z)/comb(n,k)for x,y,z in cells])
        return cells,masses
    rows,u=node(k);cols,v=node(k+1)
    ix=[(i,j)for i,r in enumerate(rows)for j,s in enumerate(cols)if all(x>=y for x,y in zip(s,r))]
    E=np.zeros((len(rows)+len(cols),len(ix)))
    for j,(r,t)in enumerate(ix):
        E[r,j]=1
        E[len(rows)+t,j]=1
    e=ix.index((rows.index((0,0,k)),cols.index((1,0,k))))
    return E,np.r_[u,v],e,rows,cols,ix
def limits(a,b,c,k):
    n=a+b+c
    E,rhs,e,_,__,___=grouped(a,b,c,k)
    target=np.zeros(E.shape[1])
    target[e]=-1
    opt=linprog(target,A_eq=E,b_eq=rhs,method='highs')
    assert opt.success
    den=(n-k)*comb(n,k)
    bounds=np.array([(a+b)*comb(c,k),a*comb(c+b,k),a*(k+1)*comb(c,k),(n-k)*comb(c,k)])/den
    return float(-opt.fun),bounds

def upper(a,b,c,k):
    w0=comb(c,k)
    return min((a+b)*w0,a*comb(b+c,k),a*(k+1)*w0)

def construct(a,b,c,k):
    """Integer aggregate flow with denominator (n-k) C(n,k)."""
    from collections import defaultdict
    A=defaultdict(int)
    for x in range(min(k,a)+1):
        for j in range(min(k-x,b)+1):
            z=k-x-j
            if z<=c:
                w=comb(a,x)*comb(b,j)*comb(c,z)
                for h,u in enumerate((a-x,b-j,c-z)):
                    A[x,j,h]+=w*u
    left=upper(a,b,c,k)-a*comb(c,k)
    for j in range(min(k,b)):
        for x,y,pos,neg in [(0,j,0,1),(1,j,1,2),(0,j+1,2,0)]:
            A[x,y,pos]+=left
            A[x,y,neg]-=left
        left=max(0,left-a*comb(b,j+1)*comb(c,k-j-1))
    assert left==0 and min(A.values())>=0
    assert A[0,0,0]==upper(a,b,c,k)
    D=(a+b+c-k)*comb(a+b+c,k)
    assert sum(A.values())==D
    for x in range(min(k+1,a)+1):
        for j in range(min(k+1-x,b)+1):
            z=k+1-x-j
            if z<=c:
                assert (A[x-1,j,0]+A[x,j-1,1]+A[x,j,2])==(k+1)*comb(a,x)*comb(b,j)*comb(c,z)
            if 1<=z<=c+1:
                assert sum(A[x,j,h]for h in range(3))==(a+b+c-k)*comb(a,x)*comb(b,j)*comb(c,z-1)
    return {k:v for k,v in A.items()if v}

@lru_cache(None)
def oracle(a,b,c):
    n=a+b+c
    if not a:return (0.,0.,0.)
    if not b:return (1.,1.,1.)
    v=sum(upper(a,b,c,k)/((n-k)*comb(n,k))for k in range(c+1))
    u=sum(upper(b,a,c,k)/((n-k)*comb(n,k))for k in range(c+1))
    return (1-u,a/(a+b),v)

