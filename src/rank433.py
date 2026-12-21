"""Exact simultaneous approval for learned prefixes in disjoint groups of requests."""
from functools import lru_cache
from operator import add,mul
from fractions import Fraction
from math import isqrt
import numpy as np
def penalty(n,den):
    assert n>=0 and den>=0
    return [0]*(n+1)if den==0 else [i//den for i in range(n+1)]
def slope(k):
    # Approximate affine boundary targeted at k favorable scores.
    return max(3,isqrt(max(1,(2*int(k))//3)))
def reflect(n):
    """Distribution of the maximum by reflection, in counts out of 2**n."""
    assert n>=0
    out=[0]*(n+1);coef=1
    for neg in range(n//2+1):
        x=n-2*neg
        out[x]=coef
        if x>0:out[x-1]=coef
        coef=coef*(n-neg)//(neg+1)
    assert sum(out)==1<<n
    return out
def backward(a):
    """Backward induction for max_k (R_k-a_k), including the empty prefix.
    Starting from each row, either stop with value zero, or include this sign
    and the best future prefix. This pathwise maximum is computed offline.
    """
    assert len(a)>0 and a[0]==0
    out=[1]
    for i in range(len(a)-1,0,-1):
        d=int(a[i])-int(a[i-1]);assert d==a[i]-a[i-1]and d>=0
        z=list(map(add,out+[0,0],[0,0]+out))
        # z[j] has value j-1-d. All nonpositive values merge at zero.
        out=[sum(z[:d+2])]+z[d+2:]
    assert sum(out)==1<<(len(a)-1)
    return out
@lru_cache(maxsize=160)
def maximum(n,L):
    n=int(n);L=int(L)
    return tuple(reflect(n)if L==0 else backward(penalty(n,L)))
def convolve(X,Y):
    if len(X)==1:return [X[0]*p for p in Y]
    if len(Y)==1:return [Y[0]*p for p in X]
    # Encode each integer coefficient in a wide enough base that no carry is possible.
    base=(sum(X)*sum(Y)).bit_length()
    w=(base+7)//8
    def pack(x):return int.from_bytes(b''.join(u.to_bytes(w,'little')for u in x),'little')
    n=len(X)+len(Y)-1
    z=(pack(X)*pack(Y)).to_bytes(n*w,'little')
    h=[int.from_bytes(z[k:k+w],'little')for k in range(0,len(z),w)]
    assert len(h)==n and sum(h)==sum(X)*sum(Y)
    return h
def combined(spec):
    z=[1];n=0
    for m,L in sorted(spec):
        z=convolve(z,maximum(m,L));n+=int(m)
    assert sum(z)==1<<n
    return z
def cutoff(p,alpha=Fraction(1,20)):
    assert 0<alpha<1
    den=sum(p);a,b=alpha.as_integer_ratio()
    total=0
    for j in range(len(p)-1,-1,-1):
        total+=p[j]
        if total*b>den*a:return j+1
    raise AssertionError()
def tail(p,s):
    return Fraction(sum(p[max(0,int(s)):]),sum(p))
def segments(rank,marks,labels,kind='line',alpha=Fraction(1,20)):
    """Input already sorted in a fixed descending order. Each row can be pending or failed.
    marks sign +1 favors the alternative, -1 the reference, 0 is pending.
    """
    rank=np.asarray(rank,float);marks=np.asarray(marks,int);labels=np.asarray(labels,int)
    assert rank.ndim==1 and rank.shape==marks.shape==labels.shape
    assert (np.diff(rank)<=0).all()and np.isfinite(rank).all()and np.isin(marks,[-1,0,1]).all()
    assert kind in ('line','flat')
    cand=np.zeros(len(labels),bool);panels=[];spec=[];best=0
    for g in sorted(set(labels.tolist())):
        I=np.flatnonzero(labels==g);n=len(I);good=int(sum(rank[I]>0))
        L=slope(good)if kind=='line'else 0
        a=np.array(penalty(n,L))
        s=np.r_[0,np.cumsum(marks[I])]
        v=s-a;k=int(v.argmax());cand[I[:k]]=True
        spec.append((n,L));best+=int(v[k])
        panels.append(dict(group=g,n=n,positive=good,L=L,k=k,score=int(s[k]),charge=int(a[k])))
    pm=combined(spec);crit=cutoff(pm,alpha);pv=tail(pm,best)
    approved=best>=crit
    assert approved==(pv<=alpha)
    S=int(marks[cand].sum());adopt=cand & approved
    out=dict(D=len(rank),options=int(np.prod([s+1 for s,_ in spec],dtype=object)),cut=crit,penalty=S-best,
        raw=S,lower=best-crit+1,affirm=int(approved),p=float(pv),n=int(cand.sum()),
        delayed=int((cand&(marks==0)).sum()))
    return adopt,cand,panels,out

