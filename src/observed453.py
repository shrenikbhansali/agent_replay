"""Simultaneous failure-adaptive thresholds, integer arithmetic rounded upward."""
from functools import lru_cache
from fractions import Fraction
from rank433 import maximum,cutoff
from pending431 import threshold,binom_tail
import numpy as np
BASE=1<<52
FIVE=Fraction(1,20)
ETA=Fraction(1,200)
def tables(D,L,unit=BASE):
    assert 0<=D and 1<=L and unit<=1<<61
    w=np.zeros((D+2)*L+2,np.int64);q=w.copy()
    w[:L+1]=unit;q[:L+1]=unit
    yield w[L:L+1]
    for n in range(1,D+1):
        i=L+1;t=n*L;stop=i+t
        # x corresponds to position x+L. At n=0 the nonpositive states are absorbing.
        p=w[1:t+1]+w[2*L+2:stop+L+1]
        a=w[2:t+2]+w[2*L+1:stop+L]
        np.maximum(p,a,out=p)
        p+=1;p>>=1
        np.maximum(w[i:stop],p,out=q[i:stop])
        w,q=q,w
        yield w[L:stop]
def levels(D,L,alphas=(FIVE,)):
    limits=np.array([int(a*BASE)for a in alphas],np.int64)
    data=np.empty((D+1,len(limits)),np.int64)
    for d,p in enumerate(tables(D,L)):
        assert not np.any(p[:-1]<p[1:])
        data[d]=len(p)-np.searchsorted(p[::-1],limits,side='right')
    return data
@lru_cache(None)
def small(d,f,alpha=FIVE,eta=ETA):
    assert 0<=f<=d and 0<eta<alpha<1
    lo=f;hi=d
    while lo<hi:
        j=(lo+hi+1)//2
        if 1-binom_tail(j,f+1)>eta:lo=j
        else:hi=j-1
    assert 1-binom_tail(lo,f+1)>eta and (lo==d or 1-binom_tail(lo+1,f+1)<=eta)
    return lo,threshold(lo,alpha-eta)-1
def best(v,L,b):
    S=np.r_[0,np.cumsum(v)];K=np.r_[0,np.cumsum(abs(v))]
    T=S-(K+b-1)//L
    # Report the nonempty candidate as well as keeping the exact empty prefix.
    k=int(T[1:].argmax()+1)if len(v)else 0
    return dict(d=len(v),k=k,s=int(S[k]),f=int(K[k]),lower=int(T[k])if k else 0,
                change=k if k and T[k]>0 else 0)
def brute(d,L):
    # Independent dynamic program with all possible pairs and exact rationals.
    @lru_cache(None)
    def p(n,x):
        if x<=0:return Fraction(1)
        if n==0:return Fraction(0)
        v=[p(n-1,x)]
        for a,b in [(0,1),(1,0),(0,0),(1,1)]:
            possible=[]
            if not a:possible.append(p(n-1,x-L+1))
            if not b:possible.append(p(n-1,x+L+1))
            possible.append(p(n-1,x+L*(b-a)))
            v.append(sum(possible)/len(possible))
        return max(v)
    nchecks=0
    for n,u in enumerate(tables(d,L)):
        for x,z in enumerate(u):
            assert Fraction(int(z),BASE)==p(n,x),(L,n,x,z,p(n,x))
            nchecks+=1
    return nchecks
def check():
    from itertools import product
    a=sum(brute(14,L)for L in range(1,13))
    b=0;c=0
    for n in range(1,13):
        for m in range(n+1):
            # m positive orientations, n-m negatives. Verify fixed-set calibration.
            marks=np.array(list(product([-1,1],repeat=n)))
            s=marks.sum(1)
            f=(marks==np.r_[np.ones(m),-np.ones(n-m)]).sum(1)
            for alpha,eta in [(FIVE,ETA),(Fraction(1,4),Fraction(1,16)),(Fraction(1,3),Fraction(1,10))]:
                charges=np.array([small(n,j,alpha,eta)[1]for j in range(n+1)])
                assert (np.diff(charges)>=0).all()
                assert Fraction(int((s>charges[f]).sum()),1<<n)<=alpha
                b+=1;c+=len(marks)
    print('checked',a,b,c,flush=True)
    for L in (4,8,12):
        data=levels(1300,L,[FIVE,FIVE/48])
        print('L',L,'n=1100',data[1100].tolist(),'charges',((np.array([30,60,90,120,160,200,300])+data[1100,0]-1)//L).tolist(),flush=True)
if __name__=='__main__':check()
