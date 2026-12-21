"""Exact conditional inference for deterministic revisions on public pairs.
No model/data dependencies. No estimates of new-task performance unless explicitly iid.
"""
import math
from functools import lru_cache
from fractions import Fraction

def sign_s(v):
    return (v>0)-(v<0)

def pair_gain(a,b,j,m=2):
    """Rejection score on the failed request."""
    assert 0<=a<m and 0<=b<m and 0<=j<m
    return (m-1)*(int(b==j)-int(a==j))

def validate(d,s):
    assert int(d)==d and int(s)==s and d>=abs(s) and (d-s)%2==0,(d,s)
    return int(d),int(s)

@lru_cache(maxsize=16384)
def binom_tail(d,hits):
    """Pr(Bin(d,1/2)>=hits), rational with arbitrary precision."""
    if hits<=0:return Fraction(1)
    if hits>d:return Fraction(0)
    if 2*hits<=d:return 1-binom_tail(d,d-hits+1)
    total=1;term=1
    for i in range(1,d-hits+1):
        term=term*(d+1-i)//i
        total+=term
    return Fraction(total,1<<d)

def pvalue(d,s,k=0):
    """Sharp upper tail over fixed histories with residual sum at most k."""
    d,s=validate(d,s)
    assert int(k)==k
    k=int(k)
    if k< -d:return Fraction(0)
    if s<=k:return Fraction(1)
    coins=d-abs(k)
    return binom_tail(coins,(coins+s-k)//2)

def least(d,s,level):
    lo,hi=-d,d
    while lo<hi:
        m=(lo+hi)//2
        if pvalue(d,s,m)>level:hi=m
        else:lo=m+1
    return lo
def bounds(d,s,alpha=Fraction(1,20)):
    """Two-sided exact conditional confidence set with equal tails."""
    d,s=validate(d,s)
    assert 0<alpha<1
    return least(d,s,alpha/2),-least(d,-s,alpha/2)
def summary(d,s,known=0):
    d,s=validate(d,s)
    known=int(known)
    l,r=bounds(d,s)
    return dict(disagree=d,residual=s,known=known,l=l,r=r,p=float(pvalue(d,s)),negp=float(pvalue(d,-s)),
        estimate=known+s,lo=l+known,hi=r+known,wholep=float(pvalue(d,s,-known)))

def all_tails(d):
    # Enumerate all potential +/-/null task counts, explicitly expand the null tail.
    from itertools import product
    for a in range(d+1):
        for b in range(d+1-a):
            n=d-a-b;delta=a-b
            mass={delta+2*j-n:Fraction(math.comb(n,j),1<<n)for j in range(n+1)}
            yield delta,mass
def check_tails():
    cnt=0;cov=0
    for d in range(22):
        cases=list(all_tails(d))
        for s in range(-d,d+1,2):
            worst={k:Fraction(0)for k in range(-d,d+1)}
            for delta,pmf in cases:
                v=sum(q for v,q in pmf.items()if v>=s)
                worst[delta]=max(worst[delta],v)
            value=Fraction(0)
            for k in range(-d,d+1):
                value=max(value,worst[k]);cnt+=1
                assert pvalue(d,s,k)==value,(d,s,k,value,pvalue(d,s,k))
        for a in (Fraction(1,20),Fraction(1,4)):
            for delta,pmf in cases:
                v=sum(q for s,q in pmf.items()if bounds(d,s,a)[0]<=delta<=bounds(d,s,a)[1])
                cov+=1;assert v>=1-a
    print('sharp tails',cnt,'coverage',cov,flush=True)

def check_identification():
    """Test all small dependent designs by solving the conditional moment equations."""
    from itertools import product
    import numpy as np
    rng=np.random.default_rng(422)
    counts=[0,0]
    for sizes in ((2,),(3,),(2,2),(2,3),(2,2,2),(2,3,4)):
        n=math.prod(sizes)
        A=np.array(list(product(*(range(k)for k in sizes))),int)
        Y=np.array(list(product(*(range(-1,k)for k in sizes))),int)
        allow=(A[None,:,:]!=Y[:,None,:]).all(-1)
        contrast=np.array([(Y[:,i]==j).astype(int)-(Y[:,i]==0).astype(int)for i,k in enumerate(sizes)for j in range(1,k)]).T
        score=np.array([-(k-1)*((A[:,i]==j).astype(int)-(A[:,i]==0).astype(int))for i,k in enumerate(sizes)for j in range(1,k)]).T
        ps=[np.ones(n)]
        if n<=6:ps+=list(np.array(t)for t in product(range(3),repeat=n)if any(t))
        ps+=[rng.integers(1 if j%2 else 0,5,n)for j in range(200)]
        if sizes==(2,2):ps.append(np.array([1.,0.,0.,1.]))
        for p in ps:
            if max(p)==0:continue
            L=allow*p;idx=L.sum(1)>0;W=L[idx]/L[idx].sum(1,keepdims=True)
            T=contrast[idx]
            G=np.linalg.lstsq(W,T,rcond=None)[0]
            ok=np.max(abs(W@G-T))<1.e-8
            assert ok==np.all(p==p[0]),(sizes,p)
            counts[int(ok)]+=1
            if ok:assert np.allclose(G,score)
    print('conditional laws rejected,accepted',*counts,flush=True)
def check_bias():
    from itertools import product
    import numpy as np
    rng=np.random.default_rng(42210)
    cnt=0
    for m in range(2,11):
        for it in range(100):
            p=rng.uniform(.01,1.,m);p/=p.sum()
            c=rng.normal(size=m);c-=c.mean()
            B=(np.ones((m,m))-np.eye(m))*p/(1-p)[:,None]
            delta=p@c/(2*(m-1))
            z=(-delta-(1-p)*(c+delta))/p
            assert np.allclose(B@z,c+delta)and np.allclose(p@z,-delta)
            cnt+=1
    print('biased logger sharpness',cnt,flush=True)
def check_iid():
    import numpy as np
    from itertools import product
    rng=np.random.default_rng(42211)
    cnt=0
    for m in range(2,9):
        for it in range(100):
            n=20
            p=rng.dirichlet([1.]*m,n)
            x=rng.dirichlet([1.]*n)
            y=rng.integers(0,2,(n,m))
            a,b=[rng.integers(0,m,n)for _ in range(2)]
            c=(a[:,None]==np.arange(m)).astype(float)-(b[:,None]==np.arange(m))
            target=(x[:,None]*y*c).sum()
            for prop in (p,np.full_like(p,1/m)):
                obs=x[:,None]*(1-y)*prop
                assert np.allclose((obs*(-c/prop)).sum(),target)
                if m==2 and np.allclose(prop,.5):
                    q=(obs*abs(c)).sum()
                    if q:
                        plus=(obs*(c<0)).sum()/q
                        assert np.allclose(target,2*q*(2*plus-1))
            cnt+=1
    print('population identities',cnt,flush=True)

if __name__=='__main__':
    check_tails();check_identification();check_bias();check_iid()
    print('OK')

