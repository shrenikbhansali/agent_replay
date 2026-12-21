"""Exhaustive reference-law, transfer and selection checks for 431."""
from itertools import product
from collections import defaultdict
from fractions import Fraction
from math import comb
import numpy as np
from pending431 import bound,threshold
def moment(m,w,logs,W,allow,neighbors):
    n=len(logs);t=len(w)
    assert n==t
    # All action-value coordinates under all potential binary world vectors.
    A=allow*w
    obs=np.zeros((len(W),n,sum(m)))
    P=np.zeros((n,sum(m)),float)
    prefix=0
    for i,mi in enumerate(m):
        x=slice(prefix,prefix+mi);prefix+=mi
        obs[:,:,x]=(logs[None,:,i,None]==-1)*W[:,None,x]
        P[:,x]=(logs[:,i,None]==-1)*w[:,None]-(logs[:,i,None]==np.arange(mi))*w[neighbors[i],None]
    want=np.einsum('ab,abc->ac',A,obs)
    assert np.max(abs(allow@P-want))<1.e-7
    ok=all(np.all((w>0)|(w[v]==0))for v in neighbors)
    fit,_,_,_=np.linalg.lstsq(A,want,rcond=None)
    assert ok==(np.max(abs(A@fit-want))<1.e-7)
    if ok:
        assert np.allclose(fit[w>0],P[w>0]/w[w>0,None])
    # Universal comparisons only.
    h=np.cumsum([0]+list(m))
    diff=np.column_stack([want[:,k]-want[:,b]for b,e in zip(h,h[1:])for k in range(b+1,e)])
    assert ok==(np.max(abs(A@np.linalg.lstsq(A,diff,rcond=None)[0]-diff))<1.e-7)
    return int(ok)
def laws():
    rng=np.random.default_rng(431)
    count=np.zeros(2,int);cases=0;supportzeros=0
    for m in ((2,),(3,),(2,2),(2,3),(2,2,2)):
        logs=list(product(*(range(-1,i)for i in m)));n=len(logs)
        idx={j:k for k,j in enumerate(logs)}
        neighbors=np.array([[idx[j[:i]+(-1,)+j[i+1:]]for j in logs]for i in range(len(m))])
        logs=np.array(logs)
        W=np.array(list(product((0,1),repeat=sum(m))))
        h=np.cumsum([0]+list(m))
        allow=np.all([((z<0)|(W[:,b+z]==0))for z,b in zip(logs.T,h)],0).astype(float)
        weights=[np.ones(n)]
        if n<=9:weights.extend(np.array(a)for a in product((0,1),repeat=n)if any(a))
        weights.extend(rng.integers(j%2,5,n)for j in range(300))
        for u in weights:
            if not np.any(u):continue
            v=moment(m,u,logs,W,allow,neighbors)
            count[v]+=1;cases+=len(W)
            supportzeros+=int(v and 0 in u)
        # Tests of the leave-one-out formula, including arbitrary dependence on all logs.
        for a in range(20):
            u=rng.integers(1,8,n)
            Z=rng.integers(-10,10,(n,sum(m)))
            K=(logs==-1).sum(1)
            obs=np.zeros((len(W),n))
            G=np.zeros(n)
            for i,sz in enumerate(m):
                x=slice(h[i],h[i+1]);js=logs[:,i];b=neighbors[i]
                obs+=(W[:,x]@Z[:,x].T)*(js==-1)/np.maximum(K,1)
                G+=np.where(js==-1,Z[:,x].sum(1)*u/np.maximum(K,1),-Z[b,h[i]+js]*u[b]/(K+1))
            assert np.allclose(allow@G,(obs*allow*u).sum(1))
    print('reference laws',count.sum(),'rejected accepted',*count,'valid incomplete',supportzeros,'worlds',cases,'refits',100,flush=True)
def tails():
    # Exact joint law of S and G, for every composition of a binary decision set.
    repeated=[[(1,0),(-1,0),(0,0)],[(1,0),(0,1)],[(-1,0),(0,-1)],[(0,0)]]
    @__import__('functools').lru_cache(None)
    def law(n):
        if sum(n)==0:return {(0,0):1}
        i=next(i for i,k in enumerate(n)if k)
        out=defaultdict(int)
        for (s,g),k in law(n[:i]+(n[i]-1,)+n[i+1:]).items():
            for v,z in repeated[i]:out[s+v,g+z]+=k
        return dict(out)
    cnt=0;problems=0
    for d in range(17):
        worsterr=[Fraction(0)]*(d+2);worstgate=worsterr.copy()
        for a in range(d+1):
            for b in range(d-a+1):
                for c in range(d-a-b+1):
                    n=(a,b,c,d-a-b-c);x=law(n)
                    den=3**a*2**(b+c)
                    assert sum(x.values())==den and sum((k-l)*w for (k,l),w in x.items())==0
                    cnt+=1
                    for k in range(1,d+2):
                        p=Fraction(sum(w for (s,g),w in x.items()if s-g>=k),den)
                        h=Fraction(sum(w for (s,g),w in x.items()if s>=k and g<=0),den)
                        worsterr[k]=max(p,worsterr[k]);worstgate[k]=max(h,worstgate[k])
                        assert h<=p<=bound(d,k)
                        problems+=1
                    for alpha in (Fraction(1,20),Fraction(1,4)):
                        r=threshold(d,alpha/2)-1
                        assert Fraction(sum(w for (s,g),w in x.items()if abs(s-g)>r),den)<=alpha
        assert all(worsterr[k]==bound(d,k)==worstgate[k]for k in range(1,d+2))
    print('compositions',cnt,'joint comparisons',problems,'sharp',sum(range(1,18)),flush=True)
def selection():
    rng=np.random.default_rng(431)
    count=0
    for d in range(1,10):
        signs=np.array(list(product((-1,1),repeat=d)))
        for rep in range(100):
            m=rng.integers(1,12)
            V=rng.integers(-2,3,(d,m))
            cut=rng.integers(0,9,m)
            b=rng.integers(0,2,d)
            cross=np.any((signs*b)@V>=cut,axis=1).sum()
            full=np.any(signs@V>=cut,axis=1).sum()
            assert cross<=2*full
            count+=1
    print('joint thresholds',count,flush=True)
if __name__=='__main__':
    laws();tails();selection();print('OK')

