"""Sharp weak-null test on a fixed set of failed pairs under skewed exploration."""
import numpy as np
from fractions import Fraction
from itertools import product
from math import comb
from reject422 import pvalue,validate
def max_tail(prob,s,k=0):
    """Largest conditional probability among assignments with residual gain <= k.
    Input prob[i] is the logger's chance of picking the comparator's action in the null world.
    Time O(d^2), storage O(d). Float64, no large-count binomial expansion.
    """
    q=np.asarray(prob,float)
    assert q.ndim==1 and np.all((q>0)&(q<1))
    d=len(q);validate(d,s)
    assert k==int(k)
    k=int(k)
    if k< -d:return 0.,None
    if s<=k:return 1.,0
    lim=d-abs(k)
    pmf=np.empty(d+1,float);pmf.fill(0);pmf[0]=1.
    best=-1.;arg=None
    for n in range(lim+1):
        if (lim-n)%2==0:
            h=(n+s-k)//2
            r=pmf[h:n+1].sum()
            if r>best:best=r;arg=n
        if n<lim:
            if n==0:order=np.sort(q)[::-1]
            v=order[n]
            pmf[1:n+2]=(1-v)*pmf[1:n+2]+v*pmf[:n+1]
            pmf[0]*=(1-v)
    return min(1.,float(best)),arg
def homogeneous(d,s,k=0,q=.5):
    from scipy.stats import binom
    d,s=validate(d,s)
    assert .5<=q<1 and int(k)==k
    k=int(k)
    if k< -d:return 0.
    if s<=k:return 1.
    n=d-abs(k)
    return float(binom.sf((n+s-k)//2-1,n,q))
def bounds(prob,s,alpha=.05):
    """Conditional confidence interval on the number of net improvements."""
    d=len(prob)
    def least(q,u):
        l,r=-d,d
        while l<r:
            m=(l+r)//2
            if max_tail(q,u,m)[0]>alpha/2:r=m
            else:l=m+1
        return l
    q=np.asarray(prob)
    return least(q,s),-least(1-q,-s)
def exact(q,s,k):
    d=len(q)
    if k< -d:return Fraction(0),None
    if s<=k:return Fraction(1),0
    order=sorted(q,reverse=True)
    pmf=[Fraction(1)]
    nmax=d-abs(k);best=Fraction(-1);arg=None
    for n in range(nmax+1):
        if (nmax-n)%2==0:
            v=sum(pmf[(n+s-k)//2:])
            if v>best:best=v;arg=n
        if n<nmax:
            v=order[n]
            pmf=[a*(1-v)+b*v for a,b in zip(pmf+[0],[0]+pmf)]
    return best,arg
def enumerate_tails(q):
    # Explicitly enumerate all 3^d worlds and expand their sign distributions.
    d=len(q);vals=list(range(-d,d+1,2))
    out={(k,s):Fraction(0)for k in range(-d,d+1)for s in vals}
    for world in product((-1,0,1),repeat=d):
        delta=sum(world)
        pmf={delta:Fraction(1)}
        for w,r in zip(world,q):
            if w:continue
            new={}
            for j,x in pmf.items():
                new[j+1]=new.get(j+1,0)+x*r
                new[j-1]=new.get(j-1,0)+x*(1-r)
            pmf=new
        t=0
        for s in reversed(vals):
            t+=pmf.get(s,0)
            out[delta,s]=max(out[delta,s],t)
    for k in range(1-d,d+1):
        for s in vals:out[k,s]=max(out[k,s],out[k-1,s])
    return out
def run():
    rng=np.random.default_rng(426)
    counts=[0,0,0,0]
    for d in range(9):
        groups=[[Fraction(j,10)]*d for j in (1,4,5,7,9)]
        groups+=[[Fraction(int(k),10)for k in rng.integers(1,10,d)]for _ in range(5)]
        for q in groups:
            table=enumerate_tails(q)
            for (k,s),v in table.items():
                r,arg=exact(q,s,k);assert r==v,(q,s,k,v,r)
                p,a=max_tail(q,s,k)
                assert abs(float(r)-p)<1.e-12
                counts[0]+=1
                if not q or min(q)==max(q)and min(q)>=.5:
                    assert abs(float(r)-homogeneous(d,s,k,float(q[0])if d else .5))<1.e-12
                    counts[1]+=1
                if all(x==Fraction(1,2)for x in q):
                    assert v==pvalue(d,s,k)
                    counts[2]+=1
                if s>k and 0<arg<d-abs(k):counts[3]+=1
    print('tails, constant, balanced, interior optima',counts,flush=True)
    # Compare exact power under independent draws, one agreement-free menu per task.
    # Probabilities old correct, new correct, neither. Uniform orientations across requests.
    from scipy.stats import binom
    def critical(n,q,alpha):
        c=int(binom.isf(alpha,n,q))+1
        assert binom.sf(c-1,n,q)<=alpha+1.e-10 and (c==0 or binom.sf(c-2,n,q)>=alpha-1.e-10)
        return c
    def power(N,a,b,q):
        f=q*(1-a)+(1-q)*(1-b)
        theta=q*(1-a)/f
        n=np.arange(N+1);mass=binom.pmf(n,N,f)
        c=binom.isf(.05,n,q).astype(int)+1
        assert np.all(binom.sf(c-1,n,q)<=.05+1.e-9)
        return float(mass@binom.sf(c-1,n,theta))
    for a,b in [(.3,.3),(.3,.35),(.3,.4),(.6,.3)]:
        r=[power(1500,a,b,q)for q in [.5,.6,.7,.8,.9,.95]]
        assert a<b or max(r)<=.05+1.e-8
        print('stylized',1500,a,b,[round(x,5)for x in r],flush=True)
    # Asymmetric probabilities need optimization even when all >= 1/2.
    q=[Fraction(99,100)]*2+[Fraction(1,2)]*2
    v,n=exact(q,2,0)
    print('counterexample',q,'s=2',v,n,flush=True)
    assert n==2 and v==Fraction(9801,10000)
    print('ok',flush=True)
if __name__=='__main__':run()

