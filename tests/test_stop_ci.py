"""Independent fixed-permutation and rational checks on confidence tails."""
import itertools,math,time
import numpy as np
from fractions import Fraction as F
from stop_ci import tail,tails,threshold_pair,Inversion,Study,D,quick
import four_round as f

def prob(n,m,s,x):
    return F(math.comb(m,x)*math.comb(n-m,s-x),math.comb(n,s)) if max(0,m+s-n)<=x<=min(m,s) else F(0)


def single():
    num=0;top=F(0)
    for n in range(26):
        for m in range(n+1):
            for s in range(n+1):
                c=F(0)
                for x in range(s+1):
                    d=prob(n,m,s,x)
                    for direction,u in enumerate([c+d,1-c]):
                        est=tail(n,m,s,x,bool(direction))
                        assert u<=est<=u+F(1,10**10)
                        num+=1;top=max(top,est-u)
                    c+=d
                assert c==1
    print('one level',num,'max regret',float(top))


def permute():
    # Exact distribution of arbitrary variable sample sizes, deliberately
    # nonmonotone in the first count. Include cases where a threshold ties.
    num=0;top=F(0);choices=0
    for n in range(1,12):
        for r in range(n):
            L=n-r
            for m in range(n+1):
                screen=np.array([1+(j*j+5*j+1)%L for j in range(r+1)],np.int32)
                samples=[]
                for p in itertools.combinations(range(n),m):
                    b=sum(i<r for i in p)
                    s=int(screen[b])
                    a=sum(r<=i<r+s for i in p)
                    samples.append((b,a))
                choices+=len(samples)
                def value(b,a):return 4*b+3*a-2*int(screen[b])
                q=[value(*q) for q in samples]
                for y in sorted(set(q)):
                    v=[y-value(b,0) for b in range(r+1)]
                    left=np.array([-(-d//3) for d in v],np.int32)
                    right=np.array([d//3 for d in v],np.int32)
                    ans=tails(n,m,L,screen,left,right)
                    for a,fixed in zip(ans,(sum(k>=y for k in q),sum(k<=y for k in q))):
                        exact=F(fixed,len(q))
                        assert exact<=a<=exact+F(1,10**10),(n,m,L,y,a,exact)
                        num+=1;top=max(top,a-exact)
    print('stopped checks',num,'permutations',choices,'max regret',float(top))


def exact():
    rng=np.random.default_rng(28955)
    cases=0
    for H in [0,1,8,9,24,25,58,59,131,132,298,299,753,754,2963,2964,3125]:
        L=f.length(H);r=f.R-L
        for _ in range(20):
            c=H+int(rng.integers(r+1))
            h=f.reserve(L,c);s=L-h
            a=int(rng.integers(s+1))
            z=Study(H,c,c+a,(0,))
            target=F(*z.score)
            for b in [0,r,c-H,int(rng.integers(r+1))]:
                d=H+b
                h0=f.reserve(L,d)
                w=F(f.R,f.R-h0)
                w0=w if b==0 else F(f.R,f.R-f.reserve(L,d-1))
                k,lo,hi=threshold_pair(*z.score,L,H,b)
                assert k==L-h0
                for j in {0,k,lo,lo-1,hi,hi+1}:
                    if not 0<=j<=k:continue
                    score=H+(b+j)*w-b*(1-F(j,k))*(w-w0)
                    assert (score>=target)==(j>=lo)
                    assert (score<=target)==(j<=hi)
                    cases+=1
                if b==c-H:assert lo==hi==a
    print('thresholds',cases)


def study():
    # Deterministic hidden arrays and multiple coverages, all nine L bands.
    rng=np.random.default_rng(980014)
    start=time.perf_counter()
    scores=[]
    for m in [0,1,28,207,638,1447,3176,8600,18019,27222,42556,49005,50000]:
        y=np.arange(f.N)<m
        old=[(np.arange(f.N)%7<j) for j in (2,4)]
        ans=f.audit(lambda ix:y[ix],[lambda ix,w=w:w[ix] for w in old],rng)
        z=Study(ans.H,ans.c,ans.C,tuple(map(int,ans.successes)))
        proc=Inversion(z)
        truth=[int((y&~o).sum()) for o in old]+[m]
        for cut in (F(1,20),F(1,480)):
            a=proc.intervals(cut)
            b=proc.intervals(cut,method='prefix')
            assert all(0<=lo<=hi<=f.N for lo,hi in a)
            scores.append([lo<=t<=hi for (lo,hi),t in zip(a,truth)])
        print('controls',m,z.L,z.h,len(proc.cache),truth,a,b,round(time.perf_counter()-start,2))
    print('coverage smoke',np.mean(scores,axis=0))

if __name__=='__main__':
    single();permute();exact();study()
