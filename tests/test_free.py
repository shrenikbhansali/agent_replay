"""Second implementation of finite fixed-table risk checks for notes 61–65."""
import itertools as it
import unittest
import math
from collections import defaultdict
import numpy as np
from scipy.stats import hypergeom

import sent
import sent_risk as s
import plateau


def total_risk(counts,x,y,both):
    p=np.array(counts)/sum(counts);n=sum(counts)
    f=np.array([0,1,0,0])
    X=np.array([0,0,1,1]);Y=np.array([0,1,0,1])
    residual=[f-p@f,X-p@X,Y-p@Y]
    target=residual[0]
    one=np.array([v for v,m in zip(residual[1:],[x,y]) if m])
    m=np.array([k for k in (x,y) if k])
    e=p@target**2
    best=e/(both/n)
    if len(m):
        H=n*(one*p)@one.T/both
        H+=np.diag((one**2@p)*n/m)
        a=n*(one*p)@target/both
        best-=a@np.linalg.pinv(H)@a
    return (best-e)*n*n/(n-1)


def compare_law(n,L,h,B):
    z=defaultdict(list)
    for grades in it.product(range(3),repeat=n):
        t=grades.count(1);m=t+grades.count(2)
        c=sum(int(g!=0) for g in grades[:n-L])
        S=[i for i,g in enumerate(grades[:n-h]) if g]
        d=min(h+B,len(S))
        direct=[]
        for sample in it.combinations(S,d):
            x=np.array([int(grades[i]==2) for i in sample])
            mask=np.array([i>=n-L for i in sample])
            direct.append(n*sent.estimate(n,L,h,len(S),x,mask))
        a,b,_=s.conditional(m,t,B,L,np.array(c),h,len(S)-c)
        u=np.array(direct)
        z[m,t,c].append([u.mean()-t,((u-t)**2).mean(),a+b])
    for key,seq in z.items():
        avg,error,expected=np.mean(seq,0)
        assert abs(avg)<1e-11 and abs(error-expected)<1e-11,(n,L,h,B,key,avg,error,expected)


class FreeTest(unittest.TestCase):
    def test_full_conditional_risk(self):
        for L,h,B in [(6,1,0),(6,2,0),(5,2,0),(4,1,0),(3,1,1),(4,0,1),(2,1,2),(1,0,1)]:
            compare_law(6,L,h,B)

    def test_screen(self):
        for n in (5,9,13):
            for t in range(n+1):
                for m in range(t,n+1):
                    for B in [0,1,2]:
                        h=np.arange(int(B==0),n)
                        v=np.arange(m+1)[None,:]
                        q=hypergeom.pmf(v,n,m,n-h[:,None])
                        weight=np.maximum(0.,v/(h[:,None]+B)-1)*v
                        e=s.srs(n,t,n-h)+(n/(n-h))**2*(weight*q).sum(-1)*t*(m-t)/max(1,m*(m-1))
                        np.testing.assert_allclose(e,s.fixed_screen(n,t,m,B,h),atol=1e-11)

    def test_static_oracle(self):
        rng=np.random.default_rng(23288)
        for i in range(100):
            counts=rng.integers(0,6,4).tolist()
            n=sum(counts)
            if n<=1:continue
            t=counts[1];m=t+counts[3];mx=sum(counts[2:])
            for B in [0,1,n//2,n]:
                candidates=[total_risk(counts,x,min(n-b,n+B-2*b)-x,b) for b in range(1,(n+B)//2+1)
                        for x in range(min(n-b,n+B-2*b)+1)]
                v,b,x,y,cx,cy=s.best_static(n,t,m,mx,B)
                self.assertAlmostEqual(min(candidates),v,places=7,msg=str((counts,B,x,y,b)))
                self.assertAlmostEqual(total_risk(counts,x,y,b),v,places=7)

    def test_quantiles(self):
        for n in [16,19,52]:
            n0=n//4
            for delta in [.01,.5/n,.1]:
                y=np.arange(n0+1)
                z=s.upper_counts(n,n0,y,delta)
                for i,k in enumerate(z):
                    self.assertGreaterEqual(hypergeom.cdf(i,n,int(k),n0),delta-1e-12)
                    if k<n:self.assertLess(hypergeom.cdf(i,n,k+1,n0),delta+1e-10)

    def test_policy_caps(self):
        # Every possible pilot outcome for small n, plus large stress inputs.
        for n in [16,24,113,300,10**5,9999999]:
            c0=np.unique(np.rint(np.linspace(0,n//4,101)).astype(int))
            L=sent.decision1(n,c0)
            self.assertTrue(np.all((L>=2)&(L<=n-n//4)))
            for c in (c0,n-L,c0+(n-L-n//4)//2):
                for B in [0,1,n//2,n]:
                    h=sent.decision2(n,L,c,B)
                    self.assertTrue(np.all((0<=h)&(h<L)&(h+B>=1)))

    def test_plateau(self):
        for m in range(1,20):
            for B in range(1,m+2):
                w=plateau.weight(m,B,True)
                for t in range(m+1):
                    if m<=7:
                        a,b=plateau.literal(m,t,B)
                        self.assertEqual(a,t)
                        self.assertEqual(b,t+w*t*(m-t))
                t,b=plateau.peak(m,B,True)
                self.assertEqual(t==m,B>=plateau.threshold(m))
                self.assertEqual(b,max(k+w*k*(m-k) for k in range(m+1)))


if __name__=='__main__':unittest.main()
