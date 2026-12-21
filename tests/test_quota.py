"""Exhaustive tests for orientation, stopping, exchangeability and exact coverage."""
from collections import defaultdict
import itertools
import unittest
import math
from fractions import Fraction
import numpy as np
import quota as q


class Fixed:
    def permutation(self,n):return np.arange(n)


class TestQuota(unittest.TestCase):
    def test_enumerate(self):
        for n in (2,3,4,5,6):
            for budget in range(4,2*n+1):
                count=defaultdict(list)
                for vals in itertools.product([0,1,2],repeat=n):
                    a=np.array(vals)
                    y=(a!=0);x=a==2
                    m=int(sum(y));t=int(sum(a==1))
                    Y=[];X=[]
                    def screen(i):Y.extend(i);return y[i]
                    def check(i):X.extend(i);return x[i]
                    e=q.audit(n,budget,screen,check,Fixed())
                    self.assertEqual(Y,list(range(e.observed_y)))
                    self.assertEqual(X,np.flatnonzero(y[:e.certified]).tolist())
                    self.assertEqual(len(Y)+len(X),min(budget,n+m))
                    self.assertGreaterEqual(e.certified,min(n,max(budget//2,budget-m)))
                    self.assertEqual(e.found,sum(a[:e.certified]==1))
                    self.assertLessEqual(e.y_rounds,math.ceil(math.log2(budget))+1)
                    estimate=Fraction(e.found,e.certified)
                    j=0;u=v=0
                    for r in vals:
                        j+=1;u+=r!=0;v+=r==1
                        if j+u>=budget-1:break
                    k=Fraction(v,j)
                    kremers=k if j+u!=budget else Fraction(v*(u-1),u*(j-1))
                    lo,hi,l,h=q.interval(n,budget,e.certified,e.observed_x,e.found,.10)
                    count[m,t].append((estimate,kremers,k,(lo<=t<=hi and l<=m<=h)))
                for (m,t),values in count.items():
                    self.assertEqual(len(values),math.comb(n,m)*math.comb(m,t))
                    for j,name in enumerate(['pathak','kremers','uncorrected']):
                        p=q.law(n,m,t,budget,name)
                        errs=[v[j]-Fraction(t,n) for v in values]
                        e=sum(errs)/len(values)
                        if j<2:self.assertEqual(e,0)
                        self.assertAlmostEqual(sum(z*z for z in errs)/len(values),p['mse'],places=12)
                        self.assertAlmostEqual(e,p['bias'],places=12)
                    self.assertGreaterEqual(sum(v[3] for v in values)/len(values),.9-1.e-12)

    def test_coverage(self):
        coverage=1
        for n in [8,15,24]:
            for budget in range(n,2*n+1):
                for m in range(n+1):
                    k,c,p,w,r=q.states(n,m,budget)
                    for t in range(m+1):
                        prob=0.
                        for v,u,a in zip(k,c,p):
                            for f in range(max(0,t+u-m),min(t,u)+1):
                                lo,hi,ml,mh=q.interval(n,budget,v,u,f,.05)
                                z=math.comb(t,f)*math.comb(m-t,u-f)/math.comb(m,u)
                                if lo<=t<=hi and ml<=m<=mh:prob+=a*z
                        coverage=min(coverage,prob)
        self.assertGreaterEqual(coverage,.95-1.e-12)
        print('minimum joint coverage through selected n',coverage)

    def test_dominates(self):
        rng=np.random.default_rng(86747)
        for n in [30,97,1203,10000]:
            for j in range(100):
                m=rng.integers(n+1)
                t=rng.integers(m+1)
                b=rng.integers(n,2*n+1)
                a=q.law(n,m,t,b)
                s=min(n,max(b//2,b-m))
                bound=(1/s-1/n)*t/n*(n-t)/(n-1)
                self.assertLessEqual(a['mse'],bound+1.e-14)
                self.assertAlmostEqual(a['calls'],min(b,n+m),places=7)


if __name__=='__main__':unittest.main()
