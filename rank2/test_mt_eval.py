import itertools as it
from unittest import TestCase
import numpy as np
from rank2.mt_eval import (normalize,group_weights,utility,coupled,Calibrator,top,
                           label_support,Evaluation,pool,choose)

def brute(s,y,k):
    acc=[]
    for sub in it.combinations(range(len(s)),k):
        ix=np.array(sub)
        z=s[ix]
        acc.append(y[ix][z==max(z)].mean())
    return np.mean(acc)

def calibrated(s,g,w):
    n,t=s.shape
    pairs=list(it.combinations(range(t),2))
    eps={0.}|{abs(z[i]-z[j]) for z in s for i,j in pairs}
    def score(e):
        return sum(weight*np.mean([((0 if abs(x[i]-x[j])<=e else np.sign(x[i]-x[j]))==np.sign(y[i]-y[j]))
                       for i,j in pairs]) for weight,x,y in zip(w,s,g))
    v=max(score(e) for e in eps)
    return v,min(e for e in eps if score(e)>=v-1e-12)

class TestPortfolios(TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(3401)
    def test_ties_and_subsets(self):
        for t in range(2,9):
            s=self.rng.integers(-2,2,(4,t,3));y=self.rng.normal(size=(4,t))
            a=utility(s,y)
            b=np.array([[[brute(x[:,j],g,k) for j in range(3)] for k in range(1,t+1)]
                          for x,g in zip(s,y)])
            np.testing.assert_allclose(a,b,atol=1e-13,rtol=0)
    def test_coupled(self):
        for t in range(2,7):
            s=self.rng.integers(0,3,(6,t,3));y=self.rng.integers(0,5,(6,t))
            for a,b in it.combinations_with_replacement(range(3),2):
                result=coupled(s,y,a,b)
                for row,(x,g) in enumerate(zip(s,y)):
                    q=[]
                    for order in it.permutations(range(t)):
                        i=max(order,key=lambda i:x[i,a]);j=max(order,key=lambda i:x[i,b])
                        q.append((i!=j,g[i]>g[j],g[i]<g[j],abs(g[i]-g[j])))
                    np.testing.assert_allclose(result[row],np.mean(q,0),atol=1e-13,rtol=0)
    def test_calibration(self):
        for i in range(10):
            s=self.rng.integers(-4,5,(10,5));g=self.rng.integers(0,3,(10,5))
            if i==0:s[:]=0
            if i==1:g[:]=0
            w=normalize(self.rng.exponential(size=(4,10)))
            metrics=Calibrator(s,g)
            val,eps=metrics.optimize(w)
            np.testing.assert_allclose(np.c_[val,eps],[calibrated(s,g,row) for row in w],atol=1.e-12,rtol=0)
            for a,b,c in zip(val,eps,w):
                self.assertAlmostEqual(a,metrics.fixed(c,b),12)
    def test_access(self):
        s=self.rng.integers(-2,4,(31,12,6))
        y=self.rng.normal(size=(31,12));e=Evaluation(s,y)
        for i in range(len(s)):
            for k in range(s.shape[1]):
                dy=np.zeros_like(y[i]);dy[k]=1.
                d=dy@top(s[i:i+1])[0]
                self.assertEqual(np.ptp(d)>0,e.query[i,k])
        g=group_weights(np.r_[np.arange(10),np.full(21,10)])
        self.assertAlmostEqual(g[10:].sum(),1/11)
        z,_=e.fit(g[None]);assert np.isfinite(list(z.values())).all()
        pool([z,z.copy()])
        np.testing.assert_array_equal(choose(z['Full']),choose(z['FullLoo']))
        np.testing.assert_array_equal(choose(np.array([[1.-1e-13,1],[0,1]])),[0,1])
