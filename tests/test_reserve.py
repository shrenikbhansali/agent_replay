"""Independent enumeration, coverage and risk checks for notes 71--72."""
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math
import unittest
import numpy as np
from scipy.optimize import brentq
from scipy.stats import hypergeom
import dense,reserve,sent_risk


def recurrence(n,k,m):
    """Follow a single random grade at a time without any batching shortcut."""
    alive=Counter({0:Fraction(1)})
    answer=Counter()
    for i in range(n+1):
        after=Counter()
        for c,p in alive.items():
            if i+k*reserve.reviews(n,k,c)==n:answer[i,c,0]+=p
            else:
                hit=Fraction(m-c,n-i)
                if hit<1:after[c]+=p*(1-hit)
                if hit:
                    if i+1+k*reserve.reviews(n,k,c+1)>n:answer[i,c,1]+=p*hit
                    else:after[c+1]+=p*hit
        alive=after
    assert not alive and sum(answer.values())==1
    return answer


class TestReserve(unittest.TestCase):
    def test_curve(self):
        rng=np.random.default_rng(72719)
        for k in [1,2,3,4,6,9,10,30,70,100,200,500,1000]:
            for n in [1001,4093]:
                g=reserve.table(n,k)
                for c in sorted(set([1,2,3,5,10,11,17,n//2,n]+rng.integers(1,n+1,20).tolist())):
                    y=c/n
                    def residual(t):
                        m=min(.5,y/max(2*y,1-k*y*t))
                        a,z,*_=dense.saddle(k,m)
                        return t-z/a
                    v=c*brentq(residual,0,1)
                    self.assertTrue(-1e-8<=g[c]-v<1+1e-8,(n,k,c,g[c],v))

    def test_law(self):
        minimum=1.
        thinned=0
        for k in [1,2,3,5,8,10]:
            for n in (11,17,24,33):
                for m in range(n+1):
                    actual=recurrence(n,k,m)
                    s,c,j,p,ex=reserve.states(n,k,m)
                    self.assertEqual(len(actual),len(s))
                    for q,z,h,w,extra in zip(s,c,j,p,ex):
                        self.assertAlmostEqual(w,float(actual[q,z,extra]),places=12)
                        thinned+=int(h<z)
                    coeff=reserve.coefficients(n,k,m)
                    for t in range(m+1):
                        U=Fraction(t,max(1,m))
                        v=Fraction(0);bias=Fraction(0);coverage=0.
                        for (q,r,x),mass in actual.items():
                            b=reserve.reviews(n,k,r)
                            for found in range(max(0,t+b-m),min(t,b)+1):
                                prob=mass*Fraction(math.comb(t,found)*math.comb(m-t,b-found),math.comb(m,b))
                                err=Fraction(found*r,q*max(1,b))-Fraction(t,n)
                                v+=err*err*prob;bias+=err*prob
                                ints,bounds=reserve.intervals(n,q,r,(found,)*k,.05,False)
                                if ints[0][0]<=t<=ints[0][1] and bounds[0]<=m<=bounds[1]:coverage+=float(prob)
                        self.assertEqual(bias,0)
                        self.assertAlmostEqual(float(v),coeff['A']*U*U+coeff['B']*U*(1-U),places=12)
                        minimum=min(minimum,coverage)
        self.assertGreater(thinned,0)
        self.assertGreaterEqual(minimum,.95-1e-12)
        print('minimum marginal joint coverage',minimum,'states with subsampling',thinned)

    def test_batches(self):
        rng=np.random.default_rng(593762)
        for k in [1,2,5,11,53]:
            for n in (100,1000,3003):
                for prob in [0.,.02,.25,.5,.9,1.]:
                    y=(rng.random(n)<prob)
                    old=rng.integers(2,size=(k,n))
                    Y=[];X=[]
                    def new(ix):Y.extend(ix.tolist());return y[ix]
                    def older(i):
                        def fn(ix):X.append(ix.tolist());return old[i,ix]
                        return fn
                    r=reserve.audit(n,new,[older(i) for i in range(k)],rng)
                    K=r.accepted;C=r.failures;J=r.checked
                    assert len(set(Y))==len(Y)==r.screened
                    self.assertLessEqual(r.calls,n)
                    self.assertGreaterEqual(K,n-k*y.sum())
                    self.assertEqual(sum(y[Y[:K]]),C)
                    self.assertEqual(len(X),k if J else 0)
                    self.assertTrue(all(z==X[0] for z in X))
                    if J:
                        self.assertEqual(len(set(X[0])),J)
                        self.assertTrue(y[X[0]].all())
                        self.assertTrue(set(X[0]).issubset(Y[:K]))
                        np.testing.assert_allclose(r.estimates,C/K*(1-old[:,X[0]]).mean(axis=1))
                    if K<n:
                        self.assertTrue(K+k*J==n or (y[Y[K]] and K+1+k*reserve.reviews(n,k,C+1)>n))
                    self.assertLess(r.waves,(1+k*max(np.diff(reserve.table(n,k))))*(2+math.ceil(math.log(n))))

    def test_dense_screen_oracle(self):
        rng=np.random.default_rng(20488)
        for k in [1,2,3,4]:
            for n in [7,15,21,109]:
                for _ in range(12):
                    m=int(rng.integers(n+1))
                    ts=rng.integers(m+1,size=k).tolist()
                    budget=int(rng.integers(k+1,(k+1)*n+1))
                    s,c,w=dense.best_screen(n,m,ts,budget)
                    a=np.arange(1,min(n,budget-k)+1)
                    b=(budget-a)//k
                    opt=np.min(np.max([dense.screen(n,t,m,a,b) for t in ts],axis=0))
                    self.assertAlmostEqual(opt,w.max(),places=12)
                    if k==1 and budget>=n:
                        np.testing.assert_allclose(dense.screen(n,ts[0],m,a,b),
                             sent_risk.fixed_screen(n,ts[0],m,budget-n,n-a)/n**2,atol=1e-11)

    def test_dense_stage(self):
        rng=np.random.default_rng(21)
        for n in [5,10,1000]:
            for k in [1,2,4]:
                for b in [k+1,n]:
                    for pi in [0,.01,.2,.7,1]:
                        y=rng.random(n)<pi
                        def top(ix):return y[ix]
                        def bottom(ix):return np.zeros(len(ix))
                        for adaptive in (False,True):
                            r=dense.audit(n,b,top,[bottom]*k,rng,cap=.1,adaptive=adaptive)
                            self.assertLessEqual(r.calls,b)
                            if adaptive:
                                self.assertTrue(all(z==r.failures/r.screen for z in r.estimates))
                                self.assertLessEqual(r.verified,r.failures)
                            else:self.assertEqual(k*r.verified+r.screen,b)


if __name__=='__main__':unittest.main()
