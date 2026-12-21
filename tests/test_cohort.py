"""Independent tiny-table checks of joint estimates, risks and intervals."""
import unittest
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import product
import math
import numpy as np
import cohort_law as a
import quota


class Ordered:
    def permutation(self,n):return np.arange(n)


class TestCohort(unittest.TestCase):
    def test_joint(self):
        # 0 is a Y success. 1--4 specify the two regression indicators on an error.
        worst=1.
        total=0
        for n in range(2,6):
            tables=defaultdict(list)
            for order in product(range(5),repeat=n):
                kind=tuple(order.count(i) for i in range(1,5))
                y=np.asarray(order)>0
                r=(np.maximum(np.asarray(order)-1,0)[:,None]>>np.array([0,1]))&1
                tables[kind].append((y,r))
            for kind,rows in tables.items():
                m=sum(kind)
                t=rows[0][1].sum(0)
                gram=rows[0][1].T@rows[0][1]
                for b in range(3,3*n+1):
                    ok=0
                    values=[]
                    terminal=Counter()
                    for y,r in rows:
                        tx,ty=[],[]
                        def ask(i):ty.extend(i);return y[i]
                        def old(j):
                            def fn(i):
                                tx.append(i.tolist())
                                return 1-r[i,j]
                            return fn
                        obs=a.audit(n,b,ask,[old(0),old(1)],Ordered())
                        k=int((np.cumsum(1+2*y)<=b).sum())
                        c=int(y[:k].sum())
                        last=int(k<n and k+2*c<b)
                        q=np.flatnonzero(y[:k]).tolist()
                        self.assertEqual(tx,[q,q] if c else [])
                        self.assertEqual(ty,list(range(k+last)))
                        self.assertEqual((obs.accepted,obs.verified,obs.screened),(k,c,k+last))
                        self.assertLessEqual(obs.calls,b)
                        self.assertGreaterEqual(k,min(n,max(b//3,b-2*m)))
                        self.assertEqual(obs.found,tuple(r[:k].sum(0)))
                        terminal[k,c,last]+=1
                        limits,err=obs.intervals(.10)
                        ok+=err[0]<=m<=err[1] and all(lo<=v<=hi for v,(lo,hi) in zip(t,limits))
                        values.append([Fraction(x,k) for x in obs.found])
                        total+=1
                    worst=min(worst,ok/len(rows))
                    l=a.law(n,m,gram,b)
                    for j in range(2):
                        self.assertEqual(sum(v[j] for v in values),Fraction(int(t[j])*len(rows),n))
                    z=np.array(values,dtype=float)-t/n
                    np.testing.assert_allclose(l['mse'],z.T@z/len(z),atol=1e-13)
                    ks,cs,p,ex=a.states(n,m,b,2)
                    self.assertEqual(len(ks),len(terminal))
                    for h,k,w,q in zip(ks,cs,p,ex):
                        self.assertAlmostEqual(terminal[h,k,q]/len(rows),w,places=12)
        self.assertGreaterEqual(worst,.9-1e-12)
        print('two-old-model census',total,'probes tested, minimum joint coverage',worst)

    def test_consistency(self):
        rng=np.random.default_rng(28954)
        for _ in range(130):
            n=int(rng.integers(2,12001));m=int(rng.integers(n+1));t=int(rng.integers(m+1))
            b=int(rng.integers(4,2*n+1))
            v=a.law(n,m,[[t]],b)
            w=quota.law(n,m,t,b)
            self.assertAlmostEqual(v['mse'][0,0],w['mse'],places=12)
            self.assertAlmostEqual(v['accepted'],w['certified'],places=7)
            k,c,p,e=a.states(n,m,b,1)
            ix=rng.choice(len(p),p=p)
            k,c=int(k[ix]),int(c[ix])
            r=int(rng.hypergeometric(t,m-t,c)) if c else 0
            iv,h=a.intervals(n,b,k,c,(r,))
            self.assertEqual(iv[0]+h,quota.interval(n,b,k,c,r))

    def test_general(self):
        for d in [2,3,4,7]:
            for n in [3,5,12]:
                for m in range(n+1):
                    for b in range(d+1,n*(1+d)+1):
                        k,c,p,e=a.states(n,m,b,d)
                        self.assertGreaterEqual(k.min(),min(n,max(b//(d+1),b-d*m)))
                        self.assertAlmostEqual(p.sum(),1.)
                        self.assertAlmostEqual(p@(c/k),m/n,places=11)
                        self.assertLessEqual(max(k+d*c+e),b)
                        if n+d*m<=b:self.assertEqual(k.tolist(),[n])
                        for s,q in zip(k,c):
                            lo,hi=a.count_bounds(n,b,d,int(s),int(q),.025)
                            self.assertTrue(q<=lo<=hi<=n-s+q)
    def test_static(self):
        y,z,u,v=a.static_design(1)
        np.testing.assert_allclose([y,z,u,v],[(3-math.sqrt(3))/2,(math.sqrt(3)-1)/2,.75,3*math.sqrt(3)/8])
        for d in [.25,.4,1,2,3,10,100]:
            y,z,u,v=a.static_design(d)
            r=z/y
            self.assertAlmostEqual(1+(d-1)*r-3*d*r*r-d*(d-1)*r**3,0,places=10)
            for gamma in [.1,.3,.99,1,1+.1*d,1+.9*d,1+.99*d]:
                y,z,u,v=a.static_design(d,gamma)
                self.assertAlmostEqual(y+d*z,gamma)
                self.assertTrue(0<z<y<1+1e-9)
                self.assertAlmostEqual(1/y-1,(2*u-1)*(1/z-1/y),places=9)
                self.assertGreaterEqual((u/y)**2+1e-9,u*(1-u)/(d*z*z))
                if y<1-1e-7:self.assertAlmostEqual((u/y)**2,u*(1-u)/(d*z*z),places=9)


if __name__=='__main__':unittest.main()
