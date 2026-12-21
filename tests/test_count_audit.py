"""Exercise deployment code and the piecewise exact maximization."""
from pathlib import Path
import sys,unittest
from fractions import Fraction as F
from math import isqrt
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import count_audit as a
from count_verify import interval,value

class TestCounts(unittest.TestCase):
    def test_reserves(self):
        for t,(r,plus,root)in [(1,(19400,90,10)),(5,(17600,280,0))]:
            last=0
            for i in range(r+1):
                v=F(10*i+plus+isqrt(i*root**2),10)
                j=min((50000-r)//2,int(50000*v/(r+2*v)))
                self.assertEqual(j,a.capacity(t,i))
                self.assertGreaterEqual(j,last);last=j
            self.assertEqual(last,(50000-r)//2)

    def test_risks(self):
        rng=np.random.default_rng(11691)
        for _ in range(1000):
            m,q,h,u,v=map(int,rng.integers(1,[501,1000,1000,21,100]))
            delta=F(u,v)
            direct=max(value(m,x,q,h,1,delta)for x in range(m+1))
            grid=max(value(m,x,q,h,1,delta)for x in interval(m,q,h,delta))
            self.assertEqual(direct,grid)
        for m in (12670,49994,50000):
            for q,h in [(0,38964273448),(299447,59944499)]:
                direct=max(value(m,x,q,h,2**35,F(5))for x in range(m+1))
                grid=max(value(m,x,q,h,2**35,F(5))for x in interval(m,q,h,F(5)))
                self.assertEqual(direct,grid)

    def test_paths(self):
        covers=set()
        for seed in range(2):
            rng=np.random.default_rng(seed+117)
            for n in (0,1,4,19,200,333,600,745,1250,1500,3000,5000,7600,10000,19800,35000,49999,50000):
                xy=rng.integers(0,2,size=(3,50000)).astype(bool)
                xy[0]=False
                xy[0,rng.permutation(50000)[:n]]=True
                xy[2,:]=False
                for tol in (1,5):
                    r,_,_,cut,stop=a.PLANS[tol]
                    i=int(rng.integers(1000000000))
                    perm=np.random.default_rng(i).permutation(50000)
                    for models in (1,2):
                        called=np.zeros_like(xy)
                        def ask(s,idx):
                            self.assertTrue(len(idx)and len(np.unique(idx))==len(idx))
                            self.assertFalse(np.any(called[s,idx]))
                            called[s,idx]=True
                            return xy[s,idx]
                        result=a.audit(lambda ix:ask(0,ix),[lambda ix,s=s:ask(s,ix) for s in range(1,models+1)],np.random.default_rng(i),tol)
                        self.assertEqual(result.pilot_count,int(xy[0,perm[:r]].sum()))
                        j=result.capacity
                        c=result.observed
                        s=50000-2*j
                        self.assertEqual(s,result.screened)
                        self.assertEqual(c,int(xy[0,perm[:s]].sum()))
                        whole=result.pilot_count>cut
                        f=0 if result.pilot_count>stop else (2*max(0,j-c))//(1+2*whole)
                        self.assertEqual(f,result.fresh)
                        covers.add((tol,int(f>0),int(whole)))
                        self.assertLessEqual(result.cost,50000)
                        self.assertLessEqual(result.rounds,3)
                        self.assertEqual(result.cost,int(called[0].sum()+2*called[1].sum()))
                        if models==2:self.assertTrue(np.array_equal(called[1],called[2]))
                        seen=called[0]&xy[0]
                        ids=np.flatnonzero(seen&called[1])
                        self.assertEqual(len(ids),len(result.verified))
                        np.testing.assert_array_equal(ids,np.sort(result.verified))
                        expected=F(50000*int(seen.sum()),(s+f)*len(ids)) if len(ids) else F(0)
                        self.assertEqual(expected,result.weight)
                        for k,b in enumerate(result.counts):
                            self.assertEqual(b,expected*int(np.sum(~xy[k+1,ids])))
                            self.assertEqual(b,result.extra_binary(result.old_correct[k]))
        for t in (1,5):
            for b in (0,1):self.assertIn((t,1,b),covers)

if __name__=='__main__':unittest.main()

