"""Operational checks of the two three-batch policies."""
from pathlib import Path
import sys,unittest
import numpy as np
from math import isqrt
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import balanced_three as b

class Policies(unittest.TestCase):
    def test_plan(self):
        for i,(r,k,a) in enumerate([(38800,3,35),(35200,4,45),(32200,5,40),(31800,5,50)]):
            seq=[]
            for c in range(r+1):
                J=b.reserve(i,c)
                if c:
                    assert J==min((50_000-r)//2,(500_000*c//(r+2*c)+isqrt(c*225)+a)//10)
                else:self.assertEqual(J,k)
                seq.append(J)
            self.assertEqual(sorted(seq),seq)
        with self.assertRaises(ValueError):b.reserve(4,0)
        with self.assertRaises(ValueError):b.reserve(0,-1)
        with self.assertRaises(ValueError):b.reserve(0,38801)

    def test_measure(self):
        seen=set()
        for method in ('balanced','dense'):
            for seed,m in enumerate([0,1,2,3,6,31,40,43,60,72,100,757,14560,24999,46849,49998,49999,50000]):
                rng=np.random.default_rng(120+seed)
                table=rng.random((3,b.N))<.65
                table[0]=False
                table[0,rng.permutation(b.N)[:m]]=True
                for k in (1,2):
                    log=[[],[],[]]
                    def call(i,x):
                        log[i].extend(x.tolist())
                        return table[i,x]
                    a=b.audit(lambda x:call(0,x),[lambda x,i=i:call(i,x) for i in range(1,k+1)],rng,method)
                    seen.add(a.component)
                    self.assertTrue(len(log[0])+2*len(log[1])==a.cost<=b.N)
                    self.assertTrue(a.rounds<=3 and a.rounds>=1)
                    for ids in log:self.assertEqual(len(set(ids)),len(ids))
                    if k==2:self.assertEqual(log[1],log[2])
                    check=np.array([j for j in log[1] if table[0,j]],int)
                    np.testing.assert_array_equal(a.verified,check)
                    marks=1-table[1:k+1,check]
                    np.testing.assert_array_equal(marks.sum(axis=1),a.successes)
                    np.testing.assert_allclose(a.rates(marks),a.fractions)
                    if k==2:
                        self.assertAlmostEqual(a.rates(marks[0]-marks[1]),a.fractions[0]-a.fractions[1])
                    if method=='balanced':
                        self.assertEqual(a.capacity,b.reserve(a.component,a.c))
                        if a.c<=32:self.assertEqual(a.total,F(len(check)))
                    else:
                        self.assertEqual(a.screened,b.N*a.initial//(a.initial+2*a.c))
                        self.assertEqual(a.extra,0)
                    if m in (0,b.N):self.assertEqual(a.total,F(m))
        self.assertEqual(seen,{-1,0,1,2,3})

    def test_fresh_and_discard(self):
        for seed in range(10):
            pro=b.requests(np.random.default_rng(seed))
            first=next(pro)
            second=pro.send(np.zeros(len(first.current),bool))
            last=pro.send(np.zeros(len(second.current),bool))
            self.assertEqual(last.phase,'finish')
            self.assertGreater(len(last.current),1)
            np.testing.assert_array_equal(last.current,last.previous)
            y=last.current==last.current[0]
            x=np.zeros((2,len(y)),bool);x[1,0]=True
            with self.assertRaises(StopIteration) as end:pro.send((y,x))
            a=end.exception.value
            self.assertEqual(a.total,F(1))
            np.testing.assert_array_equal(a.successes,[1,0])
            self.assertAlmostEqual(a.cost,b.N-(b.N-a.screened)%3)

    def test_invalid(self):
        with self.assertRaises(ValueError):next(b.requests(None,method='other'))
        with self.assertRaises(ValueError):next(b.requests(None,models=0))
        with self.assertRaises(ValueError):b.audit(lambda j:np.full(len(j),2),[lambda j:j],np.random.default_rng(1))

if __name__=='__main__':unittest.main(verbosity=2)

