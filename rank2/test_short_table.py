import unittest
from fractions import Fraction as F
from itertools import product,combinations
from rank2.short_table import check,estimate,weights,design,numeric
class Bound(unittest.TestCase):
    def test_rank(self):
        for t in range(1,6):
            for k in range(1,t+1):
                w=weights(t,k)
                for y in product((0,1),repeat=t):
                    vals=[y[min(sub)] for sub in combinations(range(t),k)]
                    self.assertEqual(sum(a*b for a,b in zip(y,w)),F(sum(vals),len(vals)))
    def test_radius(self):
        t=7
        for k in [2,3,5,6]:
            eps={1:F(0),3:F(1,200),7:F(1,200)}
            val,c,z=numeric(t,k,eps)
            bound=check(t,k,c,eps)
            self.assertAlmostEqual(val,float(bound),places=8)
            for y in product((0,1),repeat=t):
                u=[sum(a*b for a,b in zip(y,weights(t,i))) for i in range(1,t+1)]
                r={i:u[i-1]+(1 if c.get(i,0)>0 else -1)*eps[i] for i in eps}
                self.assertLessEqual(abs(u[k-1]-estimate(c,r)),bound)
    def test_dense(self):
        z=design(8,list(range(2,9)))
        self.assertEqual(z['worst_error'],.00005)
