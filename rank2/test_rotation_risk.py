from rank2.rotation_risk import bounds,fit,Q,delta,support
from itertools import combinations
import unittest

class Risk(unittest.TestCase):
    def test_support(self):
        for t in (4,6,8,10):
            v=[Q((i**3+2*i)%11,12) for i in range(t)]
            brute=max(sum(x*y for x,y in zip(v,delta([int(i in subset) for i in range(t)],c)))
               for subset in combinations(range(t),t//2) for c in range(t))
            self.assertEqual(brute,support(v))
    def test_exact(self):
        for t in (4,6,8,10):
            for k in (3,t):
                z=fit(t,k,{1:Q(0),2:Q(0)})
                if k==t:self.assertAlmostEqual(z['lo'],.5)
                self.assertGreater(z['lo'],0.)
                self.assertAlmostEqual(z['lo'],z['hi'])
    def test_errors(self):
        for t in (6,8,10):
            for k in (3,t):
                z=fit(t,k,{1:Q(0),2:Q(0),4:Q(1,20000)})
                self.assertGreater(z['lo'],0.)
                self.assertAlmostEqual(z['lo'],z['hi'])
