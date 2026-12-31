from rank2.histogram import *
from rank2.shape import monotone_moments
from itertools import combinations_with_replacement
import unittest
class Major(unittest.TestCase):
    def test_all(self):
        for t in (3,4,5):
            for c in combinations_with_replacement([Q(i,3) for i in range(4)],t):
                oracle=list(c[::-1])
                for x in combinations_with_replacement([Q(i,3) for i in range(4)],t):
                    x=list(x[::-1])
                    if sum(x)!=sum(c) or any(i>j for i,j in zip(accumulate(x),accumulate(oracle))):continue
                    y=curve(x)
                    a,b=bounds(oracle,y[1])
                    lower,upper=curve(a),curve(b)
                    self.assertTrue(all(l<=q<=h for l,q,h in zip(lower,y,upper)))
                    if set(c)<={0,1}:
                        z=monotone_moments(t,y[0],y[1])
                        self.assertEqual([z[k] for k in range(2,t+1)],list(zip(lower[1:],upper[1:])))
    def test_impossible(self):
        self.assertIsNone(bounds([1,1,0,0],Q(1,3)))
        self.assertIsNone(bounds([1,1,0,0],Q(9,10)))
