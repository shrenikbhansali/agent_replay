from rank2.width import exact_bound,optimize
import unittest
from fractions import Fraction as Q
class CheckWidth(unittest.TestCase):
    def test_small(self):
        for t in [6,8]:
            result=optimize(t,3)
            self.assertGreater(result['error'],.01)
            X=[[Q(y) for y in row] for row in result['matrix']]
            X[-1][1]+=1
            self.assertRaises(AssertionError,exact_bound,t,result['I'],X)
