import unittest
from itertools import combinations,product
from fractions import Fraction as Q
from rank2.transfer_stress import strat_value
import numpy as np

class Stress(unittest.TestCase):
    def test_small(self):
        y=np.array([1,0,1,0,0])
        for s in product(range(3),repeat=5):
            for a,b in [(0,1),(1,0),(1,1),(1,3),(2,1),(2,3)]:
                z=[]
                for A in combinations([0,2],a):
                    for B in combinations([1,3,4],b):
                        h=A+B
                        best=max(s[i] for i in h)
                        winners=[int(y[i]) for i in h if s[i]==best]
                        z.append(Q(sum(winners),len(winners)))
                self.assertEqual(strat_value(y,s,a,b),sum(z)/len(z))
