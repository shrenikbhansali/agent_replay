from itertools import combinations,product
import numpy as np
import unittest
from rank2.trajectory import describe,exact
class Trajectory(unittest.TestCase):
    def test_words(self):
        t=4
        s=np.array(list(product(range(3),repeat=t))).T[None].astype(float)
        for grades in product(range(2),repeat=t):
            y=np.array([grades])
            p,_,_,num,d,w=exact(y,s)
            for k in range(1,t+1):
                q=[]
                for idx in combinations(range(t),k):
                    v=s[0,list(idx)]
                    mask=v==v.max(0)
                    q.append((mask*y[0,list(idx),None]).sum(0)/mask.sum(0))
                np.testing.assert_allclose(np.mean(q,axis=0),(num/d).astype(float)[:,k-1],atol=1e-13)
    def test_crossing(self):
        y=np.array([[0,0,1,1]])
        s=np.array([[[2,4],[3,1],[4,3],[1,2]]])
        z=describe(y,s,['a','b'],['class'])
        self.assertTrue(z['pairs'][0]['tied_at_2'])
        self.assertEqual(z['counts']['crossed'],0)
        # Early loss, top gain.
        y=np.array([[0,0,0,1,1,1]])
        s=np.array([[[5,6],[4,2],[3,1],[6,5],[2,4],[1,3]]])
        z=describe(y,s,['a','b'],np.array([0]),123,10)
        self.assertEqual(z['counts']['crossed'],1)
        self.assertAlmostEqual(z['pairs'][0]['high'],1.)
        self.assertEqual(z['bootstrap']['uniform95'],0.)
