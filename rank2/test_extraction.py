import unittest
from types import SimpleNamespace
import numpy as np
from rank2.extraction import extract,describe,masks,estimates


class TestScreen(unittest.TestCase):
    def test_fields(self):
        self.assertEqual(extract("korbench","NULL"),"")
        self.assertEqual(extract("bbh"," q ")," q ")
        self.assertEqual(extract("medqa"," \n "),"")
        self.assertEqual(extract("finqa","NULL"),"NULL")
        self.assertRaises(AssertionError,extract,"finqa",None)

    def test_counts(self):
        rows=[["a","a","",""],["v","v","v","x"]]
        old=[["ab","aa","",""],["v","v","z","b"]]
        z,(arr,)=describe(rows,old,[np.arange(2)])
        self.assertEqual([z["missing"],z["same"],z["distinct_within"]],[2,4,4])
        i,j,d,t,m=masks(*arr[:3],np.array([[0,1,1,1],[0,0,0,1]]),np.array([1,0,0,.25]))
        self.assertEqual([int(t[k].sum()) for k in ("all","distinct","equal")],[3,2,2])
        self.assertEqual([m["shared"],m["discordant"]],[4,1])
        self.assertTrue(np.array_equal(np.sign((i==0).astype(int)-(j==0).astype(int))[d==1],
                                       np.ones_like(d[d==1])))

    def test_renormalization(self):
        v=SimpleNamespace(ix=np.array([0,1,2]),w=np.array([.2,.2,.6]),
                          mass=np.array([.2,.2,.6]),bootstrap=np.array([[.8,.1,.1]]))
        take=np.array([[True,True],[False,False],[True,False]])
        value=np.array([[[.5],[1]],[[.5],[.5]],[[0],[1]]])
        actual=estimates(v,take,value)
        self.assertTrue(np.allclose(actual[:,0],[.75*.2/.8,.75*.8/.9]))
        self.assertIsNone(estimates(v,take&False,value))


if __name__=="__main__":unittest.main()
