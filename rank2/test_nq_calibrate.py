import unittest
import numpy as np
from rank2 import nq_calibrate as q
from rank2.test_veto_nq import example,TAGS


class TestCalibration(unittest.TestCase):
    def test_fit(self):
        a,y,*_=example(731,54,arms="qebu")
        b,z,*_=example(732,20,arms="qebu")
        seq,actions=q.fit(a,y,b,TAGS)
        out=q.columns(z,actions,TAGS)
        for k in "qebu":
            self.assertTrue(np.allclose(out["change/full/"+k],out["release/"+k]+out["rerank/"+k]))
        self.assertTrue(np.array_equal(out["all/full/e"],out["all/swap/e"]))
        self.assertTrue(np.array_equal(out["four/full/e"],out["four/core/e"]))
        self.assertEqual(len(seq),12)
        self.assertTrue(all(np.isin(p,seq[:4]).all() for p in actions[4].values()))
        self.assertTrue(np.allclose(out["all/full/e-cheap"],out["all/full/e"]-out["all/cheap"]))
        self.assertRaises(AssertionError,q.fit,a,y,a,TAGS)


if __name__=="__main__":
    unittest.main()
