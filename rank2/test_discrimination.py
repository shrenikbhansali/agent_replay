import itertools
import unittest
import numpy as np

from rank2 import discrimination as a
from rank2.mt_inference import View
from types import SimpleNamespace


class TestPanel(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(84017)
        self.y=rng.integers(0,2,(8,7)).astype(float)
        self.x=rng.integers(0,5,(8,7)).astype(float)
        self.seq=rng.permutation(7)
        ix=np.array([0,0,0,1,2,2,3,4])
        self.w=.2/np.bincount(ix)[ix]
        view=View(self.w,ix,np.arange(5),SimpleNamespace(groups=np.arange(5),exp=rng.exponential(size=(33,5))))
        self.panel=a.Panel(self.seq,self.y,view)

    def test_raw(self):
        v,share=self.panel.analyze(self.x)
        for k,menus in (("R",list(itertools.combinations(self.seq,4))),("S",[self.seq[:4]]),("A",[self.seq])):
            p=np.zeros_like(self.y)
            for i in range(8):
                for m in menus:
                    p[i,max(m,key=lambda j:self.x[i,j])]+=1/len(menus)
            self.assertTrue(np.allclose(self.w@p,share[k]))
            y=sum(self.w[i]*p[i,s]*self.y[i,s] for i in range(8) for s in range(7))
            z=sum(self.w[i]*p[i,s]*self.w[h]*self.y[h,s]
                  for i in range(8) for h in range(8) for s in range(7))
            self.assertAlmostEqual(v[k+"/value"][0],y)
            self.assertAlmostEqual(v[k+"/identity"][0],z)
            self.assertAlmostEqual(v[k+"/signal"][0],y-z)
        self.assertEqual(len(a.summarize(v)),len(v))

    def test_informationless(self):
        for fixed in [np.tile(np.arange(7),(8,1)),np.zeros_like(self.x)]:
            v,_=self.panel.analyze(fixed)
            self.assertLess(max(float(np.max(abs(z))) for k,z in v.items() if k.endswith("/signal")),1e-13)
        t=a.calibrate(np.zeros_like(self.x), self.y, self.w)
        self.assertEqual(t["threshold"],0)
        self.assertAlmostEqual(t["grade_ties"], t["pair"])
        self.assertAlmostEqual(t["strict"],50)
        self.assertAlmostEqual(t["forecast_ties"],100)

    def test_oracle(self):
        v,_=self.panel.analyze(self.y)
        self.assertAlmostEqual(v["A/value"][0],self.w@self.y.max(1))
        self.assertTrue(np.all(v["damage"]==0))
        self.assertAlmostEqual(a.calibrate(self.y,self.y,self.w)["strict"],100)


if __name__ == "__main__":
    unittest.main()
