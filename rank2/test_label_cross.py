import unittest
import numpy as np
from rank2.label_cross import features,split,predict,simulations,ARMS
from rank2.label_design import selection

class Folds(unittest.TestCase):
    def test_access(self):
        rng=np.random.default_rng(32)
        x=features(rng.normal(size=(9,6,4)))
        assert x.shape==(54,31)
        y=rng.random(54)
        z=rng.permuted(np.broadcast_to(np.arange(54),(7,54)),axis=1)<19
        a,b=predict(x,x,z,y)
        for i,row in enumerate(z):
            visible=np.where(row,y,np.nan)
            c,d=predict(x,x,z[i:i+1],visible)
            self.assertAlmostEqual(c[0],a[i])
            np.testing.assert_allclose(d[0],b[i])
    def test_synthetic(self):
        rng=np.random.default_rng(3)
        n,t,j=40,6,3
        s=rng.integers(3,size=(n,t,j));w=rng.random(n);w/=w.sum()
        y=np.full(n*t,.5);X=features(s);P=selection(s,w)
        f=split(w,'demo','dev')
        assert len(np.unique(np.concatenate(f)))==n
        for u in [4,20]:
            z,v=simulations(y,X,w,t,P,f,u,('demo','dev',u),8)
            self.assertEqual(set(z),set(ARMS))
            for k,a in v.items():
                self.assertLess(a.max(),1.e-12,k)
    def test_exact(self):
        # Exhaust all pairs of independent within-half samples.
        rng=np.random.default_rng(43)
        X=features(rng.normal(size=(2,3,2)))
        y=rng.random(6);q=[]
        for i in range(3):
            for j in range(3):
                z=np.eye(3)
                _,a=predict(X[:3],X[3:],z[i:i+1],y[:3])
                _,b=predict(X[3:],X[:3],z[j:j+1],y[3:])
                proxy=np.r_[b[0],a[0]]
                q.append(proxy+3*np.r_[z[i],z[j]]*(y-proxy))
        np.testing.assert_allclose(np.mean(q,0),y,atol=1.e-12)
if __name__=='__main__':unittest.main()
