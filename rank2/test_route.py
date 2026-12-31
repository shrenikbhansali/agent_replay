import unittest
import numpy as np
from types import SimpleNamespace
from rank2.route import predict,cdf
from rank2.route_eval import targeting,analyze,groups
from rank2.mt_inference import Resampling

class Route(unittest.TestCase):
    def test_cdf(self):
        A=np.arange(9).reshape(3,3,1);w=np.array([.2,.3,.5])
        for col in [True,False]:
            X,Z=cdf(A,A,w,col)
            np.testing.assert_array_equal(X,Z)
            self.assertAlmostEqual(w@X[:,:,0].mean(1),.5)
            x,y=cdf(np.ones(A.shape),np.ones(A.shape),w,col)
            np.testing.assert_allclose(x,.5)
    def test_covariance(self):
        y=np.array([[1.,0.],[.5,1.]])
        probs=np.eye(2)[:,None,:]
        a,b,c,q=targeting(probs,y,np.array([.5,.5]))
        np.testing.assert_allclose([a[0],b[0],c[0]],[1.,.625,.375])
    def test_policy(self):
        u=np.random.default_rng(2)
        n,t,j=42,12,4
        A=u.integers(5,size=(n,t,j));B=u.integers(7,size=(20,t,j))
        w=np.ones(n)/n
        Y=u.random(size=(n,t))
        actions=dict(Pair=2,Full=1)
        out=predict(A,Y,B,w,actions)
        d=SimpleNamespace(groups=np.arange(20)//2)
        v=Resampling({0:d},128,4).view(d,np.ones(20)/20)
        r,x=analyze(out,B,u.random(size=(20,t)),v,list('abcd'))
        self.assertEqual(r['anchor'],int(np.argmax(w@Y)))
        z=groups([x,x])
        self.assertAlmostEqual(z['gap'],r['empirical_gap'])
        for k in ['Stack','Borda','Ordinal']:
            mu,over,mix,signal,cost=z['policies'][k]['means'][:5]
            self.assertAlmostEqual(mu-mix,signal)
            self.assertAlmostEqual(over,signal-cost)
    def test_constant(self):
        rng=np.random.default_rng(1);Y=rng.random((32,8))
        A=np.zeros((32,8,2))
        a=predict(A,Y,A,np.ones(32)/32,dict(Pair=1))
        for k in ['Ordinal','Stack','Rich']:np.testing.assert_array_equal(a[k],a['Fixed'])
if __name__=='__main__':unittest.main()
