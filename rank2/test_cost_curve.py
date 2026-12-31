import unittest
from rank2.cost_curve import *
class CostExperiment(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(456)
        y=rng.integers(2,size=(16,32),dtype=np.uint8)
        y[0]=1;y[1]=0;y[:,31]=y[:,0]
        s=rng.integers(6,size=(16,32,3)).astype(float)
        same=np.tile(np.arange(32),(16,1))
        same[:,31]=0
        self.x=Panel(y,s,same,same,('a','b','c'),np.arange(16)).cached()
    def test_summary(self):
        x=self.x
        z=simulate(x,10,[60,500],10,4)
        self.assertEqual(z[60].shape,(1,10,len(ORDER),5))
        self.assertTrue((z[500][0,:,:6,1]==14*31*3).all())
        self.assertTrue((z[60][0,:,:6,1]==180).all())
        for i,k in enumerate([None,2,4,8,16,32]):
            v=utility(x.y,x.s,k)[2:] if k else auc(x.y,x.s)[2:]
            chosen=z[500][0,:,i,0]
            self.assertTrue(np.allclose(v.mean(0)[chosen],v.mean(0).max()))
        info=describe(z[500][0],*paired(x.y,x.s,32))
        self.assertAlmostEqual(info['methods']['f32']['regret'],0.)
    def test_rosters(self):
        x=self.x
        z=simulate(x,11,[60],2,3,np.array([[0,1],[2,2]]))[60]
        self.assertEqual(z.shape,(2,2,len(ORDER),len(FIELDS)))
        self.assertTrue((z[0,:,:,1]==0).all())
        self.assertTrue((z[1,:,:6,2]==1).all())
