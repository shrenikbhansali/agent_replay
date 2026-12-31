import itertools, unittest, numpy as np
from rank2.utility import utility, paired, auc, mix

class ExactCurves(unittest.TestCase):
    def test_brute(self):
        rng=np.random.default_rng(639312)
        for t in range(1,7):
            y=rng.integers(2,size=(14,t))
            s=rng.integers(3,size=(14,t,3))
            for k in range(1,t+1):
                # Every ordered subsequence defines a slate and its common tie priority.
                sub=np.array(list(itertools.permutations(range(t),k)))
                labels=y[:,sub]
                chosen=np.argmax(s[:,sub],axis=2)
                g=np.take_along_axis(labels,chosen,axis=2)
                u,d=paired(y,s,k)
                np.testing.assert_allclose(g.mean(1),u,atol=1.e-12)
                np.testing.assert_allclose((g[:,:,:,None]!=g[:,:,None,:]).mean(1),d,atol=1.e-12)
                np.testing.assert_allclose((labels.max(2)!=labels.min(2)).mean(1),mix(y,k),atol=1.e-12)
                if k==2:
                    m=labels.max(2)!=labels.min(2)
                    mask=m.any(1)
                    np.testing.assert_allclose(auc(y,s)[mask],((g*m[:,:,None]).sum(1)[mask]/m.sum(1)[mask,None]))
    def test_long(self):
        rng=np.random.default_rng(440)
        y=rng.integers(2,size=(30,64));s=rng.integers(50,size=(30,64,4))
        q=rng.permutation(64)
        u,d=paired(y,s,8)
        a,b=paired(y[:,q],s[:,q],8)
        np.testing.assert_allclose(u,a,atol=1.e-13)
        np.testing.assert_allclose(d,b,atol=1.e-13)
        np.testing.assert_allclose(utility(y,s,1),y.mean(1)[:,None]*np.ones((1,4)),atol=1e-13)
