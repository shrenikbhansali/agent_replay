import itertools,unittest
import numpy as np
from rank2.sparse import options,verify,audit,weights
from rank2.panel import build

class Sparse(unittest.TestCase):
    def test_all(self):
        rng=np.random.default_rng(238921)
        for t in (3,4,5,6):
            for i in range(14):
                y=rng.integers(0,2,t,dtype=np.uint8)
                s=rng.integers(0,t,t).astype(float)
                for k in (2,t):
                    for opt in options(y,s,k):
                        verify(y,s,k,opt)
                        shift,cost,z,cut=opt
                        o=np.argsort(-s)
                        ss=s.copy()
                        ss[o[:cut]]-=t
                        seq=np.array(list(itertools.permutations(range(t),k)))
                        win=np.argmax(ss[seq],1)
                        p=y[seq[np.arange(len(seq)),win]].mean()
                        assert abs(p-z/weights(t,k)[0])<1.e-12
    def test_bands(self):
        n=56
        y=np.tile([1,0,0,1],(n,1))
        # On one row put a pass first, on the next one last and another pass first.
        s=np.tile([[4,3,1,2],[4,2,3,1]],(n//2,1))
        x=build(y,np.stack([s]*4,axis=2),[list('abcd')]*n,['a','b','c','d'],['z']*n)
        out=audit(x,4)['config'][1]
        assert out['any_order'] and len(out['certified_winners'])==4
