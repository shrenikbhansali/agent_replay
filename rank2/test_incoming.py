import itertools
from unittest import TestCase
import numpy as np
from rank2.incoming import incomplete,mix,regret

class TestMissingGrade(TestCase):
    def test_endpoints(self):
        rng=np.random.default_rng(142)
        for i in range(12):
            n,t,j=4,5,3
            s=rng.integers(0,3,size=(n,t,j))
            w=rng.dirichlet(np.ones(n))
            y=rng.random((n,t))*100
            v,c,q,mat=incomplete(s,y,w,3)
            y[:,3]=np.nan
            other=incomplete(s,y,w,3)
            for k in v:np.testing.assert_array_equal(v[k],other[0][k])
            p,hi,lo=mix(c,q,w)
            self.assertLessEqual(hi,mat.max(1).min()+1e-9)
            for r in [*np.eye(j),p]:
                mx=np.max([u-u@r for x in itertools.product(range(2),repeat=n) for u in [c+(w*x)@q]],axis=0)
                np.testing.assert_allclose(mx,regret(c,q,w,r),atol=1.e-12)
