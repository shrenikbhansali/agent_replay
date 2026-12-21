"""Independent small checks of interval construction, not asymptotic tests."""
import unittest,itertools
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import audit_ci as ci
import batches


class TestAuditCI(unittest.TestCase):
    def test_hyper(self):
        # Condition on any number of hits. Sample sizes for the second draw
        # are permitted to depend on the *observed* hit count of the first.
        for n in range(3,11):
            z=np.arange(n)
            for s in (1,n//2,n-1,n):
                @lru_cache(None)
                def bounds(c,j,t):
                    return ci.bounds([ci.Block(n,s,c,j,(t,))],.20)[0]
                for m in range(n+1):
                    for t in range(m+1):
                        # Independent census enumeration of the first sample.
                        counts=Counter()
                        for subset in itertools.combinations(z,s):
                            c=sum(q<m for q in subset)
                            j=c//2
                            counts[c,j]+=1
                        risk=0.
                        for (c,j),weight in counts.items():
                            # Given c, a verified subset of size j is uniform
                            # among all m hits.
                            results=Counter(sum(q<t for q in ix) for ix in itertools.combinations(range(m),j))
                            bad=sum(r for h,r in results.items() if not bounds(c,j,h)[0]<=t<=bounds(c,j,h)[1])
                            risk+=weight*bad/sum(results.values())
                        self.assertLessEqual(risk/sum(counts.values()),.20+1e-13)

    def test_trace(self):
        for n,prob in ((6,.2),(50,.0),(1000,.1),(10000,.00001),(5000,.6)):
            rng=np.random.default_rng([n,863])
            bits=rng.random((3,n))<prob
            q=batches.requests(n,[2,2],rng)
            trace=[]
            try:
                r=next(q)
                while True:
                    y=bits[0,r.current];x=bits[1:,r.previous]
                    trace.append((r,y,x))
                    r=q.send((y,x))
            except StopIteration as e:
                branch=e.value.branch
            off,g=ci.partition(n,trace,branch)
            self.assertTrue(np.all(off[:-1]<=off[-1]))
            test=ci.bands(n,trace,branch)
            self.assertEqual(test.shape,(3,2))
            self.assertTrue(np.all((test>=0)&(test<=n)))
            self.assertTrue(np.all(test[:,0]<=test[:,1]))
            self.assertTrue(np.all(test[:-1,1]<=test[-1,1]))

if __name__=='__main__':unittest.main()
