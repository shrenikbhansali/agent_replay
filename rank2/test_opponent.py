"""Synthetic WMT22 tests. No archive reads or outcome access."""
import unittest
from itertools import combinations
import tempfile,json
from pathlib import Path
import numpy as np
from rank2 import opponent as op
from rank2.opponent_assess import assess

def make(seed=123,n=100,t=9):
    rng=np.random.default_rng(seed)
    h=-rng.integers(0,2,(n,t)).astype(float)
    s=rng.integers(0,6,(n,t,len(op.NAMES))).astype(float)
    return op.Panel('fake',np.array(['a'+str(i//3) for i in range(n)]),np.arange(n)%5==1,
               tuple('S'+str(i) for i in range(t)),h,s,np.ones((n,t))/t)

class Checks(unittest.TestCase):
    def test_exact(self):
        p=make(n=12)
        for k in (1,2,5,9):
            values=[]
            for ids in combinations(range(p.t),k):
                z=p.s[:,ids]
                m=z==z.max(1,keepdims=True)
                values.append((p.y[:,ids,None]*m).sum(1)/m.sum(1))
            np.testing.assert_allclose(np.mean(values,0),p.u[:,:,k-1],atol=1e-13)
    def test_order(self):
        self.assertEqual(op.first([0.,.1,.1],('x','z','b')),2)
        p=make()
        for v in p.selection()['fields']:
            self.assertIn(v['full'],v['field'])
            self.assertIn(v['auc'],v['field'])
    def test_plurality(self):
        np.testing.assert_allclose(op.plurality(['X','Y','X','Y','Z']),[.25,.25,.25,.25,0.])
    def test_numeric(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'raw'
            f.write_text('b 2\na 3\na 4\nb 1\nb masked\na masked\n')
            np.testing.assert_allclose(op.numeric(f,[1,0],['a','b'],3),[[4,1],[3,2]])
            with self.assertRaises(ValueError):op.numeric(f,[2],['a','b'],3)
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            data={'fake':make(1431)}
            hist=op.history({'fake':make(389)})
            out=op.reports(data,hist,Path(d))
            r=assess(data,hist,out,Path(d),draws=512)
            for v in (hist,out,r):json.dumps(v,allow_nan=False)
            self.assertEqual(r['primary']['groups'],34)
            for v in r['certified'].values():
                self.assertGreaterEqual(v['max_bound']+1.e-12,v['max_loss'])
            out['directions']['fake']['design']['table']['display'][0][0]+=10
            with self.assertRaises(AssertionError):assess(data,hist,out,Path(d),draws=512)
if __name__=='__main__':unittest.main()
