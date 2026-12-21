"""Callback equivalence and order balance, no checkpoint inference."""
import unittest,itertools
import numpy as np
import time_rules as tr
import insertion as ins
import insert_decision as select
import four_round as f
import insert_certificate as cert
import collections


class Rule(unittest.TestCase):
    def test_schedule(self):
        for h in range(f.P+1):self.assertEqual(f.length(h),cert.length(h))
        for L,first,last in cert.GROUPS[91]:
            for c in range(first,f.R-L+last+1):
                h=f.reserve(L,c)
                self.assertEqual(h,2*cert.capacity(91,L,c))
                self.assertTrue(2<=h<L and f.R<=4*(f.R-h))

    def test_timing(self):
        print('timer signature',tr.validate_code())
        rng=np.random.default_rng(921039)
        orders=[]
        for sid,branch in itertools.product(range(8),[0,1]):
            choices=tr.sequence(sid,branch)
            orders.append(choices)
            for m in [0,1,7,77,2250,30000,50000]:
                bits=rng.random((4,f.N))<.3
                bits[branch]=rng.permutation(f.N)<m
                def init():return np.random.default_rng([920013,sid,branch])
                for method in choices:
                    trace=[]
                    used=np.zeros_like(bits)
                    def ask(wave,phase,slots,idx):
                        assert not used[np.ix_(slots,idx)].any()
                        assert len(set(idx))==len(idx)
                        used[np.ix_(slots,idx)]=True
                        trace.append((wave,phase))
                        return bits[np.ix_(slots,idx)]
                    a=tr.run(sid,branch,method,ask)
                    self.assertTrue(0<a['cost']==used.sum()<=f.N and a['rounds']==trace[-1][0])
                    self.assertTrue(np.isfinite(a['estimate']).all())
                    self.assertTrue(np.array_equal(used[2],used[3]))
                    if method!='uniform':self.assertFalse((~bits[branch]&used[2]).any())
                    if method=='quota':
                        ids=init().permutation(f.N)
                        y=bits[branch,ids]
                        prefix=np.cumsum(1+2*y)
                        k=int((prefix<=f.N).sum())
                        e=(~bits[[2,3]][:,ids[:k]]&y[:k]).mean(1)
                        np.testing.assert_allclose(e,a['estimate'])
                        self.assertEqual(k,a['accepted'])
                    if method=='insertion':
                        old=[lambda k:bits[2,k],lambda k:bits[3,k]]
                        r=ins.audit(select.chosen,lambda k:bits[branch,k],old,init())
                        np.testing.assert_allclose(r.fraction,a['estimate'],rtol=1.e-13)
                        self.assertEqual(r.cost,a['cost'])
                        self.assertLessEqual(r.rounds,4)
                        one=f.audit(lambda k:bits[branch,k],old[:1],init())
                        self.assertAlmostEqual(one.fractions[0],a['estimate'][0])
        for j in range(4):
            self.assertEqual(set(collections.Counter(o[j] for o in orders).values()),{4})
        pair_counts=collections.Counter(t for o in orders for t in zip(o,o[1:]))
        self.assertEqual(len(pair_counts),12)
        self.assertEqual(set(pair_counts.values()),{4})


if __name__=='__main__':unittest.main()
