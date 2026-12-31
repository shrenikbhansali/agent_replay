"""Synthetic tests only. No WMT reader, release content or empirical values."""
from itertools import combinations, permutations
from unittest import TestCase, main

import numpy as np

from rank2.screen_pdp import choose, compare, occurrence_pdp, pdp, support


def fixture():
    # A,B occur in two contexts and reversed display order. A occurs again
    # with a different human grade on the same item, without B. E repeats
    # only across items. The item-system metric values are held fixed.
    ids = ["I","I","I","II"]
    sys = np.array([list(s) for s in ("ABC","DBA","EAD","ABE")])
    y = np.array([[93.,17.,42.],[79.,80.,0.],[31.,100.,56.],[100.,100.,0.]])
    rng = np.random.default_rng(134)
    table = {k:rng.integers(-2,6,17) for k in sorted(
        {(item,name) for item,row in zip(ids,sys) for name in row})}
    x = np.array([[table[item,name] for name in row] for item,row in zip(ids,sys)])
    return x,y,sys,np.array(ids)


def independent(x,y,sys,ids):
    # Deliberately construct every ordered pair, using ordinary Pearson.
    pool = {}
    for i,item in enumerate(ids):
        for a,b in permutations(range(3),2):
            key = item,sys[i,a],sys[i,b]
            pool.setdefault(key,[]).append((float(y[i,a]-y[i,b]),x[i,a]-x[i,b]))
    h = np.array([np.mean([e for e,_ in values]) for values in pool.values()])
    d = np.stack([values[0][1] for values in pool.values()])
    return np.array([np.corrcoef(h,col)[0,1] if col.std() and h.std() else 0. for col in d.T])


class Protocol(TestCase):
    def test_ordered_reference_17(self):
        x,y,sys,ids = fixture()
        ref = independent(x,y,sys,ids)
        self.assertEqual(ref.shape,(17,))
        np.testing.assert_allclose(pdp(x,y,sys,ids),ref,atol=2.e-15,rtol=0)
        np.testing.assert_allclose(pdp(x,y,sys,ids,ordered=True),ref,atol=2.e-15,rtol=0)
        self.assertEqual(support(sys,ids),
                         dict(screens=4,items=2,item_systems=8,repeated_item_systems=3,
                              pair_occurrences=12,distinct_pairs=10,ordered_differences=20,
                              repeated_pairs=2,extra_pair_screens=2,
                              multiplicity={"1":8,"2":2}))

    def test_invariances(self):
        x,y,sys,ids = fixture()
        want = pdp(x,y,sys,ids)
        for idx in permutations(range(3)):
            v = pdp(x[::-1,idx],y[::-1,idx],sys[::-1,idx],ids[::-1])
            np.testing.assert_allclose(want,v,atol=2.e-15,rtol=0)
        shift = (ids=="I")[:,None,None]*700.
        np.testing.assert_allclose(pdp(2.*x+shift,y/100,sys,ids),want,atol=2.e-15,rtol=0)
        np.testing.assert_allclose(pdp(-x,y,sys,ids),-want,atol=2.e-15,rtol=0)
        # Recode system names and item IDs. Equal display positions are irrelevant.
        sys_num = np.array([[100-ord(j) for j in t] for t in sys])
        np.testing.assert_allclose(pdp(x,y,sys_num,(ids=="I").astype(int)),want,atol=2.e-15)

    def test_repeat_and_weight_bridge(self):
        x,y,sys,ids = fixture()
        w = np.array([1,2,3,6])
        vals = compare(x,y,sys,ids,w)
        self.assertEqual(set(vals),{"deduplicated","occurrence","weighted"})
        np.testing.assert_array_equal(vals["deduplicated"],pdp(x,y,sys,ids))
        self.assertGreater(abs(vals["deduplicated"]-vals["occurrence"]).max(),1.e-3)
        self.assertGreater(abs(vals["weighted"]-vals["occurrence"]).max(),1.e-3)
        for name,count in (("occurrence",np.ones(len(w),int)),("weighted",w)):
            rows = np.repeat(np.arange(len(y)),count)
            # Give every copy a new item ID to suppress repeat pooling.
            ref = independent(x[rows],y[rows],sys[rows],np.arange(len(rows)))
            np.testing.assert_allclose(vals[name],ref,atol=2.e-15,rtol=0)
        clean = compare(x,y,sys,np.arange(len(y)))
        np.testing.assert_allclose(clean["deduplicated"],clean["occurrence"],atol=2.e-15)
        np.testing.assert_array_equal(clean["weighted"],clean["occurrence"])

    def test_repeat_pooled_perfection(self):
        # All six distinct pair means align, with two different contexts per
        # pair. A score that wins the pooled correlation loses triple utility.
        sys = np.array(list(combinations(range(4),3)))
        ids = np.zeros(4,dtype=int)
        v = np.array([1.,2/3,1/3,0.])
        x = np.stack([v[sys],v[[0,2,1,3]][sys]],axis=2)
        grades = np.array([[0,1,0],[1,0,0],[0,0,1],[0,1,0.]])
        y = 100*(.7*grades+.3*v[sys])
        a = compare(x,y,sys,ids)
        self.assertAlmostEqual(a["deduplicated"][0],1.)
        self.assertLess(a["deduplicated"][1],1.)
        self.assertLess(a["occurrence"][0],1.)
        util = y[np.arange(4)[:,None],x.argmax(1)].mean(axis=0)
        self.assertAlmostEqual(util[1]-util[0],15.)

    def test_signed_dot_not_centered_once(self):
        sys = np.array([["A","B","C"]])
        y = np.array([[100,20,0]])
        x = np.array([[[9.],[8.],[1.]]])
        d,h = [1,8,7],[80,100,20]
        r = pdp(x,y,sys,[0])[0]
        self.assertAlmostEqual(r,np.dot(d,h)/(np.linalg.norm(d)*np.linalg.norm(h)))
        self.assertGreater(abs(r-np.corrcoef(d,h)[0,1]),.1)

    def test_context_dependent_diagnostic(self):
        x,y,sys,ids = fixture()
        j = np.argsort(-x,axis=1,kind="stable").argsort(axis=1)
        w = np.array([.1,.2,.3,.4])
        for probs in [(1.,0,0),(2/3,1/3,0)]:
            z = np.array(probs)[j]
            val = occurrence_pdp(z,y,w)
            diff = w@((z*y[:,:,None]).sum(1)-y.mean(1)[:,None])
            norm = np.sqrt(w@((y-y.mean(1,keepdims=True))**2).sum(1))
            norm *= np.linalg.norm(np.array(probs)-1/3)
            np.testing.assert_allclose(val,diff/norm,rtol=0,atol=1.e-15)

    def test_zero_norm(self):
        x,y,sys,ids = fixture()
        x = x.astype(float)
        x[:,:,0] = (ids=="I")[:,None]
        self.assertEqual(pdp(x,y,sys,ids)[0],0.)
        np.testing.assert_array_equal(pdp(x,np.ones_like(y),sys,ids),np.zeros(17))
        x[:,:,0] = .1
        with self.assertRaisesRegex(ValueError,"constant"):
            pdp(x,y,sys,ids)
        self.assertEqual(occurrence_pdp(x,y)[0],0.)

    def test_invalid(self):
        x,y,sys,ids = fixture()
        wrong = x.copy()
        wrong[1,2,4] += 1
        bad = sys.copy()
        bad[0,1] = bad[0,0]
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            pdp(wrong,y,sys,ids)
        for args in [(x,y,bad,ids), (x,y,sys,ids[1:]), (x,y,sys,[None]*len(y)),
                     (x[:,:2],y,sys,ids), (x[:0],y[:0],sys[:0],ids[:0]),
                     (x,y+1,sys,ids), (x,y-1,sys,ids), (x,y*np.nan,sys,ids),
                     (np.full_like(x,np.inf,dtype=float),y,sys,ids),
                     (x,np.ma.masked_where(y==100,y),sys,ids)]:
            with self.assertRaises(ValueError):
                pdp(*args)
        for w in [[1,1],[1,0,1,1],[1,-1,1,1],[1,np.inf,1,1]]:
            with self.assertRaises(ValueError):
                compare(x,y,sys,ids,w)

    def test_tie_rule(self):
        v = np.array([.1,.2,.2])
        self.assertEqual(choose(v),1)
        self.assertEqual(choose(v,["a","z","b"]),2)
        self.assertEqual(choose([.2-1.e-14,.2]),1)
        self.assertEqual(choose([.2-1.e-14,.2],atol=1.e-12),0)
        with self.assertRaises(ValueError):
            choose(v,["a","a","b"])


if __name__=="__main__":
    main()
