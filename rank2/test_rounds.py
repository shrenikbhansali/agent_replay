"""Offline design and optimization tests. All objectives are synthetic."""
from collections import Counter
from itertools import combinations
import json
import math
import unittest

import numpy as np

from rank2 import rounds as d


class DesignTests(unittest.TestCase):
    def test_design_and_indices(self):
        rng = np.random.default_rng(7)
        for q in (3,4,5):
            t = q*q
            all_menus = d.menus(q)
            self.assertEqual(all_menus.shape,(math.comb(t,q),q))
            self.assertTrue(all(tuple(row)==want for row,want in
                                zip(all_menus,combinations(range(t),q))))
            # Exercise every possible input to the two-part mask lookup.
            masks = np.sum(2**all_menus,axis=1)
            np.testing.assert_array_equal(d._rank(masks,d._tables(q)),np.arange(len(all_menus)))
            base = d.rounds(q)
            expected = Counter(combinations(range(t),2))
            for p in [np.arange(t),*map(lambda _:rng.permutation(t),range(12))]:
                schedule = d.rounds(q,p)
                self.assertTrue(d.validate(schedule))
                np.testing.assert_array_equal(schedule,np.sort(p[base],axis=2))
                observed = Counter(pair for block in schedule.reshape(-1,q)
                                   for pair in combinations(block,2))
                self.assertEqual(observed,expected)
                for r in schedule:
                    self.assertEqual(sorted(r.ravel()),list(range(t)))
                for r,s in combinations(schedule,2):
                    self.assertTrue(all(len(set(x)&set(y))==1 for x in r for y in s))
                ids = d.indices(schedule.tolist())
                self.assertEqual(ids.shape,(q+1,q))
                np.testing.assert_array_equal(all_menus[ids],schedule)
            # Published arrays are independent of any cached state.
            base.fill(0)
            self.assertTrue(d.validate(d.rounds(q)))

    def test_field_four(self):
        # y=u*x gives [0,u,u+1,1]. Modulo-four multiplication fails this test.
        s = d.rounds(4)
        self.assertEqual(s[3,0].tolist(),[0,6,11,13])
        self.assertEqual(s[3,1].tolist(),[1,7,10,12])

    def test_invalid_inputs(self):
        for q in [0,2,True,3.0,6,7]:
            with self.assertRaises(ValueError):
                d.rounds(q)
        for perm in [list(range(8)),np.zeros(9,int),np.arange(9,dtype=float),
                     np.arange(9).reshape(3,3),np.arange(9)+1]:
            with self.assertRaises(ValueError):
                d.rounds(3,perm)
        s = d.rounds(4)
        duplicates = s.copy()
        duplicates[2] = s[1]
        for bad in [duplicates,s[:3],s[:,:,::-1],s.astype(float),s+1,s.reshape(-1,4)]:
            with self.assertRaises(ValueError):
                d.validate(bad)
            with self.assertRaises(ValueError):
                d.indices(bad)
        for val in [np.full(84,np.inf),np.full(84,np.nan),np.zeros(83),np.zeros((84,1)),
                    np.ones(84,complex)]:
            with self.assertRaises(ValueError):
                d.optimize(3,val,4)
        for kw in [{"seed":-1},{"seed":3,"nstarts":0},{"seed":3,"steps":-1}]:
            with self.assertRaises(ValueError):
                d.optimize(3,np.zeros(84),**kw)

    def test_exhaustive_three(self):
        reps = d.exhaustive_three()
        self.assertEqual(reps.shape,(840,4,3,3))
        ids = np.stack([d.indices(s).ravel() for s in reps])
        keys = {tuple(sorted(row)) for row in ids}
        self.assertEqual(len(keys),840)
        self.assertEqual(set(np.bincount(ids.ravel())),{120})
        for s in d.random_schedules(3,722,count=100):
            self.assertIn(tuple(sorted(d.indices(s).ravel())),keys)
        planted = np.zeros(84)
        planted[ids[312]] = 1.
        for val in [planted,np.random.default_rng(7).normal(size=84)]:
            got = d.optimize(3,val,109,nstarts=1,steps=0)
            self.assertTrue(got["meta"]["exact"])
            totals = val[ids].sum(axis=1)
            self.assertAlmostEqual(got["high_value"],totals.max())
            self.assertAlmostEqual(got["low_value"],totals.min())
            self.check_result(3,got,val)

    def test_gains_every_swap(self):
        # Externally recompute a score using sorted generator labels and
        # an ordinary combinations dictionary instead of cached masks.
        rng = np.random.default_rng(9901)
        for q in (3,4,5):
            t = q*q
            payoffs = rng.integers(-10,11,math.comb(t,q))
            lookup = dict(zip(combinations(range(t),q),payoffs))
            def payoff(p):
                return sum(lookup[tuple(row)] for row in d.rounds(q,p).reshape(-1,q))
            p = rng.permutation(t)
            base = payoff(p)
            delta = d._gains(d._bits(p),payoffs,d._swaps(q))
            brute = []
            for i,j in combinations(range(t),2):
                x = p.copy()
                x[i],x[j] = x[j],x[i]
                brute.append(payoff(x)-base)
            np.testing.assert_array_equal(delta,brute)

    def check_result(self,q,got,v):
        json.dumps(got["meta"],allow_nan=False)
        for side in ("high","low"):
            info = got["meta"][side]
            s = got[side]
            np.testing.assert_array_equal(s,d.rounds(q,info["permutation"]))
            value = v[d.indices(s)]
            self.assertAlmostEqual(value.sum(),got[side+"_value"])
            self.assertAlmostEqual(value.mean(),info["mean"])

    def test_restarts_greedy_and_stopping(self):
        for q in (4,5):
            n = 5
            v = np.random.default_rng(7281).integers(-100,101,math.comb(q*q,q))
            v.flags.writeable = False
            random = d.random_schedules(q,77,count=n)
            totals = [v[d.indices(s)].sum() for s in random]
            init = d.optimize(q,v,77,nstarts=n,steps=0)
            self.assertEqual(init["high_value"],max(totals))
            self.assertEqual(init["low_value"],min(totals))
            np.testing.assert_array_equal(init["high"],random[np.argmax(totals)])
            np.testing.assert_array_equal(init["low"],random[np.argmin(totals)])
            result = d.optimize(q,v,77,nstarts=n,steps=100)
            again = d.optimize(q,v,77,nstarts=n,steps=100)
            self.assertEqual(again["meta"],result["meta"])
            self.assertFalse(result["meta"]["exact"])
            self.check_result(q,result,v)
            self.assertGreaterEqual(result["high_value"],max(totals))
            self.assertLessEqual(result["low_value"],min(totals))
            for side in ("high","low"):
                info = result["meta"][side]
                self.assertEqual(info["initial"],totals[info["index"]])
                self.assertEqual(info["stop"],"no_improving_swap")
                delta = d._gains(d._bits(info["permutation"]),v,d._swaps(q))
                self.assertTrue(np.all(delta<=0 if side=="high" else delta>=0))
            one = d.optimize(q,v,77,nstarts=1,steps=1)
            start = np.random.default_rng(77).permutation(q*q)
            delta = d._gains(d._bits(start),v,d._swaps(q))
            self.assertEqual(one["high_value"],totals[0]+max(0,delta.max()))
            self.assertEqual(one["low_value"],totals[0]+min(0,delta.min()))

    def test_constant_and_sign(self):
        for q in (3,4,5):
            v = np.full(math.comb(q*q,q),-.5)
            result = d.optimize(q,v,5,nstarts=3)
            self.assertEqual(result["high_value"],-.5*q*(q+1))
            np.testing.assert_array_equal(result["high"],result["low"])
            synthetic = np.random.default_rng(71).normal(size=len(v))
            a = d.optimize(q,synthetic,5,nstarts=3)
            b = d.optimize(q,-synthetic,5,nstarts=3)
            np.testing.assert_array_equal(a["high"],b["low"])
            np.testing.assert_array_equal(b["high"],a["low"])


if __name__ == "__main__":
    unittest.main()
