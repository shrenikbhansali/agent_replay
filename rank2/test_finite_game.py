"""Synthetic finite-panel tests. No loaders, promoted files or CLI runs."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
import json
import unittest
from unittest.mock import patch

import numpy as np

from rank2 import finite_game as f, game_audit, rounds


def example():
    perms = [[int(v, 16) for v in key+"cdef"] for key in ("01234576b89a", "01482596b37a")]
    designs = {str(k): rounds.indices(rounds.rounds(4, p)).ravel().tolist()
               for k, p in enumerate(perms)}
    h = dict(schedule=designs, match=dict(names=list(designs), judges=[0, 1]))
    x = -np.argsort([p[:4]+p[12:]+p[4:12] for p in perms]).T
    y = np.array([[1]*12+[0]*4])
    return {s: f.menu_table(y, x[None, :, ::stride], ["g"])
            for s, stride in zip(f.SIDES, [1, -1])}, h


class TestFiniteGame(unittest.TestCase):
    def test_table_with_ties_unequal_cluster_sizes(self):
        rng = np.random.default_rng(1234)
        x = rng.integers(0, 3, (5, 16, 2))
        x[0] = 0
        y = rng.uniform(size=(5, 16))
        y[0, 0] = np.nextafter(0., 1.)  # exact denominator exceeds float64 range
        y[1, 9] = 1.
        groups = ["a", "b", "a", "b", "b"]
        n = Counter(groups)
        tab = json.loads(json.dumps(f.menu_table(y, x, groups)))
        for menu, row in zip(f.MENU.tolist(), tab["values"]):
            for judge, v in enumerate(row):
                # Python max returns the first winner in case of a tie.
                expect = sum(F(y[i, max(menu, key=lambda c: x[i, c, judge])])/n[group]
                             for i, group in enumerate(groups))/len(n)
                self.assertEqual(F(v, tab["scale"]), expect)
        y[0, 0] = np.nan
        with self.assertRaises(AssertionError):
            f.menu_table(y, x, groups)

    def test_reversal_and_audit(self):
        tables, h = example()
        z = json.loads(json.dumps(f.analyze(tables, h)))
        # The two five-round designs each give their informed judge 19/20 and
        # the other 14/20. Opposite recommendations apply to the second split.
        m = z["metrics"]
        for k in ["history", "assessment", "history_bank", "assessment_bank", "stress"]:
            self.assertLessEqual(m[k]["lower"], 12.5+1.e-8)
            self.assertGreaterEqual(m[k]["upper"], 12.5-1.e-8)
            self.assertLess(m[k]["width"], 1.e-5)
        self.assertEqual(m["match_signed"]["lower"], -12.5)
        self.assertEqual(m["match_oracle"]["lower"], 12.5)
        self.assertEqual(m["match_recommendation"]["upper"], 25.)
        self.assertAlmostEqual(m["transfer_signed"]["lower"], -12.5, places=5)
        self.assertAlmostEqual(m["transfer_design"]["upper"], 0., places=5)
        self.assertAlmostEqual(m["transfer_recommendation"]["lower"], 25., places=5)
        with patch.object(f, "_program", side_effect=RuntimeError("optimizer called")):
            self.assertEqual(z, f.analyze(tables, h, z["witness"]))
        table, witness = tables["history"], z["witness"]["history"]
        U = [[F(v, table["scale"]) for v in r] for r in table["values"]]
        independent = game_audit.certify(U, dict(witness, t=16, k=4))
        lo, hi = f.certify(table, witness)
        self.assertLessEqual(F(independent["lower_exact"]), lo)
        self.assertLessEqual(lo, F(1, 8))
        self.assertLessEqual(F(1, 8), hi)
        self.assertLessEqual(hi, F(independent["upper_exact"]))
        bad = deepcopy(h)
        bad["schedule"]["0"][0] = bad["schedule"]["0"][1]
        with self.assertRaises(AssertionError):
            f.analyze(tables, bad, z["witness"])

    def test_rational_repair_and_witness_rejection(self):
        tables, _ = example()
        d = tables["history"]
        # Grossly unbalanced proposal, no trustworthy prices. Repair still
        # gives a legal law, and all 1820 residuals guard the asserted upper.
        row = dict(j=0, w=[[11, .7], [22, .3]], support=2, mass=1.)
        z = dict(pi=[.5, .5], rows=[row], dual=[[1.]*120, [-.99]*120])
        lower, upper = f.certify(d, z)
        self.assertEqual(lower, 0.)
        self.assertGreaterEqual(upper, F(1, 8))
        law, _ = game_audit.sparse(row, f.M)
        repaired = game_audit.repair(16, 4, f.PAIRS, f.FACES, law)
        loads = Counter()
        for mass, menu in zip(repaired, f.MENU.tolist()):
            self.assertGreaterEqual(mass, 0)
            for i, a in enumerate(menu):
                for b in menu[i+1:]:
                    loads[a, b] += mass
        self.assertEqual(len(loads), 120)
        self.assertEqual(set(20*v for v in loads.values()), {sum(repaired)})
        with self.assertRaises(AssertionError):
            f.certify(d, dict(z, pi=[-.1, 1.1]))
        with self.assertRaises(AssertionError):
            f.certify(d, dict(z, dual=[[1.]*119]*2))
        row["w"][1][0] = 11
        with self.assertRaises(AssertionError):
            f.certify(d, z)

    def test_fixed_and_adaptive(self):
        t = dict(scale=7, values=[[6, 2]]*f.M)
        z = f.propose(t, limit=1)
        self.assertEqual(f.certify(t, z), (F(0), F(0)))
        fixed = [.25, .75]
        z = f.propose(t, fixed=fixed)
        self.assertEqual(f.certify(t, z, fixed), (F(3, 7), F(3, 7)))

    def test_tick_aggregation(self):
        a, b = F(1, 3), F(-1, 13)
        z = {k: dict(metrics=dict(x=f.points(u))) for k, u in (("a", a), ("b", b))}
        q = f.summarize(z, dict(a=1, b=5))
        row = q["metrics"]["x"]
        truth = 100*(a+5*b)/6
        self.assertLessEqual(F(row["lower"]), truth)
        self.assertGreaterEqual(F(row["upper"]), truth)
        self.assertEqual((row["negative"], row["positive"], row["zero"]), (1, 1, 0))
        self.assertEqual(q["weights"], {"a": "1/6", "b": "5/6"})


if __name__ == "__main__":
    unittest.main()
