"""All fixtures are invented, with no archive or forecast access."""
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations
import json
from types import SimpleNamespace
import unittest

import numpy as np

from rank2 import hotpot_coord as co, hotpot_envelope as env, hotpot_law as law
from rank2 import reading_general as theory
from rank2.test_hotpot_law import fixture, TAGS


def synthetic(x, y):
    a, b, full = co._winners(x)
    z = SimpleNamespace(tags=["synthetic"], inc={"r": a[None]}, ent={"r": b[None]},
                        slots={"r": full[None]})
    t, bounds = env._item(z, y.reshape(len(y), 16), "r")
    return t[0], {k: tuple(v[0] for v in p) for k, p in bounds.items()}


def brute(table):
    p6 = np.array(list(permutations(range(6))))
    cohort = 6 * table[:, np.arange(6), p6].sum(2)
    # Independent fair orientations for each class in both cohorts.
    triple = np.stack([sum(3 * table[:, a, b] for i, j in enumerate(p)
                           for a in (i, 5 - i) for b in (j, 5 - j))
                       for p in permutations(range(3))], axis=1)
    return {"cohort": (cohort.min(1), cohort.max(1)), "triple": (triple.min(1), triple.max(1))}


class TestEnvelope(unittest.TestCase):
    def test_shapes(self):
        lengths = [tuple(reversed(z)) for z in combinations_with_replacement(range(4), 3)]
        h = np.asarray(lengths)
        low, high = 9 - env._upper(3 - h[:, ::-1]), env._upper(h)
        for i, v in enumerate(lengths):
            self.assertEqual((F(int(low[i]), 3), F(int(high[i]), 3)), theory.limits(v))

    def test_pair_certificates(self):
        rng = np.random.default_rng(179)
        x = rng.integers(-2, 3, size=(4, 8, 2))
        y = rng.integers(0, 2, size=x.shape)
        x[0] = -1
        x[0, 0, 1], x[0, 4, 1] = 10., 9.
        x[0, 1:4, 0], x[0, 5:, 0] = [8, 5, 7], [6, 4, 3]
        y[0] = 0
        y[0, [1, 5], 0] = 1
        cells, bounds = synthetic(x, y)
        low, high = bounds["pair"]
        self.assertEqual(int(high[0] - low[0]), 9)
        self.assertEqual(int(high[0] - cells[0].sum()), 5)
        for i, t in enumerate(cells):
            for target, sign in ((high[i], 1), (low[i], -1)):
                law_num, d, _ = law._pair(t, sign)  # exact primal and dual certificates
                self.assertEqual(F(int(target), 36), F(int((law_num * t).sum()), d))

    def test_ties_both_modes_and_complements(self):
        rng = np.random.default_rng(91)
        x = rng.integers(-3, 3, size=(190, 8, 2))
        y = rng.integers(0, 2, size=x.shape)
        x[0] = 3  # all tied
        x[1, 0, :], x[1, 4, :] = [7, 9], [6, 8]  # two copies of multiplicity three per cohort
        cells, bounds = synthetic(x, y)
        for fam, exact in brute(cells).items():
            np.testing.assert_array_equal(bounds[fam], exact)
        _, opposite = synthetic(x, 1 - y)
        for fam in bounds:
            np.testing.assert_array_equal(opposite[fam][0], 36 - bounds[fam][1])
            np.testing.assert_array_equal(opposite[fam][1], 36 - bounds[fam][0])
            self.assertEqual(bounds[fam][1][0] - bounds[fam][0][0], 0)
        # Distinct-score swap of cohort identities leaves utilities unchanged.
        z = rng.normal(size=x.shape)
        _, before = synthetic(z, y)
        _, after = synthetic(np.roll(z, 4, axis=1), np.roll(y, 4, axis=1))
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])

    def test_coverage_rectangle(self):
        # A designated correct retrieved slot. Among masks missing that
        # slot, assign correctness to distinct available backup cold slots.
        y = np.zeros((25, 8, 2), int)
        for z, (a, b) in enumerate(np.ndindex(5, 5)):
            for offset, fail in [(0, a), (4, b)]:
                if fail < 4:
                    y[z, offset, 1] = 1
                    y[z, offset + 1:offset + 4 - fail, 0] = 1
        table, bounds = env._coverage(y.reshape(25, 16))
        for name, truth in brute(table[0]).items():
            np.testing.assert_array_equal(np.array(bounds[name])[:, 0], truth)
        for z, (a, b) in enumerate(np.ndindex(5, 5)):
            lo, hi = (int(r[0, z]) for r in bounds["pair"])
            if max(a, b) == 4:
                self.assertEqual(lo, hi)
                self.assertEqual(lo, table[0, z].sum())
            else:
                l, u = theory.rectangle(3, a, b)
                self.assertEqual((lo, hi), (36 - 3 * u, 36 - 3 * l))

    def test_authenticated_rows_and_price(self):
        train, test, y, held, order, _ = fixture(20, 21)
        z = law.fit(train, test, y, TAGS, order)
        outcome = law.values(z, held)
        bound = env.values(z, held)
        summary = env.price(z, held)
        json.dumps(summary, allow_nan=False)
        for fam in law.FAMILIES:
            for arm in ("q", "r", "e", "coverage"):
                name = f"{fam}/{arm}"
                record = summary[name]
                for k in ("low", "high", "product"):
                    if k != "product":
                        np.testing.assert_allclose(record["levels"]["history"][k],
                                                   outcome[f"{name}/{k}"].mean(), atol=1.e-15)
                    else:
                        np.testing.assert_array_equal(bound[f"{name}/product"], outcome[f"{name}/product"])
                for term in ("low", "high", "span"):
                    self.assertAlmostEqual(bound[f"{name}/{term}"].mean(),
                                           record["levels"]["item_judge"][term])
                    if arm != "coverage":
                        direct = [bound[f"{name}/{term}/{tag}"] for tag in TAGS]
                        np.testing.assert_allclose(np.mean(direct, axis=0), bound[f"{name}/{term}"])
                    self.assertTrue(all(c[term] >= 0 for c in record["costs"].values()))
                spread = record["levels"]["history"]["span"]
                total = sum(t["span"] for t in record["costs"].values())
                self.assertAlmostEqual(spread + total, record["levels"]["item_judge"]["span"])
        z.inc["q"][0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            env.values(z, held)


if __name__ == "__main__":
    unittest.main()
