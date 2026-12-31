"""Tiny synthetic checks of the sign-only fixed-ranking loss certificate."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
import unittest

import numpy as np
from scipy.optimize import linprog

from rank2 import sign_bound as sb


def primal(x, groups, admit, k):
    """Independent unreduced LP. One free grade per original item and arm."""
    n, t = x.shape
    counts = Counter(groups)
    p = [1/(len(counts)*counts[g]) for g in groups]
    def gain(S):
        D = np.zeros((n, t))
        for i in range(n):
            first = max(range(4), key=lambda j: x[i, j])
            new = max([first]+[4+j for j in S], key=lambda j: x[i, j])
            D[i, new] += p[i]
            D[i, first] -= p[i]
        return D.ravel()
    C = [gain(S) for r in range(1, k+1) for S in combinations(admit, r)]
    out = linprog(gain(admit), A_ub=-np.array(C), b_ub=np.zeros(len(C)),
                  bounds=(0, 1), method="highs")
    assert out.success
    return -out.fun


def fixture():
    x = np.zeros((3, 7))
    for i in range(3):
        x[i, 4+i] = 2
        x[i, 4+(i+1) % 3] = 1
    return x


class TestSigns(unittest.TestCase):
    def test_triangle(self):
        x = fixture()
        case = sb.diagnose(x, np.zeros_like(x), list("ABC"))
        self.assertEqual(case["graph"]["edges"], 3)
        self.assertEqual(case["zero_threshold"], 3)
        for k, value in enumerate([.5, 1/3, 0.], 1):
            b = case["widths"][str(k)]["bound"]
            self.assertAlmostEqual(primal(x, list("ABC"), [0, 1, 2], k), value)
            self.assertLessEqual(b["interval"][0], value)
            self.assertGreaterEqual(b["interval"][1], value)
            sb.verify_bound(case["support"], k, b)
        # The witness using real incumbents 1/3 attains the k=2 infimum.
        y = np.where(x == 2, 0., 1.)
        y[:, :4] = 1/3
        for r in range(1, 4):
            for menu in combinations(range(3), r):
                arm = [0]+[4+j for j in menu]
                actual = np.mean([y[i, max(arm, key=lambda j: x[i, j])] for i in range(3)])-1/3
                self.assertAlmostEqual(actual, [0., 1/9, 0., -1/3][r])

    def test_direct_signed_gains_ties_and_weights(self):
        rng = np.random.default_rng(5)
        for m in (1, 3, 5, 6):
            n = 9
            groups = list("abbbbccde")
            x = rng.integers(-2, 4, (n, 4+m))
            y = rng.integers(0, 2, x.shape)
            data = sb._gain_table(x, y, groups)
            admitted = list(range(0, m, 2))
            result = sb.diagnose(x, y, groups, 4, {"Weak": admitted, "Strict": []})
            self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
            for row in [result, *result["historical"].values()]:
                sb._check_profile(row, 4)
                ids = row["admit"]
                for width in range(1, len(ids)+1):
                    neg = 0
                    for S in combinations(ids, width):
                        cols = [0, 1, 2, 3]+[j+4 for j in S]
                        actual = 0
                        for i, g in enumerate(groups):
                            initial = x[i, :4].argmax()
                            winner = cols[x[i, cols].argmax()]
                            wt = data["q"] // (len(set(groups))*groups.count(g))
                            actual += wt*(y[i, winner]-y[i, initial])
                        self.assertEqual(data["gain"][sum(1 << j for j in S)], actual)
                        neg += int(actual < 0)
                    z = row["widths"][str(width)]
                    self.assertEqual(neg, z["negative_exact"])
                    if width <= 4:
                        independent = primal(x, groups, ids, width)
                        lo, hi = z["bound"]["interval"]
                        self.assertTrue(lo-1.e-9 <= independent <= hi+1.e-9)
                        self.assertLessEqual(hi-lo, 1.e-7)
                        self.assertLessEqual(z["observed_lower_G"], row["G"]+1.e-12)

    def test_winner_projection_components_and_ties(self):
        # 3 is active but never wins in full. Including it would join both components.
        x = np.zeros((3, 8))
        x[:, 7] = 1
        x[0, 4:6] = 2
        x[1, 5] = 3
        x[2, 6] = 2
        out = sb.diagnose(x, np.zeros_like(x), list("abb"))
        self.assertEqual(out["graph"]["components"], [[0, 1], [2]])
        self.assertEqual(out["zero_threshold"], 2)
        self.assertEqual(out["widths"]["2"]["bound"]["interval"], [0., 0.])
        self.assertGreater(out["widths"]["1"]["bound"]["interval"][0], 0.)
        empty = sb.diagnose(np.zeros_like(x), np.ones_like(x), list("abb"))
        self.assertEqual(empty["zero_threshold"], 0)
        self.assertTrue(all(z["bound"]["interval"] == [0, 0]
                            for z in empty["widths"].values() if "bound" in z))
        self.assertEqual(empty["weak"]["count"], 4)
        self.assertEqual(empty["strict"]["count"], 0)

    def test_universal_extremizer(self):
        m, k = 5, 3
        x = np.zeros((m*m, 4+m))
        y = np.zeros_like(x)
        for i in range(m*m):
            if i//m < k:
                x[i, 4:] = 1
                y[i, 4:] = 1
                y[i, 4+i % m] = 0
            else:
                y[i, :4] = 1
            x[i, 4+i % m] = 2
        res = sb.diagnose(x, y, list(range(m*m)), 4)
        self.assertAlmostEqual(res["G"], -(1-k/m))
        for width in range(1, m+1):
            z = res["widths"][str(width)]
            self.assertEqual(z["nonnegative_through"], width <= k)
            self.assertAlmostEqual(z["minimum"], (k-width)/m)
            self.assertAlmostEqual(z["maximum"], (k-width)/m)
        self.assertAlmostEqual(res["widths"]["3"]["bound"]["interval"][1], .4)

    def test_invalid_witness(self):
        support = sb._support(sb._gain_table(fixture(), np.zeros((3, 7)), list("abc")), 7)
        obj = sb.solve(support, 2)
        for change in [lambda z: z.update(interval=[0, 0]), lambda z: z["witness"].update(a=[]),
                       lambda z: z["witness"].update(u=[0]*3),
                       lambda z: z["witness"].update(a=[[7, sb.GRID]]),
                       lambda z: z["witness"].update(a=[[1, -1]])]:
            different = deepcopy(obj)
            change(different)
            with self.assertRaises(ValueError):
                sb.verify_bound(support, 2, different)
        with self.assertRaises(ValueError):
            sb._gain_table(fixture(), np.full((3, 7), .5), list("abc"))


if __name__ == "__main__":
    unittest.main()
