import itertools
import unittest
import numpy as np
from tiebench import display as d


class Display(unittest.TestCase):
    def test_all_margins(self):
        w = np.asarray(list(itertools.product(range(-2, 3), repeat=4)))
        x, y = w[:, :2], w[:, 2:]
        for eps in (0, 0.25, 1):
            good, bad = d.ranges(x, y, eps)
            for a in np.arange(-4, 4.25, 0.25):
                z = w + np.array([-a, a, a, -a])
                self.assertTrue(np.array_equal(d.off.contains(*good, a), (z >= -eps).all(1)))
                self.assertTrue(np.array_equal(d.off.contains(*bad, a), (z <= eps).all(1)))

    def test_vs_enumeration(self):
        rng = np.random.default_rng(707)
        for n in (0, 1, 4, 6, 13, 123):
            w = rng.integers(-6, 7, size=(n, 4))
            for eps in (0, 0.25, 1, 3):
                z = d.between(w[:, :2], w[:, 2:], eps)
                pairs, four = [], []
                for a in np.arange(-9, 9.25, 0.25):
                    v = w + np.array([-a, a, a, -a])
                    four.append((v >= -eps).all(1) | (v <= eps).all(1))
                    pairs.append(
                        np.r_[
                            ((v[:, ::2] >= -eps).all(1) | (v[:, ::2] <= eps).all(1)),
                            ((v[:, 1::2] >= -eps).all(1) | (v[:, 1::2] <= eps).all(1)),
                        ]
                    )
                for k, f in (("both", np.array(pairs)), ("four", np.array(four))):
                    r = z[k]
                    ok = f[:, f[len(f) // 2]].all(1)
                    self.assertEqual(r["minimum"], (~f).sum(1).min())
                    self.assertEqual(r["protected"], (~f[ok]).sum(1).min())
                    if k == "four":
                        self.assertEqual(r["impossible"], int((~f.any(0)).sum()))

    def test_disjoint_at_positive_eps(self):
        x = np.array([[0.0, 2.0]])
        y = np.array([[-2.0, 0.0]])
        a, b = d.ranges(x, y, 1)
        self.assertEqual((a[0].item(), a[1].item()), (1.0, 1.0))
        self.assertEqual((b[0].item(), b[1].item()), (-1.0, -1.0))
        z = d.all_four(x, y, 1)
        self.assertEqual((z["before"], z["minimum"]), (1, 0))

    def test_both_signs_and_ties(self):
        x = np.asarray([[[3, 2], [2, -2], [-5, -1]], [[4, 1], [1, 0], [-4, 2]]])
        z = d.stability(x, -x)
        self.assertEqual(z["first"]["opposite"], 3)
        self.assertEqual(z["second"]["opposite"], 1)
        self.assertEqual(z["average"]["opposite"], 2)
        self.assertEqual(d.between(x[0], -x[0])["average"]["minimum"], 2)
