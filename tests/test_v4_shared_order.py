"""Brute force all binary assisted outcomes, labels and screening flags."""

import unittest
from itertools import product

import numpy as np
from v4.cross_metrics import Writer, joint
from v4.shared_order import compare, prefer


class SharedPresentation(unittest.TestCase):
    def test_ceiling_and_conditional_policy(self):
        cases = np.array(list(product((0, 1), repeat=10)), int)
        a, b, p, q, f0, f1, l0, l1, f, l = cases.T
        z = np.zeros((1, len(a)), int)
        writer = lambda solo, u, v: Writer(solo[None], np.array([[u, v]]), np.array([[z[0], z[0]]]), z)
        arms = dict(first=writer(f, f0, f1), last=writer(l, l0, l1))
        d = joint(list(arms.values()), [a, b], [p, q])
        for pair in [("o37", "phi14"), ("gemma412", "o37")]:
            result = compare(pair, [p, q], [a, b], arms, d)
            for i, row in enumerate(cases):
                x, y, check0, check1, ff, fl, lf, ll, _, _ = row
                top = int(check1 > check0) if check0 != check1 else int(pair[1] == "phi14")
                observed = [(ff, fl), (lf, ll)]
                options = {
                    (u, v): (observed[0][u] + observed[1][v]) / 2 for u, v in product((0, 1), repeat=2)
                }
                upper = max(options[0, 0], options[1, 1])
                self.assertEqual(result["common"][0, i], upper)
                self.assertEqual(result["personal"][0, i], max(options.values()))
                self.assertEqual(result["policy"][0, i], options[top, 1 - top])
                self.assertEqual(result["direct"][0, i], (x, y)[top])
                self.assertEqual(
                    result["check_only"][0, i],
                    options[top, 1 - top] if check0 != check1 else np.mean(list(options.values())),
                )
                for w in (0, 0.33, 1):
                    self.assertLessEqual(w * options[0, 0] + (1 - w) * options[1, 1], upper + 1.0e-12)

    def test_no_unenrolled_pair(self):
        with self.assertRaises(KeyError):
            prefer(("invented", "other"), [[1], [0]])


if __name__ == "__main__":
    unittest.main()
