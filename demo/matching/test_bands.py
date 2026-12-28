"""Check every rank and the obstructions in small versions of the GPQA argument."""

from itertools import combinations, permutations
import unittest

import numpy as np

import bands
import check_bands as independent


class Cases(unittest.TestCase):
    def test_every_order(self):
        m = 5
        for k, gap, lead in [(1, 1, 5), (2, 2, 2), (2, 1, 3)]:
            seen = set()
            for top in combinations(range(m), k):
                need, base = bands.plan(m, top, gap, lead)
                rows = [(np.array([base]), 0, None)]
                owner = [-1]
                for j, n in enumerate(need):
                    for count in range(n):
                        options = np.zeros((2, m), int)
                        options[1] = np.full(m, count % 2)
                        options[1, j] += 1
                        rows.append((options, 0, None))
                        owner.append(j)
                cert = np.array([[0] * len(rows), [0] + [1] * (len(rows) - 1), owner])
                a = bands.inspect(rows, cert, top, gap, lead)
                recorded, r, shifts = independent.proof(rows, cert, k, gap, lead, m)
                self.assertEqual(a, r)
                self.assertEqual(recorded, top)
                self.assertGreater(shifts, 0)
                for order in permutations(range(m)):
                    if set(order[:k]) != set(top):
                        continue
                    z = bands.apply(cert, order, k, gap)
                    scores = sum(p[pos] for pos, (p, _, _) in zip(z, rows, strict=True))
                    self.assertEqual(tuple(np.argsort(-scores)), order)
                    self.assertEqual(
                        (-np.diff(scores[list(order)])).tolist(),
                        [gap] * (k - 1) + [lead] + [gap] * (m - k - 1),
                    )
                    seen.add(order)
                tamper = cert.copy()
                tamper[1, -1] = 0
                with self.assertRaises(AssertionError):
                    independent.proof(rows, tamper, k, gap, lead, m)
                with self.assertRaises(AssertionError):
                    bands.inspect(rows, tamper, top, gap, lead)
                with self.assertRaises(AssertionError):
                    independent.proof(rows, cert, k, gap, lead + 1, m)
            self.assertEqual(seen, set(permutations(range(m))))

    def test_forced_margin(self):
        p = np.array(list(permutations([0, 1, 2, 7])))
        result = independent.cap([(p, 0, None)], 4)
        self.assertEqual((result["span"], result["lead"]), (7, 5))


if __name__ == "__main__":
    unittest.main()
