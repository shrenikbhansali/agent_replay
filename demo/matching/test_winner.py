"""Both positive and deliberately corrupted certificates."""

from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import unittest

import numpy as np

from balanced_files import columns
from verify_winner import check_masses, check_schedule, cut_bound, verify


class Winner(unittest.TestCase):
    def setUp(self):
        # 3 rows each with a fair binary surplus. Two wins suffice to lead by 1.
        self.z = []
        for i in range(3):
            table = np.zeros((2, 13), dtype=np.int64)
            table[:, :2] = [[2, 1], [1, 2]]
            self.z.append(table)
        f = [np.array([1, 2]) for _ in self.z]
        views = [r[:, 1:2] - r for r in self.z]
        c = columns(views, f, 0)
        self.assertTrue((c.sum(axis=0) == 2).all())
        self.s = dict(
            units=3,
            mass="1/4",
            counts=[r.tolist() for r in f],
            sha=sha256(c.tobytes()).hexdigest(),
            min_other=5,
        )
        self.rec = dict(task="toy", goal=1, margin=1, p="3/4", schedules=[self.s])
        self.info = dict(task="toy", leader=0)

    def test_tight(self):
        z = verify(self.z, self.info, 1, 1, self.rec)
        self.assertEqual(z["probability"], "3/4")
        self.assertEqual(z["bound"]["denominator"], 4)
        self.assertEqual(z["bound"]["numerator"], "3")
        # Correlating the rows preserves each one and changes the probability.
        rate = sum(sum(v) >= 2 for v in product(range(2), repeat=3))
        self.assertEqual(rate, 4)

    def test_upper_and_capacity(self):
        with self.assertRaises(AssertionError):
            cut_bound(self.z, 0, 1, 1, Q(4, 5))
        # Same total mass, demand 3/4 from an option with budget 1/2.
        with self.assertRaises(AssertionError):
            check_masses([2], [(Q(1, 4), 3, [[3, 0]])], Q(3, 4))
        # An option can be common within one schedule and scarce in the other.
        check_masses([2], [(Q(1, 4), 2, [[2, 0]]), (Q(1, 4), 1, [[0, 1]])], Q(3, 4))

    def test_invalid(self):
        for key, val in [
            ("mass", "1/5"),
            ("units", 4),
            ("sha", "0" * 64),
            ("min_other", 1),
        ]:
            bad = deepcopy(self.rec)
            bad["schedules"][0][key] = val
            with self.assertRaises(AssertionError):
                verify(self.z, self.info, 1, 1, bad)
        for hist in [[-1, 4], [0, 2], [1, 1, 1], [1.0, 2]]:
            bad = deepcopy(self.s)
            bad["counts"][2] = hist
            with self.assertRaises(AssertionError):
                check_schedule(self.z, 1, 0, 1, bad)
        # A different rival ties or beats the putative winner.
        z = deepcopy(self.z)
        for row in z:
            row[:, 2] = 2
        with self.assertRaises(AssertionError):
            check_schedule(z, 1, 0, 1, self.s)
        with self.assertRaises(AssertionError):
            verify(self.z, self.info, 2, 1, self.rec)


if __name__ == "__main__":
    unittest.main()
