"""Use the staged ICE CPU runtime. Synthetic fixtures, no generation or data access."""

import unittest
import numpy as np
from v4 import late_local as local, late_report as report
from v4 import split_report as pilot, split_fit as fit


class Tests(unittest.TestCase):
    def test_census(self):
        seq = [
            [4] * 10 + [2, 3],
            [4] * 10 + [1, 3],
            [9] + [4] * 11,
            [8] + [4] * 11,
            [4] * 10 + [8, 3],
        ]
        item = {
            "x": ["a", "b", "c", "d", "e"],
            "good": [1, 1, 1, 1, 0],
            "picks": [0],
            "lists": [[0, 1, 2, 3]],
        }
        z, arr = local.bank.choices(item, [seq, seq])
        self.assertIn("matched_failed_at_j", z)
        self.assertIn("abcd_logged", z)
        self.assertEqual(len(arr), 2)
        self.assertEqual(arr[0][2], (10, 10))

    def test_locations(self):
        opts = {
            0: [1, 5, 5, 4, 0],
            1: [1, 5, 6, 0],
            2: [1, 8, 4, 0],
            3: [1, 5, 5, 4, 7, 0],
        }
        self.assertEqual(fit.data.marks(opts, 0), [1, 2, 4])
        self.assertEqual(fit.data.marks(opts, 2), [1])
        self.assertEqual(fit.data.marks({0: opts[0]}, 0), [])

    def test_counterfactual(self):
        z = np.zeros((2, 4, 2, 2))
        z[:, 1, 1, :] = 3
        z[:, 1, 0, :] = 0.6
        z[:, 3, 1, :] = 0.4
        z[:, 3, 0, :] = 0.1
        a = report.metrics(z)
        self.assertAlmostEqual(a["loss_interaction"][0], 2.1)
        self.assertAlmostEqual(
            report.metrics(z[:, [1, 0, 3, 2]])["loss_interaction"][0], 2.1
        )
        self.assertAlmostEqual(
            report.metrics(z[:, [2, 3, 0, 1]])["loss_interaction"][0], -2.1
        )
        self.assertAlmostEqual(a["loss_current_open_signed"][0], 3.0)

    def test_gradients(self):
        fit.exercise()

    def test_direction(self):
        a = np.ones((3, 139, 2))
        a[:, :, 1] = 0
        x = pilot.contrasts(dict(logged=a, rest=a, split=1 - a, full=1 - a))
        self.assertTrue(x["strong"])
        self.assertAlmostEqual(x["contrasts"]["D"]["pp"], 200)
        y = pilot.contrasts(dict(logged=a, rest=1 - a, split=a, full=1 - a))
        self.assertTrue(y["reverse"])
        self.assertFalse(y["strong"])


if __name__ == "__main__":
    unittest.main()
