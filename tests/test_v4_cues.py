"""All 256 paired four-display patterns, both training mappings."""

import unittest
import numpy as np
from v4.cue_switch import metrics


class SeparateCues(unittest.TestCase):
    def test_full_table(self):
        t = np.arange(256)
        bits = np.stack([(t >> i) & 1 for i in range(8)]).reshape(2, 1, 1, 4, 256)
        z = np.repeat(bits, 2, axis=2)
        matched = np.ones_like(z)
        d = metrics(z, matched)
        # Read bits for first / Alpha in the supplied column order.
        a = 3 + 16 * 5
        b = 5 + 16 * 3
        self.assertEqual(d["both_switch"].sum(), 1)
        self.assertEqual(d["both_switch"][0, a], 1)
        self.assertEqual(d["both_reverse"][0, b], 1)
        self.assertEqual(d["both_exact"].sum(), 1)
        matched[0, 0, 1, 2, a] = 0
        self.assertEqual(metrics(z, matched)["both_exact"].sum(), 0)
        z[0, 0, 1, 2, a] = 1
        changed = metrics(z, matched)
        self.assertEqual(changed["both_switch"].sum(), 0)
        self.assertEqual(changed["switch"][0, a], 0.5)


if __name__ == "__main__":
    unittest.main()
