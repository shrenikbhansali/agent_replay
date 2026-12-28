import unittest
from itertools import product

import numpy as np
from v4.branch_events import count, events


class ExactEvents(unittest.TestCase):
    def test_all(self):
        # Fix the two solo answers, then sweep all four assisted grades in both orders.
        grid = np.asarray(list(product([0, 1], repeat=7)), int).T
        left = grid[0]
        y = grid[1:].reshape(2, 1, 3, -1)
        text = np.where(y == 1, "correct", "wrong")
        ok = np.array(["correct"] * len(left))
        bad = np.array(["wrong"] * len(left))
        gap, stats = events(y, text, ok, bad, left)
        self.assertTrue(np.allclose(gap.mean(), 0))
        for k, n in [
            ("positive", 2),
            ("exact", 2),
            ("copies", 2),
            ("full_copy", 2),
            ("reverse", 2),
            ("both", 32),
            ("without_solo", 8),
        ]:
            self.assertEqual(count(stats[k])["n"], n)
        other, v = events(y[::-1], text[::-1], ok, bad, left)
        np.testing.assert_array_equal(v["reverse"], stats["positive"])
        np.testing.assert_array_equal(-gap, other)
        text[0, :, 0] = "alt"
        g, v = events(y, text, ok, bad, left)
        self.assertFalse(v["exact"].any())
        self.assertTrue(v["full_copy"].any())


if __name__ == "__main__":
    unittest.main()
