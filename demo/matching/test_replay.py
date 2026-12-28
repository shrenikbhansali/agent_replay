"""Strict-order transfer from frozen assignments."""

from itertools import permutations
import unittest
import numpy as np
import replay


class Replay(unittest.TestCase):
    def test_winner_must_beat_all_and_ties_do_not_win(self):
        rows = [[3, 0, 4], [4, 2, 4], [5, 2, 2], [6, 5, 4]]
        y = replay.describe(rows, [[0, 1, 2]] * len(rows), 1)
        self.assertEqual((y["winners"], y["winner_tied"], y["orders"]), (2, 1, 1))
        self.assertEqual(y["distribution"]["lead"]["low"], -1)
        self.assertEqual(y["pair_counts"], dict(recovered=7, tied=2, inverted=3))

    def test_complete_block(self):
        h = np.array(list(permutations(range(4))))
        p = 4 - np.argsort(h, axis=1)
        y = replay.compare(p, h, [4, 3, 2, 1], 2)
        self.assertEqual(y["test"]["orders"], 24)
        self.assertEqual(y["test"]["margin"]["lead"], 0)
        self.assertEqual(y["released"]["winners"], 6)
        self.assertEqual(y["released"]["orders"], 1)
        self.assertEqual(
            [d["released"]["winners"] for d in y["by_winner"]], [6, 0, 0, 0]
        )
        h[-1] = h[0]
        with self.assertRaises(AssertionError):
            replay.compare(p, h, [4, 3, 2, 1], 1)

    def test_tied_pair_signs(self):
        a = np.array([1, -1, 0, -1]).reshape(1, 1, 2, 2, 1)
        x = replay.repeatability(a, a + 1)[0]
        self.assertEqual(x["signs"], 3)
        self.assertEqual(x["reversed"], 0)
        self.assertEqual(x["ties_after"], 2)
        self.assertEqual(x["ties_before"], 1)
        self.assertEqual(x["distribution_before_after"][1][2], 1)
