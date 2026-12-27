import unittest
import numpy as np
from v4 import hidden_generation as g


class WordChoice(unittest.TestCase):
    def test_first(self):
        raw = {
            "released": [dict(ids=[[1, 2], [2, 1], [1]], text=["ab", "ba", "a"])],
            "reversed": [dict(ids=[[1, 1], [2, 1], [1, 2]], text=["aa", "ba", "ab"])],
        }
        pos, first, same = g.divergence(raw, np.arange(3))
        np.testing.assert_array_equal(pos, [[1, 2, 1]])
        np.testing.assert_array_equal(first, [[100.0, 50.0, 50.0]])
        np.testing.assert_array_equal(same, [[False, True, False]])

    def test_cluster(self):
        m = np.ones((3, 4), bool)
        base = np.ones((3, 4)) * 66.5
        x = np.arange(12).reshape(3, 4)
        stats = g.bootstrap(list("abcd"), dict(a=(base, m), b=(x, x % 2 == 0)), draws=400)
        self.assertEqual(stats["a"]["ci95"], [66.5, 66.5])
        self.assertEqual(stats["b"]["point"], 5)
        self.assertEqual(stats["b"]["per_seed"], [1, 5, 9])
        self.assertEqual(stats["b"]["n"], 6)
        self.assertEqual(stats["b"]["groups"], 2)

    def test_decision_direction(self):
        self.assertEqual(g.metric(2.0, 0.0), 100.0)
        self.assertEqual(g.metric(2.0, 2.0), 50.0)
        self.assertEqual(g.metric(-1.0, 2.0), 0.0)


if __name__ == "__main__":
    unittest.main()
