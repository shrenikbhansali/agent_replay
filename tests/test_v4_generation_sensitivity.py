import unittest
import numpy as np
from v4 import generation_sensitivity as s
from v4 import uf_stop as u


class Excerpts(unittest.TestCase):
    def test_same(self):
        self.assertEqual(s.excerpt([1, 2], [1, 2, 3]), ([1, 2], [1, 2]))
        self.assertEqual(s.excerpt([1, 2], [1, 2, 3], 1, True), ([], []))
        self.assertEqual(s.excerpt([1, 2, 3], [1, 4, 5], 1, True), ([2], [4]))
        self.assertEqual(s.excerpt([1, 2, 3], [1, 4, 5], 2), ([1, 2], [1, 4]))
        self.assertEqual(s.score_pair([], [], None, None), 50.0)
        self.assertEqual(s.score_pair([2], [1], np.ones(3), np.arange(3)), 100.0)
        self.assertEqual(s.score_pair([1], [2], np.ones(3), np.arange(3)), 0.0)

    def test_repetition(self):
        self.assertEqual(s.repeated([1, 2, 1, 2], 2), 100 / 3)
        self.assertEqual(s.repeated([1, 1, 1], 2), 50.0)
        self.assertEqual(s.repeated([1, 1, 1], 4), 0.0)

    def test_marker(self):
        docs = [[1], [2], [1], [0], [0], [2], [0], [0]]
        z = u.classify(docs, 0)
        np.testing.assert_array_equal(z, np.arange(4))
        size = np.array([[1, 1]] * 4)
        uncapped = size + np.array([[1, 2], [1, 0], [0, 1], [0, 0]])
        counts = u.counts(z, size, uncapped)
        self.assertEqual(counts["delta"], 0)
        self.assertEqual(counts["different"], 2)
        self.assertEqual(counts["cells"]["neither"]["observed"]["raw"], 0)
        self.assertEqual(counts["cells"]["neither"]["uncapped"]["raw"], -1)


if __name__ == "__main__":
    unittest.main()
