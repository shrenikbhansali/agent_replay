import unittest
import numpy as np
from v4 import report_terminal as rep
from v4 import uf_terminal as term


class Ending(unittest.TestCase):
    def test_assignment(self):
        data = dict(
            tokens=np.array([0, 1, 0, 0, 1, 1, 0, 1, 1, 0]),
            natural=np.arange(10).reshape(-1, 2),
            offset=np.arange(11),
            clip=np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 0], bool),
        )
        tie = np.array([0, 1, 1, 1, 1], bool)
        flag, info = term.split(data, tie, 1)
        np.testing.assert_array_equal(flag, [False, False, False, True, True])
        self.assertEqual(info["delta"], 0)
        self.assertEqual((info["n_E"], info["n_C"]), (2, 2))
        pos = np.ones(5)
        neg = 1 - 2 * tie
        np.testing.assert_array_equal(term.apply(pos, neg, tie, flag, 1), [1, -1, -1, 1, 1])
        np.testing.assert_array_equal(term.apply(pos, neg, tie, flag, -1), [1, 1, 1, -1, -1])

    def test_components(self):
        values = np.array([10, 15, 6, 0]).reshape(4, 1, 1)
        x = rep.decompose(values)
        self.assertEqual(float(x["end"][0, 0]), 9.5)
        self.assertEqual(float(x["other"][0, 0]), 0.5)
        self.assertEqual(float(x["interaction"][0, 0]), -11.0)
        z = rep.paired(np.tile(values, (1, 3, 3)), ["a", "b", "b"], draws=170)
        self.assertEqual(z["groups"], 2)
        np.testing.assert_allclose(z["effects"]["end"]["ci9875"], [9.5, 9.5])

    def test_common(self):
        rows = [[[1, 2]], [[1, 1]], [[1]], [[1, 1, 2]]]
        weights = dict(original_idf=np.ones(3), original_w=np.arange(3))
        np.testing.assert_allclose(rep.lexical(rows, weights, True), np.ones((4, 1)))
        self.assertGreater(rep.lexical(rows, weights, False)[0, 0], 1)


if __name__ == "__main__":
    unittest.main()
