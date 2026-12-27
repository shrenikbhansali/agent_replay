"""Evaluate the information boundary and physical orientation of probe scores."""

import unittest
import numpy as np
from v4 import blind_probe as p, report_blind as r


class TestReadout(unittest.TestCase):
    def test_inputs(self):
        a, avail = p.draw(64, range(68), [3, 4, 7, 8], 3)
        b, _ = p.draw(64, reversed(range(68)), [3, 4, 7, 8], None)
        self.assertEqual(a.shape, (64, 33))
        np.testing.assert_array_equal(a[:, 1:], b)
        self.assertTrue(np.all(a[:, 0] == 3))
        self.assertTrue(np.isin(b, avail).all())
        self.assertFalse(np.isin(b, [3, 4, 7, 8, 64]).any())

    def test_offsets(self):
        x = np.zeros((2, 2, 3, 8), float)
        x[0, 0, 0] = np.arange(8)
        x[1] = -x[0]
        ids = np.array([[1, 0], [1, 2]])
        docs = [np.array(k) for k in ([1, 2, 1], [3, 1], [0, 1, 2, 3, 4])]
        scores = r.predict(x, ids, docs, 1)
        np.testing.assert_array_equal(scores["logp"], [[0, -6], [0, 6]])
        np.testing.assert_array_equal(scores["body"], [[0, -7], [0, 7]])
        np.testing.assert_allclose(scores["normalized"], [[2 / 3, 0], [-2 / 3, 0]], atol=1e-13)
        self.assertFalse(np.any(scores["first"]))

    def test_sign_flip(self):
        ids = np.arange(8).reshape(4, 2)
        g = np.array([4, 7, 4, 4])
        clip = np.zeros(8, bool)
        v = np.ones((3, 4))
        u = v.copy()
        u[:, 1] = -1
        scores = {"logp": -v}
        allrows = r.assess(g, ids, clip, np.arange(2, 10), u, v, scores, False, False)["all"]
        self.assertEqual(allrows["scores"]["logp"]["T"], 25.0)
        self.assertEqual(allrows["scores"]["logp"]["conditional"], 1.0)
        byprompt = r.assess(g, ids, clip, np.arange(2, 10), u, v, scores, True, False)["all"]
        self.assertAlmostEqual(byprompt["scores"]["logp"]["T"], 50.0)
        same = r.assess(g, ids, clip, np.arange(2, 10), u, u, scores, False, False)["all"]
        self.assertIsNone(same["scores"]["logp"]["conditional"])

    def test_resampling(self):
        g = np.array([0, 1, 2, 2])
        x = np.array([[0.5, 1, 0, 0], [1, 1, 0, 0]]) * 100
        a = r.aggregate(x, g, True)
        b = r.aggregate(x, g, False)
        self.assertAlmostEqual(a["point"], 100 * 1.75 / 3)
        self.assertAlmostEqual(b["point"], 100 * 1.75 / 4)
        self.assertGreater(a["ci9875"][1], a["point"])
        self.assertEqual(b, r.aggregate(x, g, False))


if __name__ == "__main__":
    unittest.main()
