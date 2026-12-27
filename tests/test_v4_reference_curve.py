import unittest
import numpy as np
from v4 import reference_curve as rc


class Reference(unittest.TestCase):
    def test_endpoints(self):
        pos = np.array([[11, 3, 7, -2, 5]])
        neg = np.array([[9, 8, 7, 2, 6]])
        ref = np.array([10, 3, 7, 0, 7])
        v = rc.curve(pos, neg, ref)
        self.assertEqual(v["net"][0], -20.0)
        self.assertEqual(v["net"][100], -10.0)
        self.assertEqual(v["toward"][100], 20.0)
        self.assertEqual(v["away"][100], 30.0)
        self.assertEqual(v["affected"][100], 50.0)

    def test_reversibility(self):
        rng = np.random.default_rng(3)
        a = rng.integers(-20, 21, (3, 100))
        b = rng.integers(-20, 21, (3, 100))
        r = rng.integers(-20, 21, 100)
        x = rc.curve(a, b, r)
        y = rc.curve(b, a, r)
        np.testing.assert_allclose(x["net"], -np.array(y["net"]))
        np.testing.assert_allclose(x["toward"], y["away"])

    def test_normalization(self):
        a = np.array([[-20, -60], [-30, -45], [-39, -22]])
        n = np.array([[10, 30], [15, 15], [6, 2]])
        sign = np.array([1, -1, 1])
        y, w = rc.margins(a, n, sign, True)
        np.testing.assert_allclose(y / w * 100000, [0, -1, 4.5])


if __name__ == "__main__":
    unittest.main()
