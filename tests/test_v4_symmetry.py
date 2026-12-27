from itertools import product
import unittest
import numpy as np

from tiebench import symmetry as m


class Replication(unittest.TestCase):
    def test_identity(self):
        rng = np.random.default_rng(8259)
        for k in range(3):
            a, b = rng.normal(size=(2, 3, *([2] * k), 11))
            d = m.contrast(a, b, np.arange(11), 100)
            z = d["statistics"]
            self.assertEqual(len(z), 2 * (2**k))
            self.assertAlmostEqual(z["total"]["effect"], sum(z[p]["effect"] for p in m.split(a - b)))
            est = [float(((a[i] - b[i]) * (a[j] - b[j])).mean()) for i, j in ((0, 1), (0, 2), (1, 2))]
            np.testing.assert_allclose(est, z["total"]["pairs"])
            self.assertEqual(len(d["fixed"]["total"]), 2)
            self.assertEqual(d, m.contrast(a, b, np.arange(11), 100))

    def test_noise_cancels(self):
        effects = []
        for a, b, c in product((-1, 1), repeat=3):
            left = 0.4 + np.array([a, b, c])[:, None]
            z = m.contrast(left, left * 0, [2], 0)["statistics"]
            effects.append(z["total"]["effect"])
        self.assertLess(min(effects), 0)
        self.assertAlmostEqual(np.mean(effects), 0.16)

    def test_reversal(self):
        # Half the questions solve consistently. The others completely reverse.
        x = np.array([[[1, 1], [0, 1]]] * 3)
        r = m.contrast(x, x[:, ::-1], ["a", "b"], 25)
        self.assertEqual(r["statistics"]["order"]["effect"], 0.5)
        self.assertEqual(r["statistics"]["constant"]["effect"], 0)
        self.assertEqual(r["statistics"]["reverse_order"]["effect"], 0)
        self.assertEqual(r["statistics"]["order"]["means_product"], 0.25)
        np.testing.assert_array_equal(m.orient(x, [1, 0]), x[:, ::-1])

    def test_pure_interaction(self):
        x = np.asarray([[[[1], [0]], [[0], [1]]]] * 3)
        r = m.contrast(x, 1 - x, ["one"], 20)
        self.assertEqual(r["statistics"]["joint"]["effect"], 1)
        self.assertEqual(r["statistics"]["order"]["effect"], 0)
        self.assertEqual(r["statistics"]["format"]["effect"], 0)
        self.assertEqual(r["statistics"]["reverse_both"]["effect"], 1)
        self.assertEqual(r["statistics"]["reverse_format"]["effect"], 0)
        self.assertEqual(r["fixed"]["total"], [1, 1])

    def test_not_symmetry(self):
        x = np.array([[[0, 1], [1, 1]]] * 3)
        y = x.copy()
        z = m.contrast(x, y, [0, 0], 50)
        self.assertEqual(z["statistics"]["total"]["effect"], 0)
        self.assertEqual(z["statistics"]["reverse_order"]["effect"], 0.5)

    def test_fail(self):
        with self.assertRaises(ValueError):
            m.cross(np.ones((1, 12)))
        with self.assertRaises(AssertionError):
            m.contrast(np.ones((2, 3)), np.ones((2, 2)), [1, 2])
