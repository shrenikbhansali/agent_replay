import unittest
import numpy as np
from tiebench import neutral as n
from v4 import counterfactual_score as cs


class SingleTest(unittest.TestCase):
    def test_correction_symmetry(self):
        h = np.array([1.0, -2.0, 0.6])
        x = np.array([[1, 2], [0, 2], [1, 0]])
        d = n.offset(h, x)
        np.testing.assert_allclose(d, -n.offset(h, x[:, ::-1]))
        np.testing.assert_allclose(d, n.offset(h + 10, x))
        shifted = n.shift(np.array([2.0, 1.0, 3.0]), d, "released")
        np.testing.assert_allclose(n.shift(shifted, d, "reversed"), [2, 1, 3])

    def test_level(self):
        base = np.array([[0.0, -1, 2.0]])
        candidate = np.array([[1.0, -1, -2]])
        m = n.statistics(base, candidate, np.array([-1, 1, 1]))
        np.testing.assert_allclose(m["disagree"], [[50.0, 0.0, 100.0]])
        self.assertEqual(m["divergence"][0, 1], 0)
        np.testing.assert_equal(m["favor"], [[-50, 0, -100]])

    def test_exact_midpoint(self):
        soft = np.array([[0.7, 0.1, -0.3, -0.6]])
        coef = np.array([-1, 1, 1, -1])
        paired = n.paired(soft, soft + coef, soft - coef, coef)
        self.assertAlmostEqual(np.mean(paired["distance"]), 0)
        self.assertAlmostEqual(np.mean(paired["disagree"]), 0)

    def test_small_perfect(self):
        rows = [
            dict(group=1, models=["a", "b"], vote=0, mention=False),
            dict(group=2, models=["b", "a"], vote=1, mention=False),
        ]
        truth = np.array([[0.1, -0.1]])
        expected = np.array([1, -1])
        z = dict(released=truth + expected, reversed=truth - expected, tie_aware=truth)
        f = {
            k: expected * i
            for k, i in zip(("linear", "zero", "graph", "exposure", "degree"), [1, 0, 1, 1, 1])
        }
        result = cs.analyze(rows, z, np.array([False, False]), ["a", "b"], f, draws=30)
        self.assertAlmostEqual(result["level"]["released"]["linear"]["distance"]["point"], 0.0)
        self.assertEqual(result["policies"]["zero"]["disagree"]["point"], 100)
        self.assertEqual(result["policies"]["linear"]["disagree"]["point"], 0)


if __name__ == "__main__":
    unittest.main()
