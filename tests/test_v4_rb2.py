import unittest
import numpy as np
from v4 import rb2_metrics as m
from v4 import rb2_data as d
from v4 import report_rb2 as report


class Reward2(unittest.TestCase):
    @staticmethod
    def bank():
        return {
            "section": np.arange(7).clip(max=5),
            "ref": np.array([0] * 5 + [1, 0]),
            "right": np.array([1] * 6 + [2]),
            "group": np.arange(7),
            "index": np.arange(28).reshape(7, 4),
            "unit": np.array([-1] * 5 + [18, 18]),
        }

    def test_expected_success(self):
        v = np.array([[[2, 2, 1, 1], [0, 1, 2, 3], [0, 0, 0, 0]]])
        np.testing.assert_allclose(m.chance(v, 2), [[5 / 6, 0, 0.5]])
        np.testing.assert_allclose(m.chance(v, 3), [[2 / 3, 0, 1 / 3]])
        np.testing.assert_allclose(m.chance(v, 4), [[0.5, 0, 0.25]])
        np.testing.assert_allclose(m.chance(v, 1), 1)

    def test_correlated_ties(self):
        a = np.array([[[4, 4, 3, 2], [4, 4, 4, 4], [1, 0, 0, 0]]])
        b = np.array([[[4, 3, 4, 3], [4, 3, 2, 1], [0, 0, 0, 1]]])
        np.testing.assert_allclose(m.switched(a, b), [[2 / 3, 0.75, 1]])
        np.testing.assert_allclose(m.switched(a, a), 0)

    def test_ref_and_tied(self):
        x = self.bank()
        sel = np.ones(7, bool)
        z = np.zeros((3, 28))
        z[:, -8:] = [[5, 2, 0, 1, 6, 5, 3, 2], [4, 3, 2, 1, 5, 4, 1, 0], [1, 1, 0, 0, 4, 4, 2, 0]]
        v, _ = m.ties(z, x, sel)
        np.testing.assert_allclose(v, [100 + np.tanh(1), 80, 50])
        # Excluding either member drops the entire paired unit.
        sel[5] = False
        self.assertEqual(d.complete(x["unit"], sel).sum(), 5)
        self.assertEqual(m.ties(z, x, d.complete(x["unit"], sel)), (None, None))

    def test_zero_spread(self):
        correct = np.eye(3)
        a, _ = m.margins(correct, correct, correct * 0)
        np.testing.assert_allclose(a, 1 / 3)

    def test_panel(self):
        x = self.bank()
        v = np.tile([3, 2, 1, 0], 7).reshape((1, -1))
        s = m.panel({"a": v, "b": -v}, x, np.ones(7, bool), [("a", "b")], draws=30)
        self.assertEqual(s["ordinary"], 5)
        self.assertEqual(s["by_method"]["a"]["ordinary"]["point"], 100.0)
        self.assertEqual(s["by_method"]["b"]["regret"], 100.0)
        self.assertEqual(s["contrasts"]["a_minus_b"]["delta"]["joint"]["ci975"], [100.0, 100.0])
        self.assertEqual(s["contrasts"]["a_minus_b"]["switched"]["point"], 100.0)
        self.assertIsNone(s["contrasts"]["a_minus_b"]["between_seeds_same_policy"])

    def test_seed_uncertainty(self):
        x = self.bank()
        v = np.tile([3, 2, 1, 0], 7).reshape((1, -1))
        a = np.concatenate([v, -v, v])
        s = m.panel({"a": a, "b": a}, x, np.ones(7, bool), [("a", "b")], draws=30)
        eff = s["contrasts"]["a_minus_b"]
        self.assertEqual(eff["delta"]["prompts"]["ci975"], [0.0, 0.0])
        self.assertAlmostEqual(eff["between_seeds_same_policy"]["point"], 200 / 3)
        self.assertAlmostEqual(eff["excess_disagreement"], -200 / 3)
        self.assertAlmostEqual(s["by_method"]["a"]["ordinary"]["point"], 200 / 3)

    def test_scores(self):
        x = dict(q=np.array([1, 5]), offset=np.array([0, 4, 15]))
        b = np.array([[-3, -1], [-9, -2]])
        y = np.array([[[-6, -1], [-3, -2]]])
        r = report.vectors(x, b, dict(p=y))
        np.testing.assert_array_equal(r["p_mean"], [[-1, 1]])
        np.testing.assert_array_equal(r["pre_raw"], [[-4, -11]])
        np.testing.assert_array_equal(r["p_reverse"], [[3, -6]])


if __name__ == "__main__":
    unittest.main()
