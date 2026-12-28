import unittest
import numpy as np
from v4 import single_stats as s


class SingleStats(unittest.TestCase):
    def test_effect_with_opposite_solver_strength(self):
        ok = np.array([[1, 0, 1, 0] * 4, [0, 1, 0, 0] * 4])
        clusters = np.repeat([0, 1, 2, 3], 4)
        f = np.repeat(ok[None], 3, axis=0)
        back = f[:, ::-1]
        z = np.ones_like(f)
        arms = dict(F=f, L=back, SF=z, SL=z, Lottery=z)
        out = s.outcomes(arms, ok, ok, clusters, draws=120)
        self.assertEqual(out["contrasts"]["raw"]["effect"]["point"], 100.0)
        self.assertEqual(out["contrasts"]["raw"]["worst"]["point"], 25.0)
        self.assertEqual(out["contrasts"]["soft"]["worst"]["point"], 100.0)
        self.assertEqual(out["baselines"]["visible1"]["point"], 75.0)
        self.assertTrue(s.decisions(out)["soft"]["practical"])
        self.assertFalse(s.decisions(out)["soft"]["beats_lottery"])

    def test_bad_cure(self):
        ok = np.array([[0, 1, 1] * 4, [1, 0, 0] * 4])
        f = ok[None]
        back = f[:, ::-1]
        z = np.zeros_like(f)
        out = s.outcomes(dict(F=f, L=back, SF=z, SL=z), ok, ok, np.arange(12), draws=200)
        gains = out["contrasts"]["soft"]["changes_vs_raw"]
        self.assertAlmostEqual(gains["worst"]["point"], -100 / 3)
        self.assertAlmostEqual(gains["majority"]["point"], 50.0)
        self.assertFalse(s.decisions(out)["soft"]["practical"])

    def test_bootstrap_chooses_order_within_draw(self):
        ok = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
        v = s.outcomes(
            dict(F=ok[None], L=ok[None], SF=ok[None], SL=ok[None]),
            ok,
            ok,
            np.arange(4),
            draws=100,
        )
        x = v["contrasts"]["raw"]
        self.assertEqual(x["worst"]["point"], 50.0)
        self.assertLess(x["worst"]["ci95"][0], 50.0)
        self.assertEqual(x["mean"]["ci95"], [50.0, 50.0])


if __name__ == "__main__":
    unittest.main()
