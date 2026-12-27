import unittest
import numpy as np
from tiebench import second_pass as sp


class SecondPass(unittest.TestCase):
    def test_only_selected_scores_enter_answer(self):
        z = np.random.default_rng(32).normal(size=(127, 2))
        plan = next(sp.partitions(len(z)))
        r = sp.panel(z, [plan])
        for k, b in enumerate(sp.BUDGETS):
            acc = []
            miss = []
            rate = []
            for indices, ids in zip(plan[0], plan[1]):
                shift = np.median((z[indices, 0] - z[indices, 1]) / 2)
                for view in (0, 1):
                    inputs = []
                    for i in ids:
                        side = (plan[2][i] + view) % 2
                        m = z[i, side] - shift * (1 - 2 * side)
                        inputs.append((abs(m), plan[3][i], i, m))
                    for j, (_, _, i, m) in enumerate(sorted(inputs)):
                        reveal = j < len(ids) * b // 100
                        ref = sp.signed(z[i].mean())
                        s = ref if reveal else sp.signed(m)
                        acc.append(s)
                        miss.append(abs(s - ref))
                        rate.append(int(reveal))
            np.testing.assert_allclose(
                r["median/distance"][k, [0, 1, 3]],
                [np.mean(acc), np.mean(miss), np.mean(rate)],
                atol=1e-12,
            )

    def test_constant_bias_corrected(self):
        z = np.array([[4, -2], [2, -4]] * 36)
        out = sp.panel(z, sp.partitions(len(z), rotations=2))
        for rule in ("mean", "median"):
            for key in sp.RANKS:
                self.assertTrue((out[rule + "/" + key][:, 1:3] == 0).all())
        self.assertEqual(out["raw/random"][0, 1], 0.5)
        self.assertEqual(out["raw/random"][0, 2], 1.0)

    def test_tied_answers_and_grouping(self):
        w = np.zeros((2, 3, 260, 2))
        out = sp.panel(w, sp.partitions(260, rotations=1))
        for k, v in out.items():
            self.assertEqual(v.shape, (5, 2, 3, 4))
            np.testing.assert_allclose(v[..., 0], 0.5)
            self.assertTrue((v[..., 1:3] == 0).all())
        with self.assertRaises(ValueError):
            next(sp.partitions(20))

    def test_relabel(self):
        z = np.random.default_rng(99).normal(size=(5, 250, 2))
        plans = list(sp.partitions(250, rotations=2))
        a = sp.panel(z, plans)
        b = sp.panel(-z[..., ::-1], [(i, j, 1 - side, t) for i, j, side, t in plans])
        for k in a:
            np.testing.assert_allclose(a[k][..., 0] + b[k][..., 0], 1)
            np.testing.assert_allclose(a[k][..., 1:], b[k][..., 1:])
