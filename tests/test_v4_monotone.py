import unittest
from collections import defaultdict
import numpy as np
from v4.monotone import path_metrics
from v4.public_census import identity, upgrade, repetition, same_pairs, exposure
from v4.gs_intervene import order


class TestRepair(unittest.TestCase):
    def test_sharp_control(self):
        rng = np.random.default_rng(8552)
        n = 2000
        k = 5
        old = rng.integers(0, 2, (n, k))
        new = old.copy()
        new[:, 0] = 1
        p = rng.random((3, n, k))
        z = p.copy()
        z[:, :, 0] = rng.random((3, n))
        stats = path_metrics(p.argmax(-1), z.argmax(-1), old, new, slice(None), p, z)
        self.assertFalse(stats["01_loss"].any())
        self.assertTrue(stats["01_win"].any())

    def test_unaffected_switch(self):
        p = np.array([[[0.1, 0.7, 0.2]]])
        z = np.array([[[0.15, 0.1, 0.75]]])
        old = np.array([[0, 1, 0]])
        new = np.array([[1, 1, 0]])
        stat = path_metrics(p.argmax(-1), z.argmax(-1), old, new, 0, p, z)
        self.assertEqual(stat["01_loss"].tolist(), [1.0])
        self.assertEqual(stat["strict_loss"].tolist(), [1.0])
        self.assertEqual(stat["net"].tolist(), [-1.0])

    def test_hash_choice(self):
        a = ["A", "B", "C", "D", "E"]
        b = list(reversed(a))
        x = upgrade(dict(candidates=a, source=[2, 11]), [1, 3])
        y = upgrade(dict(candidates=b, source=[2, 11]), [1, 3])
        self.assertEqual(a[x["old"]], b[y["old"]])
        self.assertEqual(a[x["new"]], b[y["new"]])
        for pos in ("first", "last"):
            u, v = order(x, "old", pos)
            w, z = order(x, "new", pos)
            self.assertEqual(len(z), len(v) + 1)
            self.assertEqual([i for i in u if i not in w], [x["old"]])

    def test_repetition(self):
        t = {k: defaultdict(lambda: [0, 0, 0, 0]) for k in ("same_list", "problem_pair")}
        for i in range(2):
            names = [identity(x) for x in ("A", "B", "C")]
            if i:
                names[0], names[1] = names[1], names[0]
            repetition(t, "one", names, [0, 1], 0)
        s = same_pairs(t["same_list"])
        self.assertEqual(s["in_both_orders"], 1)
        self.assertEqual(s["pair_difference_pp"], 100)
        log = exposure(
            [("a", 1, 0.5, 0.5, 1, 1, 1), ("a", 1, 0.5, 0.5, 1, 1, 1), ("b", 0, 0.5, -0.5, -1, -1, 0)]
        )
        self.assertEqual(log["stem"]["earliest"], 50.0)
        self.assertAlmostEqual(log["row"]["earliest"], 100 * 2 / 3)
