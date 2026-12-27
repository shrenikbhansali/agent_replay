"""Check cross-history reversals against direct per-problem logical conditions."""

import unittest
from types import SimpleNamespace
import numpy as np

from v4.overrides import partition, redraw


class TestOverrides(unittest.TestCase):
    def test_truth_table(self):
        raw = np.arange(256)
        x, y, a, b, p, q, u, v = ((raw >> j) & 1 for j in range(8))
        first = dict(unaided=a[None], orig=np.stack((p, q))[None])
        last = dict(unaided=b[None], orig=np.stack((u, v))[None])
        stats = partition(x, y, first, last, first, "orig")
        for i in raw:
            wf, wl = int(y[i]), int(x[i])
            eligible = bool(x[i] != y[i] and a[i] and b[i])
            yr = ((p[i], q[i]), (u[i], v[i]))
            plus = eligible and yr[0][wf] and not yr[0][wl] and yr[1][wl] and not yr[1][wf]
            minus = eligible and yr[1][wf] and not yr[1][wl] and yr[0][wl] and not yr[0][wf]
            self.assertEqual(stats[0]["joint_reversal"][0, i], int(plus))
            self.assertEqual(stats[1]["opposite_reversal"][0, i], int(minus))
            self.assertEqual(stats[1]["both_solo"][0, i], int(eligible))
        self.assertEqual(stats[0]["joint_reversal"].sum(), 2)
        self.assertEqual(stats[1]["opposite_reversal"].sum(), 2)

    def test_no_inflation_by_copy_or_new_ability(self):
        x = np.array([1, 1, 0, 1])
        y = np.array([0, 0, 1, 1])
        u = np.ones((1, 4), int)
        views = np.stack((x, y))[None]
        a = dict(unaided=u, orig=views, orig_exact=1 - views)
        b = dict(unaided=np.array([[1, 0, 1, 1]]), orig=views[:, ::-1], orig_exact=np.zeros_like(views))
        stats = partition(x, y, a, b, a, "orig")
        self.assertEqual(stats[0]["directional"].sum(), 3)
        self.assertEqual(stats[0]["joint_reversal"].sum(), 2)
        self.assertEqual(stats[0]["joint_exact"].sum(), 0)
        self.assertEqual(stats[1]["other"].sum(), 1)
        self.assertEqual(stats[1]["net"].sum(), 2)

    def test_redraw_loses_and_gains(self):
        p = SimpleNamespace(
            ok=dict(phi14=np.array([1, 1, 0]), gr8=np.array([0, 1, 0])),
            proposals=dict(phi14=["12"] * 3, gr8=["3"] * 3),
        )
        u = np.ones((1, 3), int)
        old = np.array([[[1, 1, 0], [1, 1, 0]]])
        new = np.array([[[0, 0, 0], [1, 1, 1]]])
        a = dict(unaided=u, orig=old)
        b = dict(unaided=u, orig=new, orig_exact=1 - new, orig_num=1 - new)
        d = redraw(p, a, b)
        self.assertEqual(d["lost_wrong_number"].sum(), 0.5)
        self.assertEqual(d["lost"].sum(), 1)
        self.assertEqual(d["solo_11"].sum(), -0.5)


if __name__ == "__main__":
    unittest.main()
