"""Synthetic assignment checks without teacher prompts, models or outputs."""

import unittest
import numpy as np
from v4 import signed_advice as s


def fixture():
    pool = []
    g = {}
    for n in range(128):
        uid = str(n)
        w = n % 2
        ts = [[], []]
        ts[w] = [w, n]
        views = [[(i, j, c, n) for c in range(3)] for i, j in s.d.DISPLAYS]
        pool.append((uid, ts, views))
        allowed = np.ones((2, 2, 2), bool)
        if n < 32:
            allowed[n % 2] = False
        g[uid] = allowed
    return pool, g


class TestSigned(unittest.TestCase):
    def test_balance(self):
        pool, g = fixture()
        orders = []
        for arm in (*s.DOSES, "remove"):
            rows, info = s.controlled(pool, g, s.SEEDS[0], arm, 20)
            orders.append([(n, a, b, w) for (a, b, c, n), (w, k), _ in rows])
            for (a, b, c, n), (w, k), _ in rows:
                assert n == k and g[str(n)][a, b].all()
            if arm == "remove":
                self.assertTrue(all(r[0][2] == 2 for r in rows))
            else:
                for slot, label in s.d.DISPLAYS:
                    block = [
                        (a, b, c, w)
                        for (a, b, c, n), (w, k), _ in rows
                        if (a ^ w) == slot and (a ^ b ^ w) == label
                    ]
                    self.assertEqual(len(block), 20)
                    self.assertEqual(
                        sum(c == label for a, b, c, w in block), s.DOSES[arm] // 5
                    )
        self.assertTrue(all(o == orders[0] for o in orders))

    def test_negative(self):
        pool, g = fixture()
        for uid, ts, _ in pool:
            for a, b in s.d.DISPLAYS:
                g[uid][a, b, a ^ b ^ int(bool(ts[1]))] = False
        controls = [s.natural(pool, g, 1, a)[1] for a in s.ARMS["ms24"]]
        self.assertEqual(controls[0]["counts"]["right_exposed"], 0)
        self.assertGreater(controls[1]["counts"]["right_exposed"], 0)
        self.assertEqual(controls[3]["counts"]["right_exposed"], 0)
        self.assertNotIn("right_exposed", controls[2]["counts"])
        for k in ["targets", "groups", "displays"]:
            self.assertEqual(len({v[k] for v in controls}), 1)

    def test_infeasible(self):
        with self.assertRaises(AssertionError):
            s.match({i: [0, 1, 2] for i in range(12)}, 1, 2)


if __name__ == "__main__":
    unittest.main()
