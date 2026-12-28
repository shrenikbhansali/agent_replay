import unittest
from itertools import permutations
import numpy as np
from v4 import fourway_design as d, fourway_stats as st


class Fourway(unittest.TestCase):
    def setUp(self):
        self.items = [
            (str(j), v, v, s)
            for j, (v, s) in enumerate([(4, "a"), (3, "b"), (3, "c"), (2, "d")])
        ]
        self.roles = dict(mean=("0", "2"), overall=("0", "1"))
        self.a = d.identify(self.items, self.roles)
        self.r = np.asarray([self.a.roles] * 3)
        self.s = {k: np.zeros((3, 4, 2)) for k in ("base", "mean", "overall")}
        self.s["mean"][:, :, 0] = np.array([3, -2, -10, 0.0])
        self.s["overall"][:, :, 0] = np.array([4, -5, -1, 0.0])
        self.v = np.asarray([self.a.grades] * 3)
        self.l = np.asarray([[1, 10, 4, 7]] * 3)
        self.g = np.arange(3)

    def test_join(self):
        self.assertTrue(self.a.split and self.a.double)
        r = d.identify(self.items, dict(self.roles, overall=("0", "3")))
        self.assertTrue(r.split)
        self.assertFalse(r.double)
        self.assertIsNone(d.identify(self.items, dict(self.roles, mean=("0", "0"))))
        self.assertIsNone(d.identify(self.items, dict(self.roles, mean=("2", "3"))))
        self.assertIsNone(d.identify(self.items, dict(self.roles, mean=("0", "other"))))
        self.assertIsNone(d.identify([self.items[0]] + self.items[:3], self.roles))
        items = list(self.items)
        items[1] = ("1", 4, 4, "s")
        self.assertIsNone(d.identify(items, dict(self.roles, mean=("1", "2"))))

    def test_design(self):
        pool = {k: self.a for k in "abcd"}
        e = d.enroll(pool, 1, 2)
        self.assertEqual(np.sum(list(e.values()), axis=0).tolist(), [1, 2, 4])
        e = d.shifts(dict(a=3, b=3, c=1, d=5), {k: k for k in pool})
        self.assertEqual(e, dict(a="b", b="a"))
        self.assertEqual(d.shifts(dict(a=3, b=3), dict(a="k", b="k")), {})
        m, n = d.predict(pool, ["c"], dict(a="x", b="y", c="x", d="x"))
        self.assertEqual(n, 1)
        self.assertEqual(m["c"].argmax(1).tolist(), [2, 1])
        self.assertEqual(m["c"][:, 0].tolist(), [-1, -1])

    def test_ties(self):
        w, l = self.r[:, 0, :].T
        vals = np.zeros((3, 4))
        self.assertTrue(np.allclose(st.pair(vals, w, l)["both"], 1 / 12))
        ok = np.ones_like(vals, bool)
        ok[:, 1] = False
        self.assertTrue(np.allclose(st.pair(vals, w, l, ok)["both"], 1 / 6))
        self.assertTrue(np.allclose(st.rank(vals, w), [0.25] * 4))
        self.assertTrue(np.allclose(st.single(vals, ok, l), 1 / 3))

    def test_independent_permutations(self):
        z = np.random.default_rng(44).integers(0, 4, (45, 4))
        w = np.zeros(len(z), int)
        got = st.pair(z, w, w + 2)
        for j, x in enumerate(z):
            p = list(permutations(range(4), 2))
            q = [x[i] - x[h] for i, h in p]
            best = [k for k, v in zip(p, q) if v == max(q)]
            self.assertAlmostEqual(got["both"][j], ((0, 2) in best) / len(best))
            self.assertAlmostEqual(
                got["winner"][j], sum(i == 0 for i, _ in best) / len(best)
            )
            self.assertAlmostEqual(
                got["loser"][j], sum(i == 2 for _, i in best) / len(best)
            )

    def test_signs(self):
        a = st.primary(self.s, self.l, self.r, self.g)
        self.assertEqual(a["given_two"]["contrast"]["rate"]["mean"], 1)
        self.assertEqual(a["given_two"]["short"]["rate"]["mean"], 1)
        self.assertEqual(a["given_two"]["late"]["rate"]["mean"], 1)
        self.assertEqual(a["given_three"]["contrast"]["mean"], 1)
        rev = dict(self.s, mean=self.s["overall"], overall=self.s["mean"])
        b = st.change(self.s, rev, self.l, self.r, self.g, True)
        self.assertEqual(b["sign"]["difference"]["mean"], -1)
        self.assertEqual(b["magnitude"]["difference"]["mean"], 0)
        v = st.any_list(self.s, self.l, self.r, self.g)
        self.assertEqual(v["relative"]["joint"]["mean"], 1)
        self.assertEqual(v["sibling"]["joint"]["mean"], 0)
        self.assertEqual(v["relative"]["mean"]["loser_ranks"], [0, 0, 0, 1])

    def test_roles(self):
        y = st.known_rating(self.s, self.l, self.r, self.v, self.v, self.g)
        for tag in d.FILES:
            z = y[tag]["equal"]
            self.assertEqual(z["counts"], [0, 3, 0])
            self.assertEqual(z["results"]["policy"]["mean"], 1)
            self.assertEqual(z["results"]["uniform"]["mean"], 0.5)
            self.assertEqual(z["results"]["sibling"]["mean"], 0)
            self.assertAlmostEqual(y[tag]["many"]["results"]["uniform"]["mean"], 1 / 3)
