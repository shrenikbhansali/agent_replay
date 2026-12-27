from collections import defaultdict
from itertools import product
import unittest
import math
import numpy as np

from tiebench import four_choices as m
from v4.report_four import forecast, subset


class FourLog(unittest.TestCase):
    def test_all_tables(self):
        self.assertEqual(len(m.OPTIONS), 62)
        self.assertEqual(sum(len(v) for v in m.OPTIONS.values()), 64)
        for a, b in product((0, 1), repeat=2):
            x, y = np.array([a]), np.array([b])
            for v in product((0, 1), repeat=4):
                c = np.array(v).reshape(2, 2, 1)
                tab = m.record(x, y, c)
                np.testing.assert_array_equal(m.recover(x, y, tab, c[0, 0]), c)
                np.testing.assert_array_equal(m.record(x, y, m.recover(x, y, tab, True)), tab)
                np.testing.assert_array_equal(m.record(x, y, m.recover(x, y, tab, False)), tab)

    def test_sharpness(self):
        rng = np.random.default_rng(333)
        for n in range(1, 8):
            for q in range(6):
                x, y, z = rng.integers(2, size=(3, n))
                c = rng.integers(2, size=(2, 2, n))
                if q == 0:
                    y = x
                    base = np.eye(2, dtype=int)[:, :, None]
                    c = np.where(rng.integers(2, size=n), base, 1 - base)
                log = m.record(x, y, c)
                possible = defaultdict(set)
                for bits in product((0, 1), repeat=n):
                    v = m.recover(x, y, log, bits)
                    possible["marginal"].add(tuple(v.ravel()))
                    if np.array_equal(c.sum(2), v.sum(2)):
                        possible["joint"].add(tuple(v.ravel()))
                        if np.array_equal(c @ (x * y), v @ (x * y)):
                            possible["joint_by_grade"].add(tuple(v.ravel()))
                rec = m.retained(x, y, z, c)
                self.assertEqual(set(possible), set(rec["bounds"]))
                for label, options in possible.items():
                    est = rec["bounds"][label]
                    self.assertEqual(est["bits"], (len(options) - 1).bit_length())
                    self.assertAlmostEqual(est["log2"], math.log2(len(options)))
                    values = []
                    for item in options:
                        table = np.array(item).reshape(2, 2, -1)
                        old = np.where(table, x, y)
                        new = np.where(table, z, y)
                        val = (new - old).sum(2)
                        values.append(val[:, 0] - val[:, 1])
                    np.testing.assert_array_equal(np.min(values, 0), est["low"])
                    np.testing.assert_array_equal(np.max(values, 0), est["high"])

    def test_switch(self):
        zero = np.zeros(5, int)
        one = 1 - zero
        u = np.tile(np.eye(2, dtype=int)[None, :, :, None], (3, 1, 1, 5))
        h = {"A": (u, u), "B": (1 - u, 1 - u)}
        r = subset(zero, zero, one, h, np.arange(5), 30)
        m0 = r["metrics"]["matched"]
        self.assertEqual(m0["A"]["actual0"]["conditional"], 50)
        self.assertEqual(m0["B"]["actual0"]["conditional"], -50)
        self.assertEqual(m0["actual0"]["restricted_risk"], 25)
        self.assertEqual(r["counts"]["repair"]["kept"]["all"], 5)
        y = forecast(zero, zero, one, h, "A")
        self.assertEqual(y["source_new"]["format"]["miss_after"], 0)
        self.assertEqual(y["source_new"]["both"]["miss_after"], 100)
        self.assertEqual(y["carried"]["same"]["regret"], [50, 50])
        self.assertEqual(y["carried"]["resolve"]["regret"], [0, 0])

    def test_switch_cost(self):
        rng = np.random.default_rng(445)
        x, y, z = rng.integers(2, size=(3, 40))
        a, b = rng.integers(2, size=(2, 2, 2, 40))
        d, k = m.payoff(x, y, z, a, b)
        np.testing.assert_array_equal(d - k, (m.diff(b) - m.diff(a)) * (z - y))
        np.testing.assert_array_equal(d, -m.payoff(z, y, x, b, a)[0])

    def test_close_and_open(self):
        z = np.zeros(7, int)
        c = np.eye(2, dtype=int)[:, :, None] + z
        labels = m.match(z, 1 - z, c, 1 - c)
        self.assertFalse(labels["matched"].any())
        d = m.tracking(z, z, 1 - z, c, 1 - c, 1 - c, c)
        self.assertEqual(d["opposed"]["flipped"].sum(), 7)
        self.assertEqual(d["opposed"]["kept"].sum(), 0)
