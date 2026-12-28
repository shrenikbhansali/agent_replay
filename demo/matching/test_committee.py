from itertools import product
import unittest
import numpy as np

import committee as c


class TestCommittee(unittest.TestCase):
    def sample(self, seed):
        n = 3
        x = np.arange(10)
        y = np.tile(x < 5, (n, 1))
        pairs = np.tile(np.stack([x[:5], x[5:]], axis=-1), (n, 1, 1))
        pairs[:, :2] = pairs[:, :2, ::-1]
        s = np.random.default_rng(seed).integers(0, 4, size=(n, 10, 13))
        s[:, :, 3:] = s[:, :, 0:1]
        z = dict(scores=s, y=y, original=pairs)
        text = [("", ["A frog with " + str(k) + "!" * k for k in x])] * n
        return c.bank("gpqa", z, text)

    def test_calibration_and_bound(self):
        rows = self.sample(4145)
        base = c.totals(rows, [z["original"] for z in rows])
        options = product(*[range(len(z["ref"])) for z in rows])
        valid = [c.totals(rows, list(u)) for u in options]
        for rule in c.RULES:
            best = max(u[rule] for u in valid if u["ref"] == base["ref"])
            choices = c.build(rows, "gpqa", rule)
            rec = c.check(rows, "gpqa", rule, choices)
            self.assertEqual(rec["calibrated"][rule], best)
            self.assertGreaterEqual(choices["status"]["upper"], best)
            choices["status"]["upper"] += 1
            with self.assertRaises(AssertionError):
                c.check(rows, "gpqa", rule, choices)

    def test_shingles(self):
        self.assertEqual(c.shingles("A B"), {("a", "b")})
        self.assertEqual(c.shingles(""), {()})
        self.assertEqual(c.sim(c.shingles("A b  C d"), c.shingles("B c D")), 500)

    def test_plain_no_scores(self):
        a, b = self.sample(41), self.sample(73)
        for rule in ("overlap", "length"):
            q = lambda x: [v[0] for v in c.priority(x, "gpqa", rule)]
            self.assertEqual(q(a), q(b))
