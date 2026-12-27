import unittest
from unittest.mock import patch

import numpy as np

from v4 import upgrade_data as d, upgrade_map as ds, upgrade_metrics as m
from v4 import upgrade_mt as mt, report_upgrade as report


class ReplacementStudy(unittest.TestCase):
    def setUp(self):
        self.gen = np.random.default_rng(123)
        self.q = self.gen.uniform(0, 100, (12, 8))
        self.sign = ds.signs()
        self.vec = ds.plan(self.q, 8)
        self.small = ds.plan(self.q, 7)
        self.full = {"alpaca": self.vec, "mt": self.small}
        self.ids = self.gen.normal(size=(14, 12, 8))

    def test_balance(self):
        self.assertEqual(len(self.vec["members"]), 168)
        self.assertEqual(len(self.small["members"]), 105)
        self.assertEqual(self.vec["best"], self.q.mean(0).argmax())
        self.assertEqual(self.small["best"], self.q[:, :7].mean(0).argmax())
        for v in self.full.values():
            for mode, count in (("G", 2), ("J", 4)):
                pos, neg = ds.conditions(v, mode)
                self.assertFalse(np.any(pos * neg))
                for c, (i, j, k) in enumerate(ds.roles(v).T):
                    self.assertEqual(sum(pos[:, c] > 0), count)
                    self.assertEqual(sum(neg[:, c] > 0), count)
                    np.testing.assert_array_equal(self.sign[pos[:, c] > 0], -self.sign[neg[:, c] > 0])
                    if mode == "J":
                        self.assertEqual(self.sign[pos[:, c] > 0, k].sum(), 0)
                        self.assertTrue((self.sign[pos[:, c] > 0, i] == -1).all())
                    else:
                        self.assertTrue((self.sign[pos[:, c] > 0, k] == -1).all())
                        self.assertTrue((self.sign[pos[:, c] > 0, i] == 1).all())
                    self.assertTrue((self.sign[pos[:, c] > 0, j] == 1).all())

    def test_odd_rival_and_ties(self):
        y = self.q.copy()
        y[:, 4] = y[:, 2]
        for w in [7, 8]:
            v = ds.plan(y, w)
            self.assertEqual(v["ties"], [[2, 4]])
            self.assertEqual(len(v["members"]), (w * (w - 1) // 2 - 1) * (w - 2))
            for t in v["members"]:
                self.assertGreater(t["gain"], 0)
        np.testing.assert_array_equal(m.choice(np.array([4, 4, 5]))[0], [0.5, 0.5, 0])

    def test_linear_case(self):
        p = 0.5 + 0.2 * (self.sign[:, :, None] - self.sign[:, None, :])
        p = np.broadcast_to(p[:, None], (14, 12, 8, 8))
        self.assertAlmostEqual(m.common(p), 0.8)
        for kind in ("G", "J"):
            for plan in self.full.values():
                z = m.outcomes(p, self.q, plan, kind)
                np.testing.assert_allclose(z["effect"], 0.8 * z["feature"], rtol=0, atol=1e-11)
                dec = m.decompose(z, 0.8)
                np.testing.assert_allclose(dec["common"], dec["direct"], rtol=0, atol=1e-11)
                np.testing.assert_allclose(dec["covariance"], 0, rtol=0, atol=1e-11)

    def test_independent_enumeration(self):
        def utility(q, s, t, k):
            return q[t] if s[t] > s[k] else q[k] if s[k] > s[t] else (q[t] + q[k]) / 2

        for mode in ("G", "J"):
            v = m.outcomes(m.choice(self.ids), self.q, self.vec, mode)
            for z in [0, 32, 87, 151]:
                i, j, k = ds.roles(self.vec)[:, z]
                control = []
                for n, q in enumerate(self.q):
                    lhs, rhs = [], []
                    for s, c in zip(self.ids[:, n], self.sign, strict=True):
                        if (mode == "J" and c[i] == -c[j]) or (mode == "G" and c[i] == c[j] == -c[k]):
                            set_ = lhs if c[j] == 1 else rhs
                            set_.append(utility(q, s, j, k) - utility(q, s, i, k))
                    control.append(np.mean(lhs) - np.mean(rhs))
                np.testing.assert_allclose(control, v["effect"][:, z], atol=1.0e-11)
            partition = m.decompose(v, 0.02)
            np.testing.assert_allclose(
                partition["common"] + partition["mean_residual"] + partition["covariance"],
                partition["direct"],
                atol=1e-11,
            )

    def test_controls(self):
        a = np.arange(96, dtype=float).reshape(12, 8)
        y = m.controls(self.vec, self.q, a, a + 1)
        self.assertAlmostEqual(y["rival"]["gain"].mean(), 0.0)
        np.testing.assert_array_equal(y["ref"]["gain"], y["long"]["gain"])
        np.testing.assert_allclose(y["long"]["gain"] + y["short"]["gain"], 2 * y["uniform"]["gain"])
        self.assertTrue((y["oracle"]["final"] >= y["ref"]["final"]).all())

    def test_forecast_freeze(self):
        forecasts = m.fit(self.q, self.ids, self.full)
        for task, w in (("alpaca", 8), ("mt", 7)):

            def frame():
                return dict(
                    q=self.q[:, :w],
                    score=self.ids[:, :, :w],
                    raw=self.q[:, :w],
                    clip=np.zeros((12, w), bool),
                    mention=np.ones((12, w), bool),
                    words=np.ones((12, w), int),
                )

            z = report.report(
                frame(), self.full[task], forecasts["forecasts"][task], task, forecasts["rho"], 32
            )
            for kind in ("G", "J"):
                by = z["assignments"][kind]
                self.assertAlmostEqual(by["primary"]["point"], by["strata"]["all"]["means"]["effect"])
                self.assertEqual(by["sensitivity"]["clean"]["triples"], 0)
                self.assertEqual(by["sensitivity"]["close_length"]["omitted"], 0)
                if task == "alpaca":
                    self.assertAlmostEqual(by["predictors"]["direct"]["mae"]["point"], 0.0)

    def test_reassembly(self):
        x = np.arange(9.0) ** 2
        shift = np.stack([x + (i % 2) * x for i in range(14)])
        idx = np.array([[4, 4, 3], [6, 1, 8]])
        vals = report.policy_arrays(dict(ids=idx), x, x < 4, shift)
        self.assertEqual(vals["score"].shape, (14, 2, 3))
        np.testing.assert_array_equal(vals["score"][1], x[idx])
        np.testing.assert_array_equal(vals["score"][0], 0.0)

    def test_masks(self):
        w = np.full((12, 8), 8, dtype=int)
        w[:, 5] = 17
        c = w > 12
        masks = m.masks(self.vec, c, c, w)
        i, j, k = ds.roles(self.vec)
        no5 = (i != 5) & (j != 5) & (k != 5)
        self.assertTrue((masks["clean"] == no5).all())
        self.assertTrue((masks["close_length"] == no5).all())
        self.assertTrue((m.features(self.vec)["no_vicuna"] == no5).all())

    def test_calibration_isolation(self):
        ids = np.arange(96, dtype=int).reshape(12, 8)
        payload = (ids.ravel(), np.zeros(96, bool), self.ids.reshape(14, 96))

        def cal_only(task):
            self.assertEqual(task, "cal")
            return dict(ids=ids, q=self.q)

        with patch.object(report, "geometry", return_value=self.full), patch.object(
            report, "table", side_effect=cal_only
        ):
            z = report.plan("o37", payload, {})
        self.assertEqual(set(z["forecasts"]), {"alpaca", "mt"})

    def test_published_scales(self):
        for x, y in [(1, 0.0), (1.01, 1.0), (1.8, 80.0), (0, 50.0), (2.0, 100.0)]:
            self.assertAlmostEqual(d.common_score(x), y)
        for x in [True, 2.1, None, np.nan, "1.5"]:
            self.assertIsNone(d.common_score(x))
        self.assertEqual(len(mt.TAGS), 15)
        y = np.arange(30.0) - 100.0
        z = dict(offset=np.arange(0, 302, 10), q=np.full(30, 3))
        self.assertTrue(mt.validate(z, y, np.arange(24), y[:24] + 0.1)["agree"])
        self.assertFalse(mt.validate(z, y, np.arange(24), y[:24] + 0.4)["agree"])


if __name__ == "__main__":
    unittest.main()
