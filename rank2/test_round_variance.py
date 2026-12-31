"""Synthetic checks only. No imports of empirical readers or promoted files."""
import json
from math import sqrt
from types import SimpleNamespace
import unittest

import numpy as np

from rank2 import round_variance as rv


def example(seed, prefix="h"):
    rng = np.random.default_rng(seed)
    groups = np.array([prefix + c for c in "aabbca"])
    w = np.array([1/9, 1/9, 1/6, 1/6, 1/3, 1/9])
    return SimpleNamespace(
        groups=groups, w=w, name="test", task="unit", judges=["one", "two", "three"],
        systems=list(range(16)), scores=rng.integers(0, 3, size=(6, 16, 3), dtype=np.uint8),
        y=rng.random((6, 16)))


def direct(t):
    # Stable maximum in each sorted quartet. Exercise integer ties everywhere.
    g = rv.MENU
    prior = t.y[:, g[:, 0]]
    z = np.stack([t.y[np.arange(len(t.y))[:, None],
                      g[np.arange(len(g)), t.scores[:, :, j][:, g].argmax(2)]]
                  for j in range(3)])
    return 100. * np.stack([z[0], prior, z[0]-prior, z[1], z[2], z[1]-z[2]])


def analyze(t):
    return rv.period(t.y, t.scores, t.groups, t.w, (0, 1, 2), batch_size=2)


class Variance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.random = rv.random_schedules(717)

    def test_operator(self):
        # A fixed quartet is a block with probability 20/1820. Two distinct
        # sharing >=2 elements cannot both be present. Verify covariance by
        # polarization without calling either scalar exposure moment routine.
        f = np.zeros((4, len(rv.MENU)))
        f[0, 0] = f[1, 1] = 20  # layout mean is the indicator of inclusion
        f[2] = f[0] + f[1]
        f[3] = (rv.MENU == 7).any(axis=1)
        p = 20/1820
        np.testing.assert_allclose(rv.contrast_variances(f),
                                   [p*(1-p), p*(1-p), 2*p*(1-2*p), 0.], atol=1.e-14)

    def test_period(self):
        t = example(18)
        panel = analyze(t)
        payoffs = direct(t)
        np.testing.assert_allclose(panel.menus, np.einsum("i,jim->jm", t.w, payoffs), atol=1.e-12)
        for j, z in enumerate(payoffs):
            variances = np.array([rv.exposure.layout_variance(v) for v in z])
            self.assertAlmostEqual(panel.independent_var[j], (t.w**2) @ variances)
            self.assertAlmostEqual(panel.mean_item_var[j], t.w @ variances)
            groups = [z[t.groups == key].mean() for key in panel.groups]
            self.assertAlmostEqual(np.linalg.norm(panel.influence[j]), np.std(groups, ddof=1)/sqrt(3))
        with self.assertRaises(ValueError):
            rv.period(t.y, t.scores, t.groups, np.full(6, 1/6), (0, 1, 2))

    def test_transfer_and_linked_aggregation(self):
        t = example(29)
        h = analyze(t)
        t.y = 1.-t.y
        b = analyze(t)
        results = rv.report(h, b, self.random)
        for name, r in results.items():
            v = r["history"]["layout_sd"]**2
            self.assertGreater(v, 1.e-6)
            transfer = r["transfer"]
            self.assertAlmostEqual(transfer["correlation"], -1)
            self.assertAlmostEqual(transfer["slope"], -1)
            self.assertAlmostEqual(transfer["covariance"], -v)
            self.assertAlmostEqual(transfer["two_layout_gain"],
                                   -v / (50 if name in rv.CONTRASTS else 25))
            self.assertLess(transfer["mc_best_of_two_gain"], 0)
        same = rv.aggregate({"x": (h, h), "y": (h, h)}, {"x": 1, "y": 1}, self.random)
        opposite = rv.aggregate({"x": (h, h), "y": (b, b)}, {"x": 1, "y": 1}, self.random)
        for name, row in same["metrics"].items():
            first = results[name]["history"]
            merged = row["mean_common_layout"]["history"]
            independent = row["mean_independent_layouts"]
            self.assertAlmostEqual(first["layout_sd"], merged["layout_sd"])
            self.assertAlmostEqual(first["prompt_se"], merged["prompt_se"])
            self.assertAlmostEqual(first["layout_sd"]/sqrt(2), independent["history"]["layout_sd"])
            self.assertAlmostEqual(first["independent_item_sd"]/sqrt(2), merged["independent_item_sd"])
            self.assertAlmostEqual(independent["transfer"]["correlation"], 1)
            cancel = opposite["metrics"][name]["mean_common_layout"]
            self.assertAlmostEqual(cancel["assessment"]["prompt_se"], 0)
            self.assertAlmostEqual(cancel["assessment"]["layout_sd"], 0)
            self.assertIsNone(cancel["transfer"]["correlation"])

    def test_coincident_policies(self):
        t = example(23)
        t.scores[:] = 1
        h = rv.period(t.y, t.scores, t.groups, t.w, (0, 0, 0))
        z = rv.report(h, h, self.random)
        for name in rv.CONTRASTS:
            self.assertEqual(z[name]["assessment"]["layout_sd"], 0)
            self.assertEqual(z[name]["history"]["independent_item_sd"], 0)
            self.assertIsNone(z[name]["transfer"]["slope"])
            self.assertIsNone(z[name]["transfer"]["correlation"])
        json.dumps(z, allow_nan=False)

    def test_promoted_checks_synthetic(self):
        a, b = example(51), example(81, "b")
        h, z = [np.einsum("i,jim->jm", t.w, direct(t)) for t in (a, b)]
        # Keep raw policy rows in P, J_a, J_b order and prior H separately.
        m = [0, 3, 4]
        random = self.random
        sample = z[0, random].mean(1)
        details = {"random": dict(mean=sample.mean(), sd=sample.std(ddof=1), n=len(random),
                                  mean_abs=abs(sample[::2]-sample[1::2]).mean())}
        layouts = {"a": random[0], "b": random[1]}
        details.update({k: dict(payoffs=z[m][:, ids].mean(1)) for k, ids in layouts.items()})
        history = dict(sequence=list(range(16)), field={"P": 0}, match=dict(judges=[1, 2],
                       names=["a", "b"]), select={"a": 1, "b": 2}, schedule=layouts, random_hash=0,
                       history={k: h[m][:, ids].mean(1)/100 for k, ids in layouts.items()})
        statistics = {key: dict(estimate=value) for key, value in [
            ("uniform", z[0].mean()), ("uniform_H", z[1].mean()),
            ("loss_a", z[5, random[0]].mean()), ("loss_b", -z[5, random[1]].mean())]}
        mock = SimpleNamespace(order=lambda _: np.arange(16), token=lambda _: 0,
                               certify=lambda menus, ids: True, fixed=lambda *args: {})
        record = dict(history=history, statistics=statistics, details=details, actions={})
        data, result = rv.panel(a, b, record, mock, random)
        summary = rv._summary({"test": data}, {"test": 1}, random, {"test": result})
        json.dumps([result, summary], allow_nan=False)
        self.assertAlmostEqual(result["comparison"]["replay_minus_promoted_sd"], 0.)
        details["random"]["sd"] += 0.01
        with self.assertRaises(ValueError):
            rv.panel(a, b, record, mock, random)


if __name__ == "__main__":
    unittest.main()
