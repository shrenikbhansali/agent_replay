"""Synthetic fixtures only. python3 -B -m unittest rank2.test_veto_nq"""
import itertools
import json
import unittest

import numpy as np

from rank2 import veto_nq as v


TAGS = ("d1", "d2", "d3")


def example(seed, n=24, t=12, arms="qeb", tags=TAGS):
    rng = np.random.default_rng(seed)
    groups = np.array([f"{seed}g{i // 2}" for i in range(n)])
    labels = rng.integers(0, 8, size=(n, t))
    words = np.array(["", "the X", "Y!", "z", "no", "A", "2", "two words"])
    ans = words[labels].tolist()
    passages = ["x y two words" if i % 2 else "2 no" for i in range(n)]
    target = rng.integers(1, 8, size=(n, 1))
    y = (labels == target).astype(float)
    scores = {arm + "/" + tag: rng.normal(size=y.shape) + (1 + j) * y
              for j, arm in enumerate(arms) for tag in tags}
    return v.bank(groups, ans, passages, scores), y, ans, passages


class FakeStats:
    @staticmethod
    def weights(groups):
        w = v.weights(groups)
        return w, w[None, :]

    @staticmethod
    def columns(rows, w, draws):
        assert np.allclose(w, draws[0])
        return v.points(rows, w)


class TestVeto(unittest.TestCase):
    def test_core_only(self):
        train, y, _, _ = example(5)
        seq, mu = v.reliability(y, train.groups)
        raw, _, answers, passages = example(9)
        changed = {k: s.copy() for k, s in raw.scores.items()}
        for s in changed.values():
            s[:, seq[4:]] = 999.
        for row in answers:
            for k in seq[4:]:
                row[k] = "X"
        z = v.bank(raw.groups, answers, passages, changed)
        a0, features = v.anchor(raw, seq[:4], mu)
        a1, other = v.anchor(z, seq[:4], mu)
        np.testing.assert_array_equal(a0, a1)
        for k in features:
            np.testing.assert_array_equal(features[k], other[k])
        before = v.onefit(train, y, raw)[0]
        after = v.onefit(train, y, z)[0]
        for k in before.override:
            if k.startswith("veto/"):
                np.testing.assert_array_equal(before.override[k], after.override[k])
        self.assertTrue((before.fixed["B"] != after.fixed["B"]).any())

    def test_costs(self):
        r = np.array([[0, 0, 1], [2, 3, 3], [3, 2, 2]])
        size = np.array([11, 19, 23, 41])
        z = v.costs(r, size, np.array([0, 1, 0]), np.array([1, 0, 0]))
        for role, n, tokens in [("cheap", 0, 0), ("A", 3, 93), ("B", 2, 34),
                                ("A_after_nomination", 2, 52), ("AB", 3, 75),
                                ("all", 6, 158)]:
            self.assertEqual(z[role]["calls"], n)
            self.assertEqual(z[role]["tokens"], tokens)
        self.assertEqual(z["AB"]["nominal"], 4)
        self.assertEqual(v.role("pair/cheap"), "cheap")
        self.assertEqual(v.role("pair/endorse/e/a"), "B")
        self.assertEqual(v.role("pair/incumbent/e/a"), "A_after_nomination")
        empty = v.costs(r, size, np.arange(3), np.arange(3))
        for k in ("B", "AB", "A_after_nomination"):
            self.assertEqual(empty[k]["tokens"], 0)
        self.assertEqual(empty["A"]["calls"], 3)

    def test_lexical_and_exclusion(self):
        rows = [["foo", "A bar?", "THE bar", "the", "bar", "foO!"],
                ["x", "the x", "x!", "", "a", "..."],
                ["", "The", "zzz", "?", "the", "bar"],
                ["", "", "", "", "", ""]]
        p = ["Bar!", "X", "A bar", ""]
        menus = np.arange(6)
        mu = np.full(6, .25)
        data = v.bank(np.arange(4), rows, p, {})
        a = v.anchor(data, menus[:4], mu)[0]
        np.testing.assert_array_equal(a, [1, 0, 0, 0])
        x, votes = v.features(data, menus, mu)
        z = v.nominate(data, menus, a, x, votes, lambda x: np.ones(x.shape[:2]))
        np.testing.assert_array_equal(z["B"], [0, 0, 2, 0])
        ref = v.controls(rows, menus, p)
        for k in ("containment", "plurality", "supported_plurality"):
            np.testing.assert_array_equal(z[k], ref[k][:, -1])

    def test_exact_order_and_folds(self):
        y = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]])
        groups = ["a", "b", "b", "c"]
        seq, mu = v.reliability(y, groups)
        np.testing.assert_array_equal(seq, [0, 1, 2])
        np.testing.assert_allclose(mu, [1 / 3] * 3)
        np.testing.assert_allclose(v.weights(groups), [1 / 3, 1 / 6, 1 / 6, 1 / 3])
        data, y, _, _ = example(3, arms="e", tags=("d1",))
        held = v.folds(data.groups)
        self.assertTrue(np.array_equal(held[::2], held[1::2]))
        original = v.crossfit(data, y)
        y[held == 0] = 1. - y[held == 0]
        revised = v.crossfit(data, y)
        for src, dst in ((original.fixed, revised.fixed), (original.override, revised.override)):
            for k in src:
                np.testing.assert_array_equal(src[k][held == 0], dst[k][held == 0])

    def test_oracle_exhaustive(self):
        for a, b, menu, use, diff in itertools.product(range(2), repeat=5):
            if max(a, b) > menu or (a != b and not diff):
                continue
            x = np.array
            r = v.breakdown(x([a]), x([b]), x([menu]), x([use]), x([diff], bool))
            self.assertEqual(r["value"][0], b if use else a)
            self.assertGreaterEqual(r["gain"][0], -r["false_veto"][0])
            self.assertEqual(r["nomination_failure"][0], menu and not (a or b))
            self.assertEqual(r["trigger"][0], use)
            self.assertEqual(r["switch"][0], use and diff)

    def test_regularization_and_threshold(self):
        x = np.ones((8, 5))
        for y in (np.ones(8), np.zeros(8)):
            p = v.logistic(x, y, np.ones(8))(x)
            self.assertTrue(np.all((p > .5) == (y > .5)))
        np.testing.assert_array_equal(v.logistic(x[:0], y[:0], y[:0])(x), np.full(8, .5))
        w = np.full(2, .5)
        t = v.threshold(np.array([.9, .8]), np.array([1., -1.]), w)
        self.assertAlmostEqual(t["cut"], .8)
        self.assertEqual(t["oof_gain"], 50.)
        self.assertEqual(v.threshold(np.full(2, .9), np.array([1., -1.]), w)["cut"], 1.)
        self.assertEqual(v.area(np.array([1., 1.]), np.array([0., 1.]), np.array([1., 0.]), w), .5)
        self.assertIsNone(v.area(np.zeros(2), np.ones(2), np.ones(2), w))

    def test_full_report(self):
        a, y, _, _ = example(21)
        b, z, ans, passages = example(22)
        fit = v.fit(a, y, b)
        selected, actions, triggers, signals, menus, more = fit
        seq = menus["all"]
        ref = v.controls(ans, seq, passages)
        np.testing.assert_array_equal(actions["A"], ref["containment"][:, 3])
        for k in ("plurality", "supported_plurality", "containment"):
            np.testing.assert_array_equal(actions[k], ref[k][:, -1])
        for k, variants in more.items():
            self.assertTrue(np.isin(variants["B"], menus[k]).all())
            np.testing.assert_array_equal(actions["A"], variants["A"])
        for key in signals:
            self.assertTrue(np.array_equal(triggers[key], signals[key] > selected["thresholds"][key]["cut"]))
        out = v.report(b, z, fit, TAGS, FakeStats)
        json.dumps(out, allow_nan=False)
        self.assertIn("veto/e-portfolio/e", out["contrasts"])
        self.assertIn("veto/e-veto/b", out["contrasts"])
        for key in ("core", "tail10", "top10"):
            self.assertEqual(out["reuse"][key]["trigger/veto/e"], out["means"]["trigger/veto/e"])
        terms = out["means"]
        self.assertAlmostEqual(terms["gain/veto/e"], terms["repaired/veto/e"] - terms["damage/veto/e"])
        self.assertAlmostEqual(terms["gain/veto/e"], terms["novel_veto_gain"] + terms["familiar_veto_gain"])
        self.assertLessEqual(terms["novel_B"], terms["entrant_B"])
        self.assertAlmostEqual(out["contrasts"]["veto/e-cheap"], terms["veto/e"] - terms["cheap"])
        self.assertIn(selected["cheap"], v.BASELINES)

    def test_degenerate(self):
        a, y, _, _ = example(6, arms="qe")
        b, z, _, _ = example(7, arms="qe")
        for side in (a, b):
            side.labels[:] = 1
            side.support[:] = True
        fit = v.fit(a, y * 0., b)
        out = v.report(b, z, fit, TAGS, FakeStats)
        self.assertAlmostEqual(out["means"]["no_B"], 100.)
        self.assertEqual(out["means"]["gain/veto/e"], 0.)
        self.assertNotIn("veto/e-veto/b", out["contrasts"])
        self.assertEqual(out["support"]["same_support"]["n"], 0)
        self.assertEqual(fit[0]["cheap"], "H")
        self.assertTrue(all(t["cut"] == 1. for t in fit[0]["thresholds"].values()))


if __name__ == "__main__":
    unittest.main()
