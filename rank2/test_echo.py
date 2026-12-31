"""Offline synthetic checks for rank2.echo. No file, model or benchmark access."""
from dataclasses import replace
from itertools import permutations, product
import json
import unittest

import numpy as np

from rank2 import echo as ec


def norm(s):
    return " ".join(s.lower().strip().replace("!", "").split())


def fixture(seed, n=13, k=5):
    rng = np.random.default_rng(seed)
    choices = np.array(["x", "y", "z", "X!", "", "!", "q", "t"])
    d = rng.choice(choices, (n, 3))
    a = rng.choice(choices, (n, k))
    scores = rng.integers(-2, 2, (n, 3, k))
    ref = rng.choice(["x", "y", "z", "t", "q"], n)
    g = np.arange(n) // 3 + 200 * seed
    p = ec.Panel(scores, d, a, rng.integers(k, size=n), g, ["x y t t"] * n,
                 np.arange(k) < 1)
    return p, np.vectorize(norm)(d) == ref[:, None], np.vectorize(norm)(a) == ref[:, None]


def run(train, test, quota=.25, weighting="item", direct=True):
    p, dy, y = train
    return ec.fit(p, test, dy if direct else None, y, normalize=norm,
                  tags=("m0", "m1", "m2"), quota=quota, weighting=weighting)


def slow(rank, grade, w, q):
    ans = 0.
    left = q
    for r in sorted(set(rank), reverse=True):
        mask = rank == r
        wt = w[mask].sum()
        if wt > 0.:
            p = min(1., left / wt)
            ans += p * (w[mask] @ grade[mask])
            left = max(0., left - wt)
    assert left < 1.e-12
    return ans


class SyntheticEcho(unittest.TestCase):
    def setUp(self):
        self.train = fixture(1, 21)
        self.test, self.dy, self.y = fixture(3)
        self.a = run(self.train, self.test)

    def test_reject_inputs(self):
        p = self.test
        for invalid in [replace(p, scores=-np.inf + p.scores),
                        replace(p, scores=p.scores[:, :2]),
                        replace(p, fallback=[5] * len(p.groups)),
                        replace(p, groups=[200] * len(p.groups)),
                        replace(p, groups=np.arange(len(p.groups)) + .1),
                        replace(p, related=np.ones(5, bool)),
                        replace(p, direct=p.direct[:, :2])]:
            with self.assertRaises(ValueError):
                run(self.train, invalid)
        for q in (0., 1., np.nan):
            with self.assertRaises(ValueError):
                run(self.train, p, q)
        for bad in (self.dy[:, :1], None, self.dy + .1):
            with self.assertRaises(ValueError):
                ec.values(self.a, bad, self.y)

    def test_reproducible_seal(self):
        h = self.a.receipt
        self.assertEqual(h, run(self.train, self.test).receipt)
        self.assertEqual(h, json.loads(json.dumps(h, allow_nan=False)))
        self.assertNotEqual(h["actions"], run(self.train, self.test, quota=.3).receipt["actions"])
        ec.values(self.a, ~self.dy, ~self.y)
        self.a.gates["same"].rank[0, 0] ^= True
        with self.assertRaises(ValueError):
            ec.values(self.a, self.dy, self.y)

    def test_no_direct_em(self):
        a = run(self.train, self.test, direct=False)
        x = ec.values(a, None, self.y)
        y = ec.values(self.a, self.dy, self.y)
        for key in ("quota/gain", "quota/cross_minus_v", "full/fit_gain", "mechanism/echo"):
            np.testing.assert_array_equal(x[key], y[key])
        self.assertNotIn("quota/d", x)
        self.assertNotIn("mechanism/cofailure", x)
        self.assertNotIn("full/fit_dd", x)
        self.assertIn("quota/db", x)
        json.dumps(ec.analyze(a, None, self.y, draws=6), allow_nan=False)

    def test_no_implicit_access_by_control(self):
        # Direct-only policies must ignore scores, slate, fallback and every slate grade.
        p, dy, y = self.train
        def modify(panel):
            return replace(panel, scores=-panel.scores, answers=np.full_like(panel.answers, "!"),
                           fallback=np.zeros_like(panel.fallback))
        a = run((modify(p), dy, ~y), modify(self.test))
        for k in ("d", "dd", "fit_dd"):
            np.testing.assert_array_equal(a.gates[k].rank, self.a.gates[k].rank)
        for k in ("d", "dd_history", "fit_dd"):
            np.testing.assert_array_equal(a.full[k], self.a.full[k])
        # Verifier-only confidence must ignore direct strings and direct grades.
        def hide(panel):
            return replace(panel, direct=np.full_like(panel.direct, "!"))
        b = run((hide(p), ~dy, y), hide(self.test))
        for k in ("v", "b"):
            np.testing.assert_array_equal(b.gates[k].rank, self.a.gates[k].rank)

    def test_all_blanks_and_flat_scores(self):
        panel = replace(self.test, scores=self.test.scores * 0,
                        answers=np.full_like(self.test.answers, "!"),
                        direct=np.full_like(self.test.direct, ""))
        a = run(self.train, panel)
        self.assertTrue((a.winner == 0).all())
        self.assertTrue((a.reduced == 1).all())
        for name in ("same", "cross", "db", "dd"):
            self.assertFalse(a.gates[name].rank.any())
        v = ec.values(a, self.dy, self.y)
        np.testing.assert_allclose(v["quota/cross"], self.y[:, 0] * .25)
        np.testing.assert_allclose(v["full/cross"], v["full/b"])
        np.testing.assert_allclose(v["quota/gain"], 0., atol=1.e-14)
        r = ec.analyze(a, self.dy, self.y, draws=8)
        self.assertEqual(8, r["shortfall_draws"])
        self.assertEqual(8, r["metrics"]["natural/same/precision"]["undefined_draws"])
        self.assertIsNone(r["metrics"]["natural/same/precision"]["point"])
        self.assertIsNone(r["cluster"]["quota/gain"]["p_greater"])
        json.dumps(r, allow_nan=False)

    def test_wrong_swap_exact(self):
        # Compare against literal permutations over each fixed eligible set.
        a, p = self.a, self.test
        values = ec.values(a, self.dy, self.y)
        for prefix, indices in [("", a.winner), ("reduced/", a.reduced)]:
            for i, ix in enumerate(indices):
                ds = [norm(x) for x in p.direct[i]]
                opts = [norm(x) for x in p.answers[i]]
                vs = [opts[k] for k in ix]
                if prefix:
                    opts = opts[1:]
                for both, split in product([False, True], repeat=2):
                    pools = {}
                    for t, v in enumerate(vs):
                        if self.y[i, ix[t]] or (both and self.dy[i, t]):
                            continue
                        key = (v in ["x", "y", "t"], bool(v and opts.count(v) > 1)) if split else ()
                        pools.setdefault(key, []).append(t)

                    def score(j, t):
                        return int(bool(ds[j]) and ds[j] == vs[t])
                    expected = 0.
                    for pool in pools.values():
                        actual = sum(score(j, j) for j in pool)
                        baseline = np.mean([sum(score(j, t) for j, t in zip(pool, perm))
                                            for perm in permutations(pool)])
                        expected += (actual - baseline) / 3
                    label = { (False, False): "echo", (True, False): "cofailure",
                              (False, True): "stratified", (True, True): "cofailure_stratified"}
                    key = prefix + "mechanism/" + label[both, split]
                    self.assertAlmostEqual(values[key][i], expected)
                    if expected:
                        self.assertEqual(values[key + "_opportunity"][i], 1.)

    def test_explicit_signal_and_controls(self):
        # Three distinct echoed errors, then four cross-corroborating correct answers.
        n = 7
        scores = np.zeros((n, 3, 5))
        scores[:, np.arange(3), np.arange(3)] = 1
        panel = ec.Panel(scores, [["X!", "y", "z"]] * 3 + [["y", "z", "x"]] * 4,
                         [["x", "y", "z", "other", "other"]] * n, [4] * n,
                         np.arange(n), ["x y z"] * n, [True, False, False, False, False])
        a = run(self.train, panel)
        y = np.zeros((n, 5))
        y[3:, :3] = 1.
        dy = y[:, :3].copy()
        v = ec.values(a, dy, y)
        self.assertAlmostEqual(v["mechanism/echo"].mean(), (3 / 7) * 2 / 3)
        self.assertAlmostEqual(v["mechanism/cofailure"].mean(), (3 / 7) * 2 / 3)
        self.assertAlmostEqual(v["natural/wrong_excess"].mean(), 3 / 7)
        self.assertAlmostEqual(v["quota/same"].mean(), 0.)
        self.assertAlmostEqual(v["quota/cross"].mean(), .25 * (1 + 4 / 7) / 2)
        self.assertAlmostEqual(v["full/cross"].mean(), (4 / 7) / 2)
        self.assertAlmostEqual(v["full/same"].mean(), 0.)
        self.assertAlmostEqual(v["full/gain"].mean(), v["full/cross/repair"].mean())
        self.assertAlmostEqual(v["full/d"].mean(), 4 / 7)
        # Contradictory direct grades may occur in external records. Keep them separate.
        inconsistent = ec.values(a, 1 - dy, y)
        self.assertAlmostEqual(inconsistent["mechanism/cofailure"].mean(), 0.)
        self.assertAlmostEqual(inconsistent["mechanism/echo"].mean(), v["mechanism/echo"].mean())
        self.assertAlmostEqual(inconsistent["natural/same/unequal_matched_grade"].mean(), 3 / 7)

    def test_alias_consistency_and_blank(self):
        b = replace(self.test, answers=[["x", "x", "!", " ", "t"]] * len(self.y))
        a = run(self.train, b, direct=False)
        z = np.array([[1, 1, 0, 0, 0]] * len(self.y))
        v = ec.values(a, None, z)
        self.assertFalse(v["diagnostic/class_conflict"].any())
        self.assertFalse(v["diagnostic/multiple_positive_classes"].any())
        z[1, 1] = 0
        z[2, 4] = 1
        v = ec.values(a, None, z)
        np.testing.assert_array_equal(np.flatnonzero(v["diagnostic/class_conflict"]), [1])
        np.testing.assert_array_equal(np.flatnonzero(v["diagnostic/multiple_positive_classes"]), [2])

    def test_quota_ties_and_shortfall(self):
        rank = np.array([[2, 1, 0], [2, 0, 0], [2, 0, 0], [0, 0, 0]])
        w = np.array([.125, .125, .25, .5])
        mass = ec._allocation(rank, w, .25)
        np.testing.assert_allclose(mass[:, 0], [.5, .5, .5, 0])
        np.testing.assert_allclose(mass[:, 1], [1., 1 / 7, 1 / 7, 1 / 7])
        np.testing.assert_allclose(mass[:, 2], [.25] * 4)

    def test_quota_plans_with_zero_weight(self):
        rng = np.random.default_rng(47)
        n = 11
        for q in (.1, .25, .5, .9):
            for _ in range(15):
                rank = rng.integers(4, size=n)
                grade = rng.integers(2, size=n)
                w = rng.multinomial(8, np.ones(n) / n, 5) / 8
                plan = ec._order_plan(rank, grade)
                actual = ec._rescore(plan, w, q)
                expected = [slow(rank, grade, b, q) for b in w]
                np.testing.assert_allclose(actual, expected, atol=1.e-14)

    def test_weighted_group_bootstrap(self):
        for weighting in ("item", "group"):
            a = run(self.train, self.test, weighting=weighting)
            w = ec._weights(a.groups, weighting)
            if weighting == "group":
                np.testing.assert_allclose(np.bincount(a.groups, weights=w), .2)
            z = np.column_stack([self.y, self.dy])
            report = ec.analyze(a, self.dy, self.y, seed=41, draws=39)
            values = ec.values(a, self.dy, self.y)
            for key, x in values.items():
                self.assertAlmostEqual(w @ x, report["metrics"][key]["point"], msg=key)
            rng = np.random.default_rng(41)
            expected = []
            for _ in range(39):
                if weighting == "group":
                    u = rng.exponential(size=5)
                else:
                    u = rng.multinomial(5, [.2] * 5)
                ww = w * u[a.groups]
                ww /= ww.sum()
                row = {}
                for name, gate in a.gates.items():
                    pay = [slow(r, z[np.arange(len(w)), ix], ww, a.quota)
                           for r, ix in zip(gate.rank.T, gate.target.T)]
                    row[name] = np.mean(pay)
                for key in ("", "fit_", "first_"):
                    row[key + "gain"] = row[key + "cross"] - row[key + "same"]
                expected.append(row)
            for key in expected[0]:
                l, h = np.quantile([r[key] for r in expected], [.025, .975])
                m = report["metrics"]["quota/" + key]
                self.assertAlmostEqual(m["lower"], l, msg=key)
                self.assertAlmostEqual(m["upper"], h, msg=key)

    def test_influence(self):
        z = np.column_stack([self.y, self.dy])
        a = run(self.train, self.test, quota=.187)
        plans = ec._plans(a, z)
        w = ec._weights(a.groups, "item")
        phi, kink = ec._influence(a, z, w)
        self.assertFalse(kink)
        self.assertAlmostEqual(w @ phi, 0.)
        d = np.eye(len(w)) - w[None, :]
        eps = 1.e-6
        hp = ec._batch(a, plans, w[None, :] + eps * d)["quota/gain"]
        hm = ec._batch(a, plans, w[None, :] - eps * d)["quota/gain"]
        np.testing.assert_allclose((hp - hm) / (2 * eps), phi, atol=1.e-9)
        crossing = next(x for x in w @ a.gates["cross"].rank if 1.e-6 < x < .99)
        b = run(self.train, self.test, quota=float(crossing))
        res = ec.analyze(b, self.dy, self.y, draws=2)
        self.assertTrue(res["cluster"]["kink"])
        self.assertIsNone(res["cluster"]["quota/gain"])

    def test_caps_exhaustively(self):
        p, _, _ = fixture(9, 2, 3)
        # Include duplicates and an empty class.
        p = replace(p, answers=[["x", "X!", "t"], ["z", "t", "!"]],
                    direct=[["x", "t", "t"], ["z", "t", "t"]],
                    scores=np.repeat(np.eye(3)[None], 2, axis=0))
        a = run(fixture(5, 11, 3), p, direct=False)
        found = {key: {r: [] for r in ("slot", "class", "single")} for key in a.receipt["caps"]}
        for bits in product((0, 1), repeat=6):
            y = np.array(bits).reshape(2, 3)
            v = ec.values(a, None, y)
            for key, record in found.items():
                val = v[key].mean()
                record["slot"].append(val)
                if bits[0] == bits[1]:
                    record["class"].append(val)
                    if bits[0] + bits[2] <= 1 and sum(bits[3:]) <= 1:
                        record["single"].append(val)
        for key, record in found.items():
            for kind, vals in record.items():
                lo, hi = a.receipt["caps"][key][kind]
                self.assertAlmostEqual(min(vals), lo)
                self.assertAlmostEqual(max(vals), hi)


if __name__ == "__main__":
    unittest.main()
