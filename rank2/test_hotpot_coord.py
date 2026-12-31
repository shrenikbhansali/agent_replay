"""Synthetic independent checks. python3 -B -m unittest rank2.test_hotpot_coord"""
from fractions import Fraction
from itertools import combinations, permutations
import json
import unittest

import numpy as np

from rank2 import hotpot_coord as c


MASKS = sorted(tuple(int(i in inds) for i in range(4)) for inds in combinations(range(4), 2))
PERMS = np.asarray(list(permutations(range(6))))


def manual(x, y):
    """Directly rank eight slots in every cell, no cohort decomposition."""
    winner = np.empty((len(x), 6, 6), int)
    table = np.empty(winner.shape)
    oracle = np.empty(winner.shape)
    for i in range(len(x)):
        for a, mask1 in enumerate(MASKS):
            for b, mask2 in enumerate(MASKS):
                candidates = list(enumerate(mask1 + mask2))
                k, m = max(candidates, key=lambda z: (x[i][z], -z[0]))
                winner[i, a, b] = 2 * k + m
                table[i, a, b] = y[i, k, m]
                oracle[i, a, b] = max(y[i][z] for z in candidates)
    return winner, table, oracle


def values(table):
    return table[:, np.arange(6), PERMS].sum(2) / 6.


def random_bank(n=23):
    rng = np.random.default_rng(769)
    x = rng.integers(-2, 3, size=(n, 8, 2))
    y = rng.integers(2, size=x.shape)
    return x, y


class Tests(unittest.TestCase):
    def test_masks_ties_and_masses(self):
        x, y = random_bank()
        fit = c.fit(x, y, np.ones(len(y)))
        rec, arrays = c.policies(x, json.loads(json.dumps(fit, allow_nan=False)))
        self.assertEqual(json.loads(json.dumps(rec)), rec)
        self.assertEqual(rec["masks"], [list(z) for z in MASKS])
        winners, table, oracle = manual(x, y)
        np.testing.assert_array_equal(winners, arrays["slots"])
        out = c.assess(x, y, fit)
        for key, law in rec["laws"].items():
            z = np.asarray(law)
            np.testing.assert_array_equal(z.sum(0), np.full(6, 6))
            np.testing.assert_array_equal(z.sum(1), np.full(6, 6))
            target = np.zeros_like(y)
            for i, a, b in np.ndindex(winners.shape):
                k, m = divmod(winners[i, a, b], 2)
                target[i, k, m] += z[a, b]
            np.testing.assert_array_equal(target, arrays[key])
            self.assertTrue((target <= 18).all())
            np.testing.assert_allclose(out[key], (table * z).sum((1, 2)) / 36.)
            np.testing.assert_allclose(out[key + "_oracle"], (oracle * z).sum((1, 2)) / 36.)
            np.testing.assert_allclose(out[key + "_expansion"],
                                       out[key + "_repair"] - out[key + "_damage"], atol=1.e-15)
            np.testing.assert_allclose(out[key + "_gain"], out[key + "_expansion"]
                                       - out["uniform_expansion"], atol=1.e-15)
            np.testing.assert_allclose(out[key + "_expansion"], out[key + "_opportunity"]
                                       + out["incumbent_oracle"] - out["incumbent"]
                                       - out[key + "_loss"], atol=1.e-15)
        np.testing.assert_array_equal(rec["laws"]["same"], 6 * np.eye(6))
        np.testing.assert_array_equal(rec["laws"]["complement"], 6 * np.eye(6)[:, ::-1])
        np.testing.assert_array_equal(rec["laws"]["uniform"], np.ones((6, 6)))

    def test_all_tied(self):
        x, y = random_bank(3)
        x[:] = 0
        fit = c.fit(x, y, [1, 1, 1])
        self.assertEqual((fit["ties"], fit["ties_low"]), (720, 720))
        self.assertEqual(fit["pi"], list(range(6)))
        self.assertEqual(fit["spread"], 0)
        rec, arrays = c.policies(x, fit)
        self.assertEqual(rec["ties"], 3 * 36)
        self.assertTrue((arrays["inc_slots"] < 2).all())
        self.assertTrue((arrays["ent_slots"] // 2 == 4).all())
        out = c.assess(x, y, fit)
        np.testing.assert_array_equal(out["history"], y[:, 0, :].mean(1))
        self.assertTrue((out["item_span"] == 0).all())

    def test_historical_and_common_optimization(self):
        x, y = random_bank(9)
        w = np.arange(9)
        f = c.fit(x, y, w)
        _, table, _ = manual(x, y)
        target = (w[:, None, None] * table).sum(0)
        objective = target[np.arange(6), PERMS].sum(1)
        self.assertEqual(f["pi"], PERMS[objective.argmax()].tolist())
        self.assertEqual(f["pi_low"], PERMS[objective.argmin()].tolist())
        self.assertEqual(f["ties"], int((objective == objective.max()).sum()))
        self.assertEqual(f["ties_low"], int((objective == objective.min()).sum()))
        np.testing.assert_allclose(f["F"], target / w.sum())
        self.assertAlmostEqual(f["high"], objective.max() / (6 * w.sum()))
        self.assertAlmostEqual(f["low"], objective.min() / (6 * w.sum()))
        self.assertAlmostEqual(f["uniform"], target.mean() / w.sum())
        second = -x
        shared = c.fit_shared([x, second], y, w)
        global_result = c.global_shared([x, second], y, w)
        self.assertEqual(shared, dict(global_result, role="history"))
        aggregate = np.mean([manual(z, y)[1] for z in (x, second)], axis=0)
        best = (w[:, None, None] * aggregate).sum(0)[np.arange(6), PERMS].sum(1)
        self.assertEqual(shared["pi"], PERMS[best.argmax()].tolist())
        out = [c.assess(z, y, f, global_result=global_result) for z in (x, second)]
        for name in ("high", "low", "span"):
            actual = np.mean([z["global_" + name] for z in out], axis=0)
            self.assertAlmostEqual(w @ actual / w.sum(), shared["spread" if name == "span" else name])

    def test_sharp_one_third_and_half(self):
        # Strongest cold then counterpart cold. Conditional on both missing,
        # the three singleton retrieval winners alternate in strength.
        x = np.full((1, 8, 2), -10.)
        x[0, 0, 0], x[0, 4, 0] = 10, 9
        x[0, 1:4, 1], x[0, 5:, 1] = [8, 6, 4], [7, 5, 3]
        y = np.zeros_like(x)
        y[0, 1:4, 1] = 1.
        f = c.fit(x, y, [1])
        z = c.assess(x, y, f)
        self.assertEqual(f["gain"], 1. / 3.)
        self.assertEqual(z["item_span"][0], .5)
        self.assertEqual(z["same"][0], .5)
        self.assertEqual(z["complement"][0], 0.)
        self.assertEqual(z["uniform"][0], 1. / 6.)
        self.assertEqual(c.assess(x, 1. - y, f)["history_gain"][0], -1. / 3.)

    def test_tiny_exact_gap(self):
        x, y = random_bank()
        _, table, _ = manual(x, y)
        raw = values(table)
        j = next(i for i, row in enumerate(raw) if row.argmax() > 0)
        select = np.stack([x[0], x[j]])
        results = np.stack([np.ones_like(y[0]), y[j]])
        tiny = c.fit(select, results, [Fraction(1), Fraction(1, 10 ** 40)])
        self.assertEqual(tiny["pi"], PERMS[raw[j].argmax()].tolist())
        self.assertGreater(tiny["spread"], 0.)
        self.assertEqual(tiny["high"], tiny["low"])  # Displayed floats cannot resolve this gap.
        self.assertNotEqual(tiny["pi"], list(range(6)))
        c.policies(select, json.loads(json.dumps(tiny)))

    def test_item_endpoints_exact_witnesses(self):
        x, binary = random_bank(53)
        rng = np.random.default_rng(5)
        for y in (binary, rng.random(size=x.shape), rng.integers(0, 6, size=x.shape) / 5.):
            _, table, _ = manual(x, y)
            exact = values(table)
            result = c.sharp(x, y)
            for key, fn in [("high", np.max), ("low", np.min)]:
                pi = result["pi_" + key]
                self.assertTrue((np.sort(pi, axis=1) == np.arange(6)).all())
                np.testing.assert_allclose(result[key], fn(exact, axis=1), atol=1.e-15, rtol=0.)
                actual = table[np.arange(len(y))[:, None], np.arange(6), pi].mean(1)
                np.testing.assert_array_equal(actual, result[key])
            fit = c.fit(x, binary, np.ones(len(x)))
            hindsight = c.global_fit(x, y, np.ones(len(x)))
            assessment = c.assess(x, y, fit, global_result=hindsight)
            self.assertLessEqual(hindsight["high"], assessment["item_high"].mean() + 1.e-15)
            self.assertGreaterEqual(hindsight["low"] + 1.e-15, assessment["item_low"].mean())
            self.assertAlmostEqual(hindsight["high"], assessment["global_high"].mean())

    def test_every_interleaving(self):
        # Independent copy grades for all 924 sort orders of the two sides.
        rng = np.random.default_rng(11)
        interleavings = list(combinations(range(12), 6))
        for start in range(0, len(interleavings), 32):
            block = interleavings[start:start + 32]
            order = np.empty((len(block), 12), int)
            for i, positions in enumerate(block):
                order[i, list(positions)] = np.arange(6)
                order[i, sorted(set(range(12)) - set(positions))] = 6 + np.arange(6)
            left = np.column_stack([np.zeros(len(block), int), np.cumsum(order < 6, axis=1)])
            h = np.maximum(left, np.arange(13) - left)
            grade = rng.integers(0, 4, order.shape)
            positions = np.argsort(order, axis=1)
            first = np.minimum(positions[:, :6, None], positions[:, None, 6:])
            v = grade[np.arange(len(block))[:, None, None], first]
            exact = values(v)
            for high, fn in [(False, np.min), (True, np.max)]:
                pi, chosen = c._greedy(order, grade, h, high)
                actual = v[np.arange(len(block))[:, None], np.arange(6), pi].mean(1)
                np.testing.assert_array_equal(actual, fn(exact, axis=1))
                np.testing.assert_array_equal(actual, (grade * chosen).sum(1) / 6.)

    def test_grade_free_sharp_interval(self):
        x, y = random_bank()
        f = c.fit(x, y, np.ones(len(y)))
        _, a = c.policies(x, f)
        coef = (a["history"] - a["uniform"]) / 36.
        answers = np.array(["", "yes", "blue", "two words", "no"])[x + 2]
        bounds = c.em_bounds(answers, coef)
        outcomes = [(coef * (answers == ref)).sum((1, 2)) for ref in set(answers.flat) | {"absent"}]
        np.testing.assert_allclose(bounds["high"], np.max(outcomes, axis=0), atol=1.e-15)
        np.testing.assert_allclose(bounds["low"], np.min(outcomes, axis=0), atol=1.e-15)

    def test_secondary_scopes(self):
        x, y = random_bank()
        bounds = c.sharp(x, y)
        for two_each in (True, False):
            weaker = c.marginal_bounds(x, y, two_each=two_each)
            self.assertTrue((bounds["high"] <= weaker["high"] + 1.e-15).all())
            self.assertTrue((weaker["low"] <= bounds["low"] + 1.e-15).all())
            bounds = weaker
        y[:, :, 0] = 0
        y[:, :, 1] = 1
        y[0, 4:] = 1 - y[0, 4:]
        coin = c.coin(x, y)
        self.assertEqual(coin["gain_oracle"][0], -.5)
        self.assertTrue((coin["gain_oracle"][1:] == .5).all())

    def test_fail_closed(self):
        x, y = random_bank(3)
        valid = c.fit(x, y, [1, 1, 1])
        for bad in (dict(valid, pi=[1] * 6), dict(valid, gain=-1.), c.global_fit(x, y, [1] * 3)):
            with self.assertRaises(ValueError):
                c.policies(x, bad)
        for w in ([0, 0, 0], [-1, 1, 1], [1, 2], [1, np.nan, 1]):
            with self.assertRaises(ValueError):
                c.fit(x, y, w)
        for z in (x[:, :7], np.full(x.shape, np.inf), np.zeros((3, 8))):
            with self.assertRaises(ValueError):
                c.policies(z, valid)
        for z in (y[:2], y + 2, y - 2):
            with self.assertRaises(ValueError):
                c.assess(x, z, valid)


if __name__ == "__main__":
    unittest.main()
