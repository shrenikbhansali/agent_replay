"""Synthetic tests for the pure triple assignment library."""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
import json
import unittest

import numpy as np

from rank2 import hotpot_joint as joint


MASKS = [z for z in product((0, 1), repeat=4) if sum(z) == 2]
PAIRS = [(i, 5 - i) for i in range(3)]
PERMS = list(permutations(range(3)))


def synthetic(n=13):
    rng = np.random.default_rng(127)
    scores = rng.integers(-2, 3, size=(3, n, 8, 2))
    y = rng.integers(0, 2, size=(n, 8, 2))
    return scores, y


def direct(scores, y):
    winners = np.empty((*scores.shape[:2], 6, 6), int)
    payoff = np.empty_like(winners, dtype=float)
    for j, i, a, b in np.ndindex(winners.shape):
        z = MASKS[a] + MASKS[b]
        k = max(range(8), key=lambda k: (scores[j, i, k, z[k]], -k))
        winners[j, i, a, b] = 2 * k + z[k]
        payoff[j, i, a, b] = y[i, k, z[k]]
    return winners, payoff


def perm_values(payoff):
    out = []
    for pi in PERMS:
        cols = [(a, b) for i, j in enumerate(pi) for a in PAIRS[i] for b in PAIRS[j]]
        out.append(np.stack([payoff[:, :, a, b] for a, b in cols]).mean((0, 1)))
    return np.stack(out)


def exposure(law, subset):
    z = Counter()
    for a, u in enumerate(MASKS):
        for b, v in enumerate(MASKS):
            z[tuple((u + v)[j] for j in subset)] += law[a][b]
    return z


def cap_witness():
    # Two top copies followed by alternating backup winners.
    x = np.full((1, 1, 8, 2), -1.)
    x[0, 0, 0, 0], x[0, 0, 4, 0] = 9., 8.
    x[0, 0, 1:4, 1] = [6., 4., 2.]
    x[0, 0, 5:, 1] = [5., 3., 1.]
    y = np.zeros((1, 8, 2))
    y[:, :4] = 1.
    return x, y


class TestJoint(unittest.TestCase):
    def test_triples(self):
        x, y = synthetic()
        f = joint.fit(x, y)
        receipt, _ = joint.policies(x, f)
        laws = receipt["laws"]
        for key in joint.TRIPLES:
            a = np.array(laws[key])
            self.assertEqual((a == 3).sum(), 12)
            self.assertTrue((a.sum(0) == 6).all() and (a.sum(1) == 6).all())
            for triples in combinations(range(8), 3):
                self.assertEqual(exposure(laws[key], triples), exposure(laws["uniform"], triples))
            self.assertTrue(any(exposure(laws[key], q) != exposure(laws["uniform"], q)
                                for q in combinations(range(8), 4)))
        for key in joint.CONTROLS:
            self.assertNotEqual(exposure(laws[key], (0, 4)), exposure(laws["uniform"], (0, 4)))

    def test_joint_optimization_and_actions(self):
        x, y = synthetic()
        f = joint.fit(list(x), y, np.ones(len(y), int))
        raw = direct(x, y)
        means = perm_values(raw[1])
        total = np.rint(means * (12 * len(x))).astype(int).sum(1)
        self.assertEqual(f["pi"], list(PERMS[total.argmax()]))
        self.assertEqual(f["pi_low"], list(PERMS[total.argmin()]))
        self.assertEqual(f["ties"], (total == total.max()).sum())
        self.assertEqual(f["ties_low"], (total == total.min()).sum())
        self.assertEqual(f["objective_denominator"], str(36 * len(x) * len(y)))
        self.assertAlmostEqual(f["high"], means.mean(1).max())
        self.assertAlmostEqual(f["low"], means.mean(1).min())
        self.assertAlmostEqual(f["uniform"], raw[1].mean())
        r, p = joint.policies(x, json.loads(json.dumps(f, allow_nan=False)))
        np.testing.assert_array_equal(p["slots"], raw[0])
        out = joint.assess(list(x), y, f)
        for k, law in r["laws"].items():
            self.assertTrue((p[k].sum((1, 2)) == 36 * len(x)).all())
            actual = (p[k] * y).sum((1, 2)) / r["denominator"]
            np.testing.assert_allclose(actual, out[k])
            expected = (raw[1] * law).sum((0, 2, 3)) / r["denominator"]
            np.testing.assert_allclose(expected, out[k])
            np.testing.assert_allclose(out[k + "_gain"], out[k + "_expansion"]
                                       - out["uniform_expansion"], atol=1.e-15)
        np.testing.assert_allclose(out["item_high"], means.max(0))
        np.testing.assert_allclose(out["item_low"], means.min(0))
        np.testing.assert_array_equal(2 * p["balanced"], p["same"] + p["complement"])
        np.testing.assert_allclose(out["balanced_gain"],
                                   (out["same_gain"] + out["complement_gain"]) / 2., atol=1.e-15)
        np.testing.assert_array_equal(p["balanced"], p["p012"])
        for k, v in zip(joint.LABELS, means):
            np.testing.assert_allclose(out[k], v)

    def test_all_tied_and_fractional_grades(self):
        x, y = synthetic()
        f = joint.fit(0 * x, y)
        self.assertEqual(f["pi"], [0, 1, 2])
        self.assertEqual((f["ties"], f["ties_low"]), (6, 6))
        rec, p = joint.policies(0 * x, f)
        self.assertEqual(rec["tie_cells"], len(x) * len(y) * 36)
        self.assertTrue((p["slots"] < 2).all())
        self.assertTrue((joint.assess(0 * x, y, f)["item_span"] == 0).all())
        y = np.random.default_rng(9).random(size=y.shape)
        w = [Fraction(1, 1 + i % 3) for i in range(len(y))]
        f = joint.fit(x, y, w)
        out = joint.assess(x, y, f)
        actual = perm_values(direct(x, y)[1])
        expected = np.average(actual, axis=1, weights=np.array(w, float))
        self.assertAlmostEqual(f["high"], expected.max())
        np.testing.assert_allclose(out["history"], actual[expected.argmax()])

    def test_sharp_witness_and_condition_interaction(self):
        x, y = cap_witness()
        q = np.roll(x, 4, axis=2)
        labels = np.where(y == 1, "yes", "no")
        f = joint.fit(x, y)
        r, p = joint.seal({"R": x, "Q": q}, f, normalized_answers=labels)
        self.assertEqual(json.loads(json.dumps(r)), r)
        for condition, numerator in (("R", 3), ("Q", 3), ("R-Q", 6)):
            cap = r["caps"][condition]["balanced"]
            self.assertEqual(cap["denominator"], "36")
            self.assertEqual(int(cap["numerator"]["slot_tv"]), numerator)
            self.assertEqual(cap["class_tv"], numerator / 36)
            self.assertEqual(cap["em_high"], numerator / 36)
            self.assertEqual(cap["em_low"], -numerator / 36)
        em = joint.assess(x, y, f)
        self.assertEqual(em["balanced_gain"][0], 1. / 12.)
        self.assertEqual(joint.assess(q, y, f)["balanced_gain"][0], -1. / 12.)
        self.assertAlmostEqual(em["item_span"][0], 1. / 6.)
        z = np.zeros_like(y)
        z[0, [0, 4], 0] = z[0, [1, 5], 1] = 1.
        other = joint.assess(x, z, f)
        self.assertEqual(other["balanced_oracle_gain"][0], -1. / 18.)
        self.assertAlmostEqual(other["item_span_oracle"][0], 1. / 12.)
        np.testing.assert_array_equal(p["R"]["history"], p["R"]["balanced"])

    def test_caps_pool_before_absolute_values(self):
        x, y = cap_witness()
        q = np.roll(x, 4, axis=2)
        stacked = np.concatenate([x, q])
        f = joint.fit(stacked, y)
        labels = np.where(y == 1, "yes", "no")
        r, _ = joint.seal({"R": stacked, "other": stacked}, f, normalized_answers=labels)
        self.assertEqual(r["caps"]["R"]["balanced"]["class_tv"], 0.)
        self.assertEqual(r["caps"]["R-other"]["same"]["slot_tv"], 0.)
        coeff = np.zeros((2, 8, 2), int)
        coeff[0].flat[:5] = [1, 1, 1, -1, -2]
        coeff[1].flat[:2] = [1, -1]
        classes = np.full(coeff.shape, "x", dtype=object)
        classes[0].flat[:5] = ["", "yes", "a", "a", "z"]
        caps, per = joint.tv_caps(coeff, 6, normalized_answers=classes, weights=[2, 1])
        self.assertEqual(caps["denominator"], "18")
        self.assertEqual(caps["numerator"], dict(slot_tv="7", class_tv="4", em_low="-4", em_high="2"))
        self.assertEqual(per["class_tv"][1], 0.)
        self.assertEqual(per["em_high"][0], 1 / 6.)
        self.assertEqual(per["em_low"][0], -1 / 3.)

    def test_rejection(self):
        x, y = synthetic()
        f = joint.fit(x, y)
        for bad in ([], x[0], [x[0], x[1, :2]], np.full_like(x, np.inf, dtype=float)):
            with self.assertRaises(ValueError):
                joint.fit(bad, y)
        for bad in (dict(f, pi=[0, 0, 0]), dict(f, high=-1), dict(f, judges=7)):
            with self.assertRaises(ValueError):
                joint.policies(x, bad)
        with self.assertRaises(ValueError):
            joint.seal({"R": x, "Q": x[:, :8]}, f)
        with self.assertRaises(ValueError):
            joint.seal(x, f, normalized_answers=y)
        with self.assertRaises(ValueError):
            joint.tv_caps(np.ones_like(y), 36)
        with self.assertRaises(ValueError):
            joint.tv_caps(np.zeros_like(y, float), 36)


if __name__ == "__main__":
    unittest.main()
