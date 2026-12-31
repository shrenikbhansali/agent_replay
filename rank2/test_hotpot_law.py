"""Synthetic-only assessment, LP and receipt checks for hotpot_law."""
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
import json
import unittest

import numpy as np

from rank2 import hotpot_coord as co, hotpot_joint as joint, hotpot_law as law


TAGS = ("one", "two", "three")
MASKS = [t for t in product(range(2), repeat=4) if sum(t) == 2]


def fixture(n=23, m=15):
    rng = np.random.default_rng(11701)
    def panel(prefix, count):
        # Red and THE red. are one answer class. Blue and blue! are another.
        names = np.array(["Red", "The red.", "BLUE", "blue!", "yes", "", "the", "new york"])
        labels = np.array([0, 0, 1, 1, 2, 3, 3, 4])
        ids = rng.integers(len(names), size=(count, 8, 2))
        classes = labels[ids]
        refs = rng.integers(6, size=(count, 1, 1))
        y = (classes == refs).astype(float)
        s = {(arm, t): rng.integers(-3, 4, size=y.shape).astype(float)
             for arm in law.ARMS for t in TAGS}
        s["q", TAGS[0]][0] = 0.
        obj = dict(answers=names[ids].astype(object), groups=[prefix + str(j // 2) for j in range(count)],
                   scores=s, passages=[""] * count)
        return obj, y, classes
    train, hist, _ = panel("a", n)
    test, held, classes = panel("b", m)
    seq = np.argsort(-hist.sum((0, 2)), kind="stable")
    train["order"] = seq.copy()
    test["order"] = seq.copy()
    return train, test, hist, held, seq, classes


def direct(scores, y):
    """Enumerate all complete menus, without composing cohort winners."""
    result = np.empty((len(scores), len(y), 6, 6), dtype=int)
    oracle = np.empty_like(result)
    slots = np.empty_like(result)
    for j, i, a, b in np.ndindex(result.shape):
        z = MASKS[a] + MASKS[b]
        k = max(range(8), key=lambda k: scores[j][i, k, z[k]])
        result[j, i, a, b] = y[i, k, z[k]]
        slots[j, i, a, b] = 2 * k + z[k]
        oracle[j, i, a, b] = max(y[i, h, z[h]] for h in range(8))
    return result, oracle, slots


def subset_counts(table, subset):
    result = {}
    for a, b in np.ndindex(6, 6):
        z = MASKS[a] + MASKS[b]
        key = tuple(z[i] for i in subset)
        result[key] = result.get(key, 0) + int(table[a, b])
    return result


class TestLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.y, cls.held, cls.seq, cls.classes = fixture()
        cls.z = law.fit(cls.a, cls.b, cls.y, TAGS, cls.seq)
        cls.v = law.values(cls.z, cls.held)

    def test_direct_history_and_matching(self):
        x = [self.a["scores"]["r", t][:, self.seq] for t in TAGS]
        y = self.y[:, self.seq]
        t = direct(x, y)[0].sum((0, 1))
        f = self.z.receipt["fit"]
        np.testing.assert_array_equal(t, f["table"])
        self.assertTrue(law.verify_certificate(json.loads(json.dumps(self.z.receipt, allow_nan=False))))
        for fam, fit in (("cohort", co.fit_shared(x, y, np.ones(len(y)))),
                         ("triple", joint.fit(x, y))):
            rec = f["permutations"][fam]
            self.assertEqual(rec, {k: fit[k] for k in rec})
        d = f["law_denominator"]
        for fam, rules in self.z.laws.items():
            for k, matrix in rules.items():
                self.assertEqual(int((matrix * t).sum()), f["objective"][fam][k])
                np.testing.assert_array_equal(matrix.sum(0), [d // 6] * 6)
                np.testing.assert_array_equal(matrix.sum(1), [d // 6] * 6)
                if fam != "cohort":
                    degree = 2 if fam == "pair" else 3
                    for subset in combinations(range(8), degree):
                        self.assertEqual(subset_counts(matrix, subset),
                                         subset_counts(rules["product"], subset))

    def test_exact_pair_witness(self):
        # Upper witness in reading_audit.md. Synthetic one-question EM.
        x = np.zeros((1, 8, 2))
        x[0, 0, 1], x[0, 4, 1] = 10., 9.
        x[0, 1:4, 0], x[0, 5:, 0] = [8, 5, 7], [6, 4, 3]
        y = np.zeros_like(x)
        y[0, [1, 5], 0] = 1.
        table = direct([x], y)[0][0, 0]
        laws, f = law._solve(table, 1, 1)
        d = f["law_denominator"]
        result = f["objective"]["pair"]
        self.assertEqual(Fraction(result["high-product"], d), Fraction(5, 36))
        self.assertEqual(Fraction(result["high-low"], d), Fraction(1, 4))
        for matrix in laws["pair"].values():
            for pair in combinations(range(8), 2):
                self.assertEqual(subset_counts(matrix, pair), subset_counts(laws["pair"]["product"], pair))

    def test_both_directions_dual(self):
        # Verify independently with explicit 6+5 marginal and block coefficients.
        rec = self.z.receipt
        for key, sign in [("high", 1), ("low", -1)]:
            z = rec["fit"]["pair"][key]
            u = [Fraction(k, z["denominator"]) for k in z["dual"]]
            for i, j in np.ndindex(6, 6):
                a, b = min(i, 5 - i), min(j, 5 - j)
                cost = u[i] + (u[6 + j] if j < 5 else 0)
                cost += (1 if (i < 3) == (j < 3) else -1) * u[11 + 3 * a + b]
                self.assertGreaterEqual(cost, sign * rec["fit"]["table"][i][j])
            expected = Fraction(sign * rec["fit"]["objective"]["pair"][key],
                                rec["fit"]["law_denominator"])
            self.assertEqual(sum(u[:11]) / 6, expected)
            changed = deepcopy(rec)
            changed["fit"]["pair"][key]["dual"][0] += 1
            with self.assertRaises(ValueError):
                law.verify_certificate(changed)

    def test_direct_assessment(self):
        d = self.z.receipt["fit"]["law_denominator"]
        for arm in law.ARMS:
            x = [self.b["scores"][arm, t][:, self.seq] for t in TAGS]
            table, oracle, slots = direct(x, self.held[:, self.seq])
            np.testing.assert_array_equal(self.z.slots[arm], slots)
            for fam, rules in self.z.laws.items():
                for k, matrix in rules.items():
                    prefix = f"{fam}/{arm}/{k}"
                    v = (matrix * table).sum((2, 3))
                    for tag, expected in zip(TAGS, v):
                        np.testing.assert_array_equal(self.v[prefix + "/" + tag], expected / d)
                    np.testing.assert_array_equal(self.v[prefix], v.sum(0) / (d * len(TAGS)))
                    coverage = (matrix * oracle[0]).sum((1, 2)) / d
                    np.testing.assert_array_equal(self.v[f"{fam}/coverage/{k}"], coverage)
        self.assertTrue((self.z.slots["q"][0, 0] < 2).all())  # tied, lowest historical index
        for fam in law.FAMILIES:
            for k in law.METRICS:
                np.testing.assert_allclose(self.v[f"{fam}/r-q/{k}"],
                                           self.v[f"{fam}/r/{k}"] - self.v[f"{fam}/q/{k}"], atol=1.e-15)

    def test_sharp_class_caps(self):
        # Brute all references including unseen, pooling signs before extrema.
        cls = self.classes[:, self.seq]
        for fam in law.FAMILIES:
            hi, low = (self.z.laws[fam][k] for k in ("high", "low"))
            values = []
            for candidate in range(6):
                by_arm = {}
                y = (cls == candidate).reshape(len(cls), 16)
                for arm in ("r", "q"):
                    selected = y[np.arange(len(y))[None, :, None, None], self.z.slots[arm]]
                    by_arm[arm] = (selected * (hi - low)).sum((0, 2, 3))
                values.append(by_arm["r"] - by_arm["q"])
            record = self.z.receipt["caps"][fam + "/r-q/high-low"]
            self.assertEqual(np.max(values, axis=0).sum(), record["em_high"])
            self.assertEqual(np.min(values, axis=0).sum(), record["em_low"])
            self.assertLessEqual(record["class_tv"], record["slot_tv"])
            self.assertLessEqual(max(record["em_high"], -record["em_low"]), record["class_tv"])

    def test_decomposition_and_hindsight(self):
        detail = law.decomposition(self.z, self.held)
        optimal = law.hindsight(self.z, self.held)
        json.dumps(optimal, allow_nan=False)
        for fam in law.FAMILIES:
            for arm in (*law.ARMS, "r-q"):
                name = f"{fam}/{arm}"
                self.assertGreaterEqual(optimal[name]["high-low"] + 1.e-15,
                                        abs(self.v[name + "/high-low"].mean()))
                self.assertAlmostEqual(optimal[name]["product"], self.v[name + "/product"].mean())
                if arm == "r-q":
                    continue
                for k in law.METRICS:
                    prefix = name + "/" + k
                    net = detail[prefix + "/repair"] - detail[prefix + "/damage"]
                    inc = 0. if k in law.DIFFS else detail[arm + "/incumbent"]
                    np.testing.assert_allclose(inc + net, self.v[prefix], atol=1.e-15)
                    np.testing.assert_allclose(detail[prefix + "/loss"],
                                               self.v[f"{fam}/coverage/{k}"] - self.v[prefix], atol=1.e-15)

    def test_tied_zero_history(self):
        a, b, y, _, _, _ = fixture(4, 6)
        a["order"] = b["order"] = np.arange(8)
        y[:] = 0
        for tag in TAGS:
            b["scores"]["q", tag] = b["scores"]["r", tag].copy()
        z = law.fit(a, b, y, TAGS, a["order"])
        self.assertTrue(law.verify_certificate(z.receipt))
        for fam in law.FAMILIES:
            np.testing.assert_array_equal(z.laws[fam]["high"], z.laws[fam]["low"])
            self.assertEqual(z.receipt["caps"][fam + "/r-q/high-product"]["slot_tv"], 0)
        self.assertEqual(z.receipt["fit"]["pair"]["high"]["pivots"], 0)

    def test_history_only_and_tampering(self):
        b = deepcopy(self.b)
        b["scores"]["r", TAGS[0]] *= -1
        z = law.fit(self.a, b, self.y, TAGS, self.seq)
        self.assertEqual(z.receipt["fit"], self.z.receipt["fit"])
        self.assertNotEqual(z.receipt["actions"], self.z.receipt["actions"])
        z.slots["e"][0, 0, 0, 0] ^= 1
        with self.assertRaises(ValueError):
            law.values(z, self.held)
        with self.assertRaises(ValueError):
            law.values(self.z, np.ones_like(self.held))
        with self.assertRaises(ValueError):
            law.fit(self.a, dict(self.b, groups=self.a["groups"][:len(self.held)]),
                    self.y, TAGS, self.seq)
        with self.assertRaises(ValueError):
            law.fit(self.a, self.b, self.y, TAGS, self.seq[::-1])


if __name__ == "__main__":
    unittest.main()
