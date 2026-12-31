"""Only constructed inputs, with no archive or frozen-score access."""
from fractions import Fraction
from itertools import combinations
from math import comb
from types import SimpleNamespace
from unittest import TestCase, main

import numpy as np

from rank2 import mt_independent as audit


def naive_calibration(score, grade, groups):
    pairs = list(combinations(range(score.shape[1]), 2))
    grid = {abs(row[i]-row[j]) for row in score for i, j in pairs} | {0.0}
    best = Fraction(-1)
    for cutoff in sorted(grid):
        correct = Fraction(0)
        for g in set(groups):
            rows = np.flatnonzero(groups == g)
            for r in rows:
                for i, j in pairs:
                    diff = score[r, i] - score[r, j]
                    decision = np.sign(diff) if abs(diff) > cutoff else 0
                    if decision == np.sign(grade[r, i] - grade[r, j]):
                        correct += Fraction(1, len(rows)*len(set(groups))*len(pairs))
        if correct > best:
            best, threshold = correct, cutoff
    return float(best), threshold


class TestIndependentMT(TestCase):
    def test_all_thresholds_exact_weighting(self):
        rng = np.random.default_rng(34)
        g = np.array(list("abccbbddddd"))
        y = rng.integers(0, 4, size=(len(g), 5)).astype(float)
        y[:2] = 1
        values = rng.integers(-3, 4, size=(len(g), 5, 7)) / 3
        values[:, :, 0] = 0
        actual, thresholds = audit.calibrated(values, y, g)
        for j, z in enumerate(values.transpose(2, 0, 1)):
            expected, cutoff = naive_calibration(z, y, g)
            self.assertEqual(actual[j], expected)
            self.assertEqual(thresholds[j], cutoff)
        # A non-improving threshold is never preferred to zero.
        v = np.array([[[0.], [1.]], [[1.], [0.]]])
        a, t = audit.calibrated(v, np.array([[1., 1.], [1., 0.]]), np.array([0, 1]))
        self.assertEqual((a[0], t[0]), (.5, 0.))

    def test_large_common_denominator(self):
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
        g = np.repeat(np.arange(len(primes)), primes)
        v = np.tile(np.array([[[2.], [5.]]]), (len(g), 1, 1))
        a, t = audit.calibrated(v, np.ones((len(g), 2)), g)
        self.assertEqual((a[0], t[0]), (1., 3.))

    def test_lexicographic_numerical_ties(self):
        values = np.array([1., 1. - 5e-13, 1. - 2e-12])
        self.assertEqual(audit.decide(["z", "b", "a"], values), (1, [0, 1]))

    def test_every_subset_with_ties(self):
        rng = np.random.default_rng(28)
        v = rng.integers(-2, 1, size=(3, 6, 4)).astype(float)
        v[:, :, 0] = -4
        y = rng.integers(0, 201, size=(3, 6)) / 2
        shy = 2
        full, old, prob = audit.enumerate_bho(v, y, shy)
        for r in range(3):
            for j in range(4):
                for allowed, result in [(list(range(6)), full), ([0, 1, 3, 4, 5], old)]:
                    for k in range(1, len(allowed)+1):
                        human = exposure = 0
                        for group in combinations(allowed, k):
                            winners = [i for i in group if v[r, i, j] == max(v[r, group, j])]
                            human += sum(y[r, i] for i in winners) / len(winners)
                            exposure += (shy in winners) / len(winners)
                        self.assertAlmostEqual(result[r, j, k-1], human / comb(len(allowed), k))
                        if shy in allowed:
                            self.assertAlmostEqual(prob[r, j, k-1], exposure / comb(len(allowed), k))
        direct, p = audit.winners(v, y)
        np.testing.assert_allclose(direct, full[:, :, -1])
        np.testing.assert_allclose(p[:, shy], prob[:, :, -1])

    def test_all_eighteen_tied(self):
        y = np.arange(18, dtype=float)[None, :]
        full, old, prob = audit.enumerate_bho(np.zeros((1, 18, 1)), y, 4)
        np.testing.assert_allclose(full, y.mean())
        np.testing.assert_allclose(old, np.delete(y, 4).mean())
        np.testing.assert_allclose(prob, 1/18)

    def test_incumbent_interaction_is_paired(self):
        systems = ["a", "Shy", "b"]
        models = ["f", "p"]
        score = np.array([[[1., 1.], [0., 2.], [0., 0.]],
                          [[1., 1.], [0., 1.], [0., 0.]]])
        y = np.array([[80., 0., 30.], [30., 10., 80.]])
        s = SimpleNamespace(groups=np.array(["g", "g"]), scores=score,
                            systems=systems, models=models)
        cols, _ = audit.bho_columns(s, dict(Full="f", Pair="p"), y, *audit.winners(score, y))
        np.testing.assert_allclose(cols["Incumbent_Full-Pair_on17"], [0, 0])
        np.testing.assert_allclose(cols["Interaction"], [80, 10])
        np.testing.assert_allclose(cols["p/exposure"], [1., .5])
        np.testing.assert_allclose(cols["p/Shy_tied_at_top"], [0, 1])

    def test_direct_shared_draws_and_deletions(self):
        groups = [list("zbaa"), list("xzz"), list("ma")]
        vals = [[-1, -5, 3, 9], [4, 7, 6], [2, -9]]
        panels = [audit.Components(np.array(g), {"gap": np.array(v)})
                  for g, v in zip(groups, vals)]
        n = audit.resample(panels, draws=31, batch=4)
        self.assertEqual(n, 5)  # m belongs to the other grading scale only
        weights = np.random.default_rng(2026123101).exponential(size=(31, 5))

        def directly(w):
            means = []
            for ids, y in zip(groups[:2], vals[:2]):
                rows = [w["abmxz".index(g)] / ids.count(g) for g in ids]
                means.append(np.average(y, weights=rows))
            return np.mean(means)

        expected = np.array([directly(w) for w in weights])
        np.testing.assert_allclose((panels[0].boot[:, 0]+panels[1].boot[:, 0])/2, expected)
        actual = audit.estimate(panels[:2], "gap")
        self.assertAlmostEqual(actual["mean"], directly(np.ones(5)))
        deleted = [directly(1-np.eye(5)[j]) for j in (0, 1, 3, 4)]
        np.testing.assert_allclose(actual["deletion_range"], [min(deleted), max(deleted)])
        np.testing.assert_allclose(actual["percentile95"], np.percentile(expected, [2.5, 97.5]))
        np.testing.assert_allclose(actual["percentile98.75"], np.percentile(expected, [.625, 99.375]))


if __name__ == "__main__":
    main()
