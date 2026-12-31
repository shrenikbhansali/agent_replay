"""Synthetic tests, including a direct enumeration of every legal interleaving."""
import hashlib
from itertools import combinations, permutations, product
import struct
import unittest

import numpy as np

from rank2.helm_lexical import actions, diagnostics, fingerprints


def reference(order, q, e, support, width):
    """One-row reference. Python max returns the first occurrence of ties."""
    s, tail = order[:width], order[width:]
    best = lambda group, scores: max(group, key=scores.__getitem__)
    qs, qt = best(s, q), best(tail, q)
    es, et = best(s, e), best(tail, e)
    out = dict(q_s=qs, q_t=qt, q_a=best(order, q), e_s=es, e_t=et, e_a=best(order, e),
               qe_a=best([qs, qt], e), eq_a=best([es, et], q))
    for label, group in (("s", s), ("a", order)):
        for tag, flag in (("supported", True), ("unsupported", False)):
            valid = [i for i in group if support[i] == flag]
            out[tag + "_q_" + label] = best(valid or group, q)
    return out


class Lexical(unittest.TestCase):
    def test_direct_recomputation_ties_and_unsigned_scores(self):
        rng = np.random.default_rng(713)
        for t in (2, 4, 5, 31):
            for width in sorted({1, t // 2, t - 1}):
                order = rng.permutation(t)
                q = rng.integers(0, 5, (40, t), dtype=np.uint64) + np.uint64(2**63)
                e = rng.integers(-3, 4, q.shape).astype(float)
                support = rng.random(q.shape) < .5
                support[0] = False
                support[1] = True
                q[2], e[2] = 0, -1
                y = rng.integers(0, 2, q.shape, dtype=np.uint8)
                for z in (order, q, e, support, y):
                    z.flags.writeable = False
                expected = [reference(order, x, v, b, width) for x, v, b in zip(q, e, support)]
                actual = actions(order, q, e, support, width)
                self.assertEqual(set(actual), set(expected[0]))
                d = diagnostics(order, q, e, support, y, width)
                for key, a in actual.items():
                    self.assertEqual(a.dtype.kind, "i")
                    np.testing.assert_array_equal(a, [r[key] for r in expected])
                    np.testing.assert_array_equal(d[key], y[np.arange(len(y)), a])
                for key, v in d.items():
                    self.assertEqual(v.shape, (len(y),), key)
                    self.assertEqual(v.dtype.kind, "f", key)
                for pair, choice in (("qq", "q_a"), ("ee", "e_a"),
                                     ("qe", "qe_a"), ("eq", "eq_a")):
                    head = pair[0] + "_s"
                    np.testing.assert_array_equal(d["d_" + pair], d[choice] - d[head])
                    np.testing.assert_array_equal(d["outsider_" + pair], actual[choice] != actual[head])
                for x, z in (("contest_q", "finalists_e"), ("finalists_q", "contest_e"),
                             ("a_e_minus_q", None)):
                    rhs = d[x] + d[z] if z else d[x] - d["s_e_minus_q"]
                    np.testing.assert_array_equal(d["interaction"], rhs)
                np.testing.assert_array_equal(d["e_a_minus_ceiling"], d["beyond_a"] - d["missed_a"])
                np.testing.assert_array_equal(d["d_supported_q"], d["supported_q_a"] - d["supported_q_s"])
                np.testing.assert_array_equal(d["d_e_minus_supported_q"], d["d_ee"] - d["d_supported_q"])
                self.assertTrue((d["d_lo"] <= d["d_supported_q"]).all())
                self.assertTrue((d["d_supported_q"] <= d["d_hi"]).all())
                self.assertTrue((d["interaction_lo"] <= 0).all())
                self.assertTrue((d["interaction_hi"] >= 0).all())

    def test_sharp_bounds_exhaustive(self):
        # Relabel generators by descending Q rank. Enumerate every shortlist,
        # containment pattern and binary grading for t = 2,...,5. Find feasible
        # joint actions by filtering all permutations, without the bound formula.
        for t in range(2, 6):
            labels = np.array(list(product((0, 1), repeat=t)))
            q = np.broadcast_to(np.arange(t)[::-1], labels.shape)
            permutations_all = list(permutations(range(t)))
            for flags in product((False, True), repeat=t):
                allowed = [p for p in permutations_all
                           if all([j for j in p if flags[j] == b] ==
                                  [j for j in range(t) if flags[j] == b] for b in (False, True))]
                support = np.broadcast_to(flags, labels.shape)
                for width in range(1, t):
                    for s in combinations(range(t), width):
                        order = s + tuple(j for j in range(t) if j not in s)
                        pairs = {(p[0], next(j for j in p if j in s)) for p in allowed}
                        winners, heads = np.array(sorted(pairs)).T
                        full, short = labels[:, winners], labels[:, heads]
                        diff = full - short
                        d = diagnostics(order, q, q, support, labels, width)
                        for key, matrix in (("d", diff), ("a", full), ("s", short)):
                            lower, upper = ("d_lo", "d_hi") if key == "d" else (
                                "floor_" + key, "ceiling_" + key)
                            np.testing.assert_array_equal(d[lower], matrix.min(axis=1))
                            np.testing.assert_array_equal(d[upper], matrix.max(axis=1))
                        np.testing.assert_array_equal(d["interaction_lo"], d["d_lo"] - d["d_qq"])
                        np.testing.assert_array_equal(d["interaction_hi"], d["d_hi"] - d["d_qq"])
                        # Check joint feasibility for every possible E total order.
                        e = np.argsort(np.array(permutations_all), axis=1) * -1
                        args = (order, np.broadcast_to(q[0], e.shape), e,
                                np.broadcast_to(flags, e.shape))
                        can = diagnostics(*args, np.zeros_like(e), width)
                        outside = can["outside_leaders_a"] + can["outside_leaders_s"]
                        np.testing.assert_array_equal(outside == 0, [
                            (p[0], next(j for j in p if j in s)) in pairs for p in permutations_all])

    def test_tight_joint_bound_without_independent_extrema(self):
        # Both full-menu class maxima are incumbents. The independent extrema
        # suggest [-1, 1], but no common legal ranking permits displacement.
        order = [3, 2, 0, 1]
        q, e = [[1, 0, 2, 4]], [[3, 1, 0, 2]]
        d = diagnostics(order, q, e, [[False, True, False, True]], [[1, 0, 1, 0]], 2)
        self.assertEqual((d["floor_s"][0], d["ceiling_a"][0]), (0, 1))
        self.assertEqual((d["d_lo"][0], d["d_hi"][0], d["d_e_minus_hi"][0]), (0, 0, 1))

    def test_crossed_contests_and_opportunities(self):
        order = [2, 0, 1, 3]
        # Rows 1 and 2 have the same Q contest. Only row 1 needs an outsider.
        q = [[8, 7, 9, 1]] * 3
        e = [[2, 3, 3, 6]] * 3  # E ties the Q finalists and keeps incumbent 2.
        y = [[0, 0, 0, 1], [1, 0, 0, 1], [0, 0, 1, 0]]
        support = [[False, False, True, False]] * 3
        d = diagnostics(order, q, e, support, y, 2)
        expected = dict(contest_q=[0, 0, 0], finalists_e=[1, 1, -1], contest_e=[1, 1, -1],
                        opportunity=[1, 0, 0], opportunity_q=[0, 0, 0], opportunity_e=[1, 0, 0],
                        opportunity_delta=[1, 0, 0], beyond_a=[1, 0, 0], missed_a=[0, 0, 1])
        for key, answer in expected.items():
            np.testing.assert_array_equal(d[key], answer, err_msg=key)

    def test_fingerprints_are_original_indices_in_row_order(self):
        order = [2, 1, 0, 3, 4]
        q = np.eye(5, dtype=">f8")
        args = (order, q, -q, q == 0)
        a = actions(*args)
        self.assertEqual(set(a), set(fingerprints(*args)))
        for key, digest in fingerprints(*args).items():
            self.assertEqual(digest, hashlib.sha256(struct.pack("<5q", *a[key])).hexdigest())
        self.assertEqual(a["q_a"].tolist(), list(range(5)))
        self.assertEqual(a["q_t"].tolist(), [4]*5)

    def test_invalid_inputs(self):
        good = [[0, 1], [[1, 1]], [[2, 1]], [[True, False]], 1]
        for i, invalid in enumerate((
                [[0, 0], [1., 0.], [[0, 1]], [-1, 0], [0]],
                [[], [1, 1], [[np.nan, 1]], [["1", "2"]]],
                [[[3]], [[-np.inf, 0]], [[1j, 0]]],
                [[[0, 1]], [True, True]],
                [False, True, 1., 0, 2, 3])):
            for x in invalid:
                args = good.copy()
                args[i] = x
                with self.assertRaises(ValueError):
                    actions(*args)
        for y in ([[1, 2]], [[0, np.nan]], [[1]], [[0.5, 1]], [[1, 1j]]):
            with self.assertRaises(ValueError):
                diagnostics(*good[:4], y, 1)


if __name__ == "__main__":
    unittest.main()
