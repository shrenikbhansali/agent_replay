"""Synthetic only. The continuous small examples are exhaustively discretized."""
from fractions import Fraction
from itertools import permutations, product
import json
import unittest

import numpy as np

from rank2.nq_shared import ARMS, Shared, _mean, _status


def dummy(x, y, ids, width=1, *, linked=False):
    x, y, ids = map(np.atleast_2d, (x, y, ids))
    return Shared({"cq": x, "ce": x}, {"cq": ids, "ce": ids if linked else ids+100000}, y, width)


def reachable(ids, scores, cut, free):
    """Enumerate all attainable short/full pairs at radius 1/2.

    Scores are 0 or 1. Both feasible intervals have unit length and either
    coincide or touch at an endpoint. With u variables there are at most u
    strictly ordered interior levels per interval. Keeping both endpoints
    and u common equally spaced interior levels therefore represents every
    attainable weak order exactly. Integer units are 1 / (2u+2).
    """
    u = len(scores)
    step = u+1
    values = [range((2*c-1)*step, (2*c+1)*step+1, 2) for c in scores]
    # Free token tie priority still forces the first occurrence of each token.
    priorities = list(permutations(range(u))) if free else [tuple(dict.fromkeys(ids))]
    out = set()
    for trial in product(*values):
        for order in priorities:
            ranking = [(-trial[k], order.index(k), j) for j, k in enumerate(ids)]
            out.add((min(ranking[:cut])[2], min(ranking)[2]))
    return sorted(out)


class SharedTest(unittest.TestCase):
    def test_exhaustive_duplicate_patterns_and_priority(self):
        # Every partition of three slots, every binary grade table, all
        # two-level score profiles, both shortlist widths and tie conventions.
        grades = np.array(list(product((0., 1.), repeat=3)))
        for ids in [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, 2)]:
            for center in product((0, 1), repeat=max(ids)+1):
                x = np.array([center[i] for i in ids])
                tokens = np.array(ids)[None, :] + 10*np.arange(len(grades))[:, None]
                for width in (1, 2):
                    obj = dummy(np.tile(x, (len(grades), 1)), grades, tokens, width)
                    test = obj.solve(.5)
                    self.assertTrue(all(k["certified_sharp"] for k in _status([test]).values()))
                    for name, slots, scores, free in (
                            ("outer", ids, center, False),
                            ("token_free_ties", ids, center, True),
                            ("slot_fixed", tuple(range(3)), x, False),
                            ("slot_free_ties", tuple(range(3)), x, True)):
                        pairs = reachable(slots, scores, width, free)
                        possible = [grades[:, a]-grades[:, s] for s, a in pairs]
                        lo = np.min(possible, axis=0)
                        hi = np.max(possible, axis=0)
                        for k in ARMS:
                            np.testing.assert_array_equal(test[name][k+"_lo"], lo)
                            np.testing.assert_array_equal(test[name][k+"_hi"], hi)
                        np.testing.assert_array_equal(test[name]["ce-cq_lo"], lo-hi)
                        np.testing.assert_array_equal(test[name]["ce-cq_hi"], hi-lo)

    def test_duplicate_entrant_cannot_replace(self):
        obj = dummy([1., 1., 1.], [1., 0., 1.], [5, 8, 5], width=2)
        s = obj.solve(.125)
        self.assertEqual(s["slot_fixed"]["cq_hi"].item(), 1.)
        self.assertEqual(s["outer"]["cq_hi"].item(), 0.)
        self.assertEqual(s["outer"]["cq_lo"].item(), 0.)
        self.assertEqual(obj.diagnostics["cq"]["duplicate_entrant_slots_matching_short"], 1)
        self.assertEqual(obj.diagnostics["cq"]["short_top_distinct_token_ties"], 1)
        self.assertEqual(obj.diagnostics["cross_cell_tokens"], 0)
        self.assertTrue(_status([s])["ce-cq_hi"]["certified_sharp"])
        self.assertEqual(json.loads(json.dumps(obj.diagnostics)), obj.diagnostics)

    def test_grade_disagreement_and_nominal_ties(self):
        z = dummy([0]*4, [0, 1, 1, 0], [0, 1, 0, 2], width=2)
        s = z.solve(0.)
        self.assertEqual(z.diagnostics["ce"]["rows_with_inconsistent_duplicate_grades"], 1)
        self.assertEqual(s["slot_free_ties"]["ce_hi"].item(), 1.)
        self.assertEqual(s["token_free_ties"]["ce_hi"].item(), 0.)
        self.assertEqual(s["token_free_ties"]["ce_lo"].item(), -1.)
        self.assertEqual(s["outer"]["ce_lo"].item(), 0.)
        self.assertEqual(s["outer"]["ce_hi"].item(), 0.)
        # At exact contact the later entrant cannot replace an earlier winner.
        obj = dummy([1., 0.], [0., 1.], [0, 1])
        self.assertEqual(obj.solve(.5)["outer"]["cq_hi"].item(), 0.)
        self.assertEqual(obj.solve(.5)["token_free_ties"]["cq_hi"].item(), 1.)
        self.assertEqual(obj.solve(np.nextafter(.5, 1.))["outer"]["cq_hi"].item(), 1.)
        self.assertEqual(obj.solve(np.nextafter(.5, 0.))["token_free_ties"]["cq_hi"].item(), 0.)
        # Allow real perturbations smaller than one ulp at the score value.
        tiny = np.nextafter(0., 1.)
        self.assertEqual(1.+tiny, 1.)
        self.assertEqual(dummy([1., 1.], [0., 1.], [0, 1]).solve(tiny)["outer"]["cq_hi"].item(), 1.)

    def test_joint_attainment_can_require_interior(self):
        # Reader 1 needs to beat reader 0 strictly. Reader 2 must then beat
        # reader 1 strictly. All three intervals are [-1,1], so using just
        # endpoints cannot achieve this. A middle score of zero suffices.
        z = dummy([0., 0., 0.], [0., 1., 0.], [0, 1, 2], width=2)
        s = z.solve(1.)
        self.assertEqual(s["outer"]["ce_lo"].item(), -1.)
        self.assertEqual(s["outer"]["ce_hi"].item(), 0.)

    def test_cross_arm_coupling_and_smaller_cap(self):
        b = dummy([1., 0.], [0., 1.], [32, 49], linked=True)
        self.assertEqual(b.diagnostics["cross_condition_tokens"], 2)
        self.assertEqual(b.diagnostics["cross_question_tokens"], 0)
        s = b.solve({"cq": .5, "ce": 1.})
        self.assertEqual(s["outer"]["ce_hi"].item(), 0.)
        self.assertEqual(s["slot_fixed"]["ce_hi"].item(), 1.)
        s = b.solve(1.)
        # Identical score inputs imply identical actions in both arms for
        # every actual perturbation. The outer relaxation is deliberately loose.
        self.assertEqual(s["outer"]["ce-cq_hi"].item(), 1.)
        self.assertEqual(s["inner"]["ce-cq_hi"].item(), 0.)
        self.assertFalse(_status([s])["ce-cq_hi"]["certified_sharp"])
        self.assertTrue(all(v["certified_sharp"] for v in _status([b.solve(0.)]).values()))

    def test_cross_question_bounds(self):
        # The sign of the gain reverses across rows even though the input
        # scores move in lockstep. Any common perturbation yields zero mean.
        b = dummy([[0., 0.], [0., 0.]], [[0., 1.], [1., 0.]], [[0, 1], [0, 1]])
        self.assertEqual(b.diagnostics["cross_question_tokens"], 4)
        self.assertEqual(b.diagnostics["cross_condition_tokens"], 0)
        s = b.solve(.5)
        self.assertEqual(s["outer"]["cq_hi"].mean(), .5)
        self.assertEqual(s["inner"]["cq_hi"].mean(), 0.)
        self.assertEqual(s["outer"]["cq_lo"].mean(), -.5)
        self.assertEqual(s["inner"]["cq_lo"].mean(), 0.)
        # Check weighted bounds on both arms simultaneously for all weak
        # orders of three shared inputs. One token occurs in every node.
        ids = {"cq": np.array([[0, 1], [1, 0]]), "ce": np.array([[2, 1], [0, 2]])}
        y = np.array([[0., 1.], [1., 0.]])
        scores = {k: np.zeros_like(y) for k in ids}
        z = Shared(scores, ids, y, 1).solve(.5)
        for weights in ((1, 1), (1, 2), (3, 1)):
            means = []
            for values in product(range(-2, 3), repeat=3):
                total = 0.
                for k, sign in (("cq", -1), ("ce", 1)):
                    idx = np.array(values)[ids[k]].argmax(axis=1)
                    total += sign * np.dot(weights, y[np.arange(2), idx]-y[:, 0])
                means.append(total)
            self.assertLessEqual(np.dot(weights, z["outer"]["ce-cq_lo"]), min(means))
            self.assertLessEqual(min(means), np.dot(weights, z["inner"]["ce-cq_lo"]))
            self.assertGreaterEqual(np.dot(weights, z["outer"]["ce-cq_hi"]), max(means))
            self.assertGreaterEqual(max(means), np.dot(weights, z["inner"]["ce-cq_hi"]))

    def test_equal_judge_average(self):
        x = dummy([0., 0.], [1., 0.], [0, 1]).solve(.25)
        y = dummy([0., 0.], [1., 0.], [0, 0]).solve(.25)
        z = _mean([x, y, y])
        self.assertEqual(z["outer"]["ce_lo"].item(), float(Fraction(-1, 3)))
        self.assertEqual(z["outer"]["ce-cq_hi"].item(), float(Fraction(1, 3)))

    def test_invalid(self):
        for x, y, refs in [([1., 2.], [1., 0.], [0, 0]), ([1., 1.], [1., 2.], [0, 1]),
                           ([1., 1.], [1., 0.], [0, -1]), ([1., 1.], [1., 0.], [0]),
                           ([np.nan, 1.], [1., 0.], [0, 1])]:
            with self.assertRaises(ValueError):
                dummy(x, y, refs)
        for bad in (-1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                dummy([0., 0.], [1., 0.], [0, 1]).solve(bad)


if __name__ == "__main__":
    unittest.main()
