"""Synthetic checks for exact_grade.py. Run python3 -m unittest rank2.test_exact_grade."""

import unittest
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb

from rank2.exact_grade import (
    GradeQuery, disagreement, evaluate, exchangeable_calls, expected_calls,
    partition, possible_winners, savings_fraction, two_round_mix,
)


def direct(y, s, priority):
    top = [i for i in range(len(y)) if s[i] == max(s)]
    if priority is None:
        return F(sum(y[i] for i in top), len(top))
    return F(next(y[i] for i in priority if i in top))


def run(y, s, **kwargs):
    seen = []

    def fetch(ids):
        assert ids and all(i not in seen for i in ids) and len(set(ids)) == len(ids)
        seen.extend(ids)
        return [s[i] for i in ids]

    result = evaluate(y, fetch, **kwargs)
    assert result.calls == len(seen)
    assert tuple(seen) == sum(result.batches, ())
    return result


def assignments(y, s):
    slots = [[i for i, x in enumerate(y) if x == g] for g in (0, 1)]
    for left, right in product(*(permutations(ids) for ids in slots)):
        assigned = list(s)
        for i, j in zip(slots[0] + slots[1], left + right):
            assigned[i] = s[j]
        yield tuple(assigned)


def min_sequential(y, s, priority):
    """Independent finite Bellman calculation over all adaptive slot choices.

    Average over a known distribution of score placements. A leaf is allowed
    only when *all unrestricted completions* give the same answer.
    """
    pools = [Counter(s[i] for i, label in enumerate(y) if label == g) for g in (0, 1)]

    @lru_cache(None)
    def solve(seen):
        available = [i for i, x in enumerate(seen) if x is None]
        grades = {y[i] for i in available}
        if len(available) != len(y):
            grades.add(direct(y, tuple(-1 if x is None else x for x in seen), priority))
        if len(grades) == 1:
            return F()
        choices = []
        for i in available:
            unseen = pools[y[i]] - Counter(x for j, x in enumerate(seen)
                                            if x is not None and y[j] == y[i])
            value = sum(c * solve(seen[:i] + (x,) + seen[i+1:]) for x, c in unseen.items())
            choices.append(1 + value / sum(unseen.values()))
        return min(choices)

    return solve((None,) * len(y))


class ExactGradeTest(unittest.TestCase):
    def test_exhaustive_small_lists(self):
        # All binary labels, all ternary scores through length three, every
        # fixed priority, integrated ties and all independent query orders.
        for n in range(1, 4):
            orders = list(permutations(range(n)))
            for y, s in product(product(range(2), repeat=n), product(range(3), repeat=n)):
                for priority in [None] + orders:
                    truth = direct(y, s, priority)
                    costs = []
                    for order in orders:
                        got = run(y, s, priority=priority, order=order)
                        self.assertEqual(got.grade, truth)
                        costs.append(got.calls)
                        self.assertEqual(got.rounds, max(0, got.calls-1))
                        if 0 < truth < 1:
                            self.assertEqual(got.calls, n)
                            self.assertEqual(got.mixed_top,
                                             tuple(i for i, v in enumerate(s) if v == max(s)))
                    self.assertEqual(F(sum(costs), len(costs)),
                                     expected_calls(y, s, priority=priority))

    def test_exhaustive_blocked(self):
        for y, s in product(product(range(2), repeat=4), repeat=2):
            blocks = tuple(partition(y.count(g), 2) for g in (0, 1))
            for priority in [None, (3, 0, 2, 1)]:
                total = 0
                for order in permutations(range(4)):
                    got = run(y, s, priority=priority, order=order, blocks=blocks)
                    self.assertEqual(got.grade, direct(y, s, priority))
                    total += got.calls
                    self.assertLessEqual(got.rounds, 3)
                self.assertEqual(F(total, 24), expected_calls(y, s, priority=priority,
                                                              blocks=blocks))

    def test_sharp_sequential_average_with_public_priorities(self):
        # Interleaved grades and hidden repeated scores. The Bellman solver
        # also tries adaptive orders informed by all previously seen scores.
        for y in ((0, 1, 0, 1), (0, 0, 0, 1)):
            priorities = [None, tuple(range(4)), (2, 1, 3, 0), (3, 2, 1, 0)]
            # One representative for each pair of multisets.
            for s in product(range(3), repeat=4):
                if any(s[i] > s[j] for i, j in combinations(range(4), 2) if y[i] == y[j]):
                    continue
                for priority in priorities:
                    measured = [run(y, a, priority=priority).calls for a in assignments(y, s)]
                    bound = exchangeable_calls(y, s, priority=priority)
                    self.assertEqual(F(sum(measured), len(measured)), bound)
                    self.assertEqual(bound, min_sequential(y, s, priority))

    def test_priority_order_matters(self):
        y = (1, 0, 1, 1)
        scores = (2, 2, 2, 2)
        priority = (0, 1, 2, 3)
        self.assertEqual(exchangeable_calls(y, scores, priority=priority), 2)
        self.assertEqual(expected_calls(y, scores, priority=priority), 3)
        self.assertEqual(run(y, scores, priority=priority).calls, 2)
        self.assertEqual(run(y, scores, priority=priority, order=(3, 2, 1, 0)).calls, 4)
        integrated = run(y, scores)
        self.assertEqual(integrated.grade, F(3, 4))
        self.assertEqual(integrated.calls, 4)

    def test_ordered_blocks_with_ties(self):
        y = (1, 0, 1, 0, 1, 0)
        priority = (1, 0, 2, 5, 3, 4)
        for scores in ((0, 2, 2, 1, 2, 0), (1, 2, 0, 2, 2, 1), (3, 3, 3, 3, 3, 3)):
            for blocks in (((2, 1), (1, 2)), ((3,), (1, 1, 1))):
                trials = [run(y, s, priority=priority, blocks=blocks).calls
                          for s in assignments(y, scores)]
                self.assertEqual(F(sum(trials), len(trials)),
                                 exchangeable_calls(y, scores, priority=priority, blocks=blocks))

    def test_common_order_joint_moment(self):
        for y in product((0, 1), repeat=4):
            all_scores = list(product((0, 1), repeat=4))
            one = {s: run(y, s) for s in all_scores}
            grades = {s: [direct(y, s, p) for p in permutations(range(4))] for s in all_scores}
            for a, b in product(all_scores, repeat=2):
                expected = F(sum(x != z for x, z in zip(grades[a], grades[b])), 24)
                self.assertEqual(disagreement(one[a], one[b]), expected)

    def test_intermediate_intervals(self):
        y = (1, 1, 0, 1, 0)
        for s in product((0, 1), repeat=5):
            for priority in (None, (2, 1, 4, 0, 3)):
                q = GradeQuery(y, priority=priority)
                seen = set()
                while True:
                    unknown = sorted(set(range(5)) - seen)
                    vals = []
                    for fill in product((-1, 0, 1, 2), repeat=len(unknown)):
                        candidate = list(s)
                        for i, x in zip(unknown, fill):
                            candidate[i] = x
                        vals.append(direct(y, candidate, priority))
                    self.assertEqual(q.interval(), (min(vals), max(vals)))
                    ids = q.next_batch()
                    if not ids:
                        break
                    q.observe(s[i] for i in ids)
                    seen.update(ids)
                self.assertEqual(q.result().grade, direct(y, s, priority))

    def test_winner_across_models(self):
        endpoints = [(a, b) for a in range(4) for b in range(a, 4)]
        for intervals in product(endpoints, repeat=3):
            full = {max(range(3), key=lambda j: (scores[j], -j))
                    for scores in product(*(range(a, b+1) for a, b in intervals))}
            self.assertEqual(possible_winners(intervals), tuple(sorted(full)))

    def test_round_guarantees_and_sharpness(self):
        # Exact expectation over all marked subsets. Worst ratio attained
        # with one decisive response, including unequal block sizes.
        for n in range(2, 11):
            for pieces in range(1, n+1):
                chunks = partition(n, pieces)
                ends = []
                for count in chunks:
                    ends += [len(ends) + count]*count
                ratios = []
                for b in range(1, n+1):
                    positions = [min(marked) for marked in combinations(range(n), b)]
                    full = sum(n-1-j for j in positions)
                    batched = sum(n-ends[j] for j in positions)
                    ratios.append(F(batched, full))
                self.assertEqual(min(ratios), ratios[0])
                self.assertEqual(min(ratios), savings_fraction(n, pieces))
                if pieces == 2:
                    best_two = max(F(2*k*(n-k), n*(n-1)) for k in range(n+1))
                    self.assertEqual(best_two, min(ratios))

    def test_two_round_mix(self):
        for n0, n1 in product(range(1, 12), repeat=2):
            p0, p1, value = two_round_mix(n0, n1)
            self.assertEqual(p0+p1, 1)
            self.assertGreaterEqual(value, F(1, 4))
            for n, p in ((n0, p0), (n1, p1)):
                if n > 1:
                    self.assertEqual(value, p*savings_fraction(n, 2))
        y = (0, 0, 0, 1, 1, 1, 1)
        for s in product(range(2), repeat=7):
            for k in range(1, 5):
                blocks = ((3,), (k, 4-k) if k < 4 else (4,))
                output = run(y, s, blocks=blocks)
                self.assertLessEqual(output.rounds, 2)
                self.assertEqual(output.grade, direct(y, s, None))
                b = sum(value > max(s[:3]) for value in s[3:])
                savings = (4-k) * (1 - F(comb(4-b, k), comb(4, k)))
                self.assertEqual(expected_calls(y, s, blocks=blocks), 7-savings)

    def test_homogeneous_and_malformed(self):
        for g in (0, 1):
            r = evaluate([g]*19, lambda _: self.fail("homogeneous call"))
            self.assertEqual((r.grade, r.calls, r.rounds), (g, 0, 0))
        for y in ([], [1, 0, 2], [0.5]):
            with self.assertRaises(ValueError):
                GradeQuery(y)
        for kwargs in (dict(priority=(0, 0)), dict(order=(1,)),
                       dict(blocks=((0, 1), (1,))), dict(blocks=((), (1,)))):
            with self.assertRaises(ValueError):
                GradeQuery((1, 0), **kwargs)
        q = GradeQuery((1, 0))
        with self.assertRaises(RuntimeError):
            q.result()
        for values in ([1], [float("nan"), 0], [1, float("inf")]):
            with self.assertRaises(ValueError):
                q.observe(values)
        q.observe([2**61, 2**61+1])
        self.assertEqual(q.result().grade, 1)
        with self.assertRaises(RuntimeError):
            q.observe([1])
        with self.assertRaises(ValueError):
            possible_winners([(2, 1)])
        with self.assertRaises(ValueError):
            disagreement(q.result(), run((1, 0), (0, 1), priority=(0, 1)))


if __name__ == "__main__":
    unittest.main()
