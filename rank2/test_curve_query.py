"""Synthetic oracle checks. Run python3 -B -m unittest rank2.test_curve_query."""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from random import Random
import unittest

from rank2.curve_query import (
    CurveQuery, cutoffs, disagreement, evaluate, expected_calls, two_round_plan,
    witness_bound,
)


def utility(y, s, k):
    ans = Fraction()
    for sample in combinations(range(len(y)), k):
        best = max(s[i] for i in sample)
        ties = [y[i] for i in sample if s[i] == best]
        ans += Fraction(sum(ties), len(ties))
    return ans/comb(len(y), k)


def extremes(y, s, k, ids):
    return tuple(utility(y, [z if i in ids else (10 if y[i] == g else -10)
                             for i, z in enumerate(s)], k) for g in (0, 1))


def shortest_prefix(y, s, k, error):
    ids = [[i for i, v in enumerate(y) if v == g] for g in (0, 1)]
    n = len(y)
    for length in range(n+1):
        for i in range(max(0, length-len(ids[1])), min(length, len(ids[0]))+1):
            lo, hi = extremes(y, s, k, ids[0][:i]+ids[1][:length-i])
            if hi-lo <= 2*error:
                return length


def brute_disagreement(y, a, b, k):
    diff = count = 0
    for subset in combinations(range(len(y)), k):
        for priority in permutations(subset):
            # max() returns the first tied maximizer.
            left = max(priority, key=a.__getitem__)
            right = max(priority, key=b.__getitem__)
            diff += y[left] != y[right]
            count += 1
    return Fraction(diff, count)


class CurveTest(unittest.TestCase):
    def test_exact_and_partial_transcripts(self):
        for positives in range(5):
            y = (1,)*positives + (0,)*(4-positives)
            for s in product(range(3), repeat=4):
                for k in range(1, 5):
                    state = CurveQuery(y, k)
                    while True:
                        lo, hi = state.intervals()[k]
                        self.assertEqual((lo, hi), extremes(y, s, k, state.queried))
                        i = state.next_id()
                        if i is None:
                            break
                        state.observe(s[i])
                    self.assertEqual(lo, hi)
                    self.assertEqual(lo, utility(y, s, k))
                    self.assertEqual(len(state.queried), shortest_prefix(y, s, k, 0))
                    if k > 1:
                        for j in range(k, 5):
                            self.assertEqual(utility(y, s, j),
                                             utility(y, state.completion(), j))

    def test_uniform_call_law(self):
        y = (1,)*4+(0,)*2
        for s in [(4, 1, 5, 3, 2, 1), (3, 3, 3, 3, 1, 1),
                  (4, 4, 4, 2, 4, 3), (0, 0, 0, 0, 1, 2)]:
            for k in range(1, 7):
                costs = []
                for a in permutations(range(4)):
                    for b in permutations((4, 5)):
                        q = evaluate(y, s.__getitem__, k, order=a+b)
                        costs.append(len(q.queried))
                self.assertEqual(expected_calls(y, s, k), Fraction(sum(costs), len(costs)))
                if k > 1:
                    self.assertGreaterEqual(min(costs), 6-k+2)

    def test_tolerance(self):
        rng = Random(562)
        for _ in range(75):
            n = rng.randint(3, 6)
            y = tuple(rng.randrange(2) for _ in range(n))
            s = rng.sample(range(n), n)
            for k in range(2, n+1):
                error = Fraction(k*(k-1), 3*n*(n-1))
                q = evaluate(y, s.__getitem__, k, error=error)
                self.assertLessEqual(abs(utility(y, s, k)-q.estimates()[k]), error)
                self.assertEqual(len(q.queried), shortest_prefix(y, s, k, error))
        # Equality at the threshold and mixed ties can both break optimality.
        for y, s, k, err in [
            ((0, 0, 0, 1, 1), (1, 2, 4, 3, 0), 3, Fraction(3, 20)),
            ((0, 0, 1, 1), (0, 0, 0, 1), 4, Fraction(1, 3)),
        ]:
            q = evaluate(y, s.__getitem__, k, error=err)
            self.assertGreater(len(q.queried), shortest_prefix(y, s, k, err))
        self.assertEqual(witness_bound(32, 16, Fraction(1, 200)), 6)

    def test_multiplicities_and_two(self):
        labels = (0, 1, 1, 0)
        copies = (1, 3, 2, 1)
        ids = [i for i, c in enumerate(copies) for _ in range(c)]
        y = [labels[i] for i in ids]
        for s in product(range(2), repeat=4):
            raw = [s[i] for i in ids]
            for k in range(1, 8):
                q = evaluate(labels, s.__getitem__, k, copies=copies)
                self.assertEqual(q.estimates()[k], utility(y, raw, k))
            for err in (Fraction(1, 8), Fraction(1, 12), Fraction(1, 20)):
                q = evaluate(labels, s.__getitem__, 2, copies=copies, error=err)
                least = min(len(obs) for obs in
                            (set(a) for n in range(5) for a in combinations(range(4), n))
                            if 10-sum(copies[i]*copies[j] for i in obs for j in obs
                                      if labels[i] > labels[j]) <= 42*err)
                self.assertEqual(len(q.queried), least)

    def test_shared_slate_and_priority(self):
        rng = Random(132)
        for _ in range(48):
            n = rng.randint(2, 6)
            y = tuple(rng.randrange(2) for _ in range(n))
            a, b = [[rng.randrange(3) for _ in range(n)] for _ in range(2)]
            for k in range(1, n+1):
                truth = brute_disagreement(y, a, b, k)
                self.assertEqual(truth, disagreement(y, a, b, k))
                z = [evaluate(y, s.__getitem__, k).completion() for s in (a, b)]
                self.assertEqual(truth, disagreement(y, *z, k))

    def test_round_guarantees(self):
        for n in range(2, 9):
            for h in range(1, n):
                sizes = (n-1, n)
                plan = two_round_plan(sizes, h)
                self.assertEqual(sum(plan.values()), 1)
                for g, m in enumerate(sizes):
                    for j in range(h, m):
                        saving = sum((m-i)*p for (grade, i), p in plan.items()
                                     if grade == g and i >= j)
                        self.assertEqual(saving, (m-j)*plan[1, n-1])
                for rho in (Fraction(1, 2), Fraction(3, 4), Fraction(1)):
                    ends = cutoffs(n, h, rho)
                    def enough(cuts):
                        return all(n-next(c for c in cuts if c >= j) >= rho*(n-j)
                                   for j in range(h, n+1))
                    self.assertTrue(enough(ends))
                    for candidate in combinations(range(h, n), len(ends)-2):
                        self.assertFalse(enough(candidate+(n,)))

    def test_all_sizes_and_input_checks(self):
        y = (0, 0, 1, 1)
        s = (1, 1, 2, 3)
        q = evaluate(y, s.__getitem__)
        self.assertEqual(q.estimates(), {k: utility(y, s, k) for k in range(1, 5)})
        self.assertEqual(len(q.queried), 4)
        self.assertRaises(ValueError, CurveQuery, y, [0])
        self.assertRaises(ValueError, CurveQuery, y, [5])
        self.assertRaises(ValueError, CurveQuery, y, 2, copies=[0]*4)
        self.assertRaises(ValueError, evaluate, y, lambda _: float("nan"), 3)


if __name__ == "__main__":
    unittest.main()
