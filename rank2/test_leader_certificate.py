"""Independent small-instance checks for rank2.leader_certificate."""

import unittest
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from random import Random

from rank2.leader_certificate import (
    certifies, intervals, minimum_certificate, online, ratio_bound, verify,
)


def truth(labels, scores, priority):
    return tuple(sum(y[max(p, key=row.__getitem__)]
                     for y, row, p in zip(labels, model, priority)) for model in scores)


def leading(totals, k):
    return tuple(sorted(sorted(range(len(totals)), key=lambda j: -totals[j])[:k]))


def raw_cell_patterns(y, s, p, costs):
    # Enumerate all queried sets, explicitly vary every missing score between
    # two extreme values, and retain the cheapest set for each grade range.
    patterns = {}
    for bits in product((0, 1), repeat=len(y)):
        price = sum(c*b for c, b in zip(costs, bits))
        arrays = product(*[(score,) if b else (min(s)-1, max(s)+1)
                           for b, score in zip(bits, s)])
        grades = tuple(sorted({y[max(p, key=a.__getitem__)] for a in arrays}))
        patterns[grades] = min(price, patterns.get(grades, price))
    return tuple(patterns.items())


def brute(labels, scores, priority, costs, top, tol):
    """Optimize by enumerating observations and all their grade completions."""
    m, n = len(scores), len(labels)
    patterns = [raw_cell_patterns(y, model[r], priority[r], costs[j][r])
                for j, model in enumerate(scores) for r, y in enumerate(labels)]
    best = float("inf")
    for cells in product(*patterns):
        price = sum(c for _, c in cells)
        if price >= best:
            continue
        winners = None
        for outcome in product(*(v for v, _ in cells)):
            totals = tuple(sum(outcome[j*n:(j+1)*n]) for j in range(m))
            if tol is None:
                compatible = {leading(totals, top)}
            else:
                compatible = {(j,) for j in range(m) if totals[j] >= max(totals)-tol}
            winners = compatible if winners is None else winners & compatible
            if not winners:
                break
        if winners:
            best = price
    return best


def scores_for(y, desired):
    return tuple(tuple(tuple(int(grade == g) for grade in row)
                       for row, g in zip(y, model)) for model in desired)


class LeaderCertificateTest(unittest.TestCase):
    def check_minimum(self, labels, s, priority, costs, top=1, tol=None):
        sol = minimum_certificate(labels, s, priority=priority, costs=costs,
                                  top=top, tolerance=tol)
        self.assertEqual(sol.cost, brute(labels, s, priority, costs, top, tol))
        accessed = []

        def fetch(j, r, i):
            accessed.append((j, r, i))
            return s[j][r][i]

        self.assertTrue(verify(labels, len(s), sol, fetch, priority=priority, costs=costs))
        self.assertEqual(tuple(accessed), sol.queries)
        actual = truth(labels, s, priority)
        if tol is None:
            self.assertEqual(sol.members, leading(actual, top))
        else:
            self.assertGreaterEqual(actual[sol.members[0]], max(actual) - tol)

    def test_all_binary_two_by_two(self):
        y = ((0, 1), (1, 0))
        p = ((1, 0), (0, 1))
        costs = (((1, 3), (2, 1)), ((2, 4), (3, 1)))
        for bits in product((0, 1), repeat=4):
            s = scores_for(y, (bits[:2], bits[2:]))
            for tol in (None, 0, 1, 2):
                self.check_minimum(y, s, p, costs, tol=tol)

    def test_top_k_thresholds(self):
        y = ((0, 1), (0, 1))
        p = ((1, 0), (0, 1))
        prices = (((1, 3), (1, 4)), ((1, 4), (6, 1)), ((2, 1), (7, 1)))
        for bits in product((0, 1), repeat=6):
            s = scores_for(y, (bits[:2], bits[2:4], bits[4:]))
            for top in (1, 2, 3):
                self.check_minimum(y, s, p, prices, top=top)

    def test_mixed_sizes_and_arbitrary_raw_ties(self):
        rng = Random(9301)
        y = ((1, 0, 1, 0), (1, 0, 0), (1, 1))
        for _ in range(15):
            p = tuple(rng.sample(range(len(row)), len(row)) for row in y)
            s = tuple(tuple(rng.choices(range(3), k=len(row)) for row in y)
                      for _ in range(2))
            prices = tuple(tuple(rng.choices(range(1, 15), k=len(row)) for row in y)
                           for _ in range(2))
            for tol in (None, 0, 1):
                self.check_minimum(y, s, p, prices, tol=tol)

    def test_cheapest_witness_can_differ_from_maximum(self):
        y = [[1, 1, 0]]
        s = [[[7, 3, 2]], [[0, 1, 3]]]
        prices = [[[9, 1, 1]], [[5, 6, 7]]]
        cert = minimum_certificate(y, s, costs=prices)
        self.assertEqual(cert.cost, 2)
        self.assertEqual(set(cert.queries), {(0, 0, 1), (0, 0, 2)})

    def test_zero_tolerance_and_canonical_ties(self):
        y = [[0, 1]]
        s = [[[1, 0]], [[0, 1]], [[0, 1]]]
        self.assertEqual(minimum_certificate(y, s, tolerance=0).cost, 2)
        self.assertEqual(minimum_certificate(y, s).cost, 4)

    def test_linear_slope_and_tie_cost(self):
        # With a constant grade mix the optimum is at a feasible endpoint.
        rng = Random(8686)
        for p, f, m in ((1, 8, 3), (3, 3, 2), (4, 2, 5), (1, 2, 3)):
            n = 8
            y = [(1,)*p + (0,)*f]*n
            for _ in range(10):
                grades = [rng.choices([0, 1], k=n) for _ in range(m)]
                s = scores_for(y, grades)
                totals = list(map(sum, grades))
                w = totals.index(max(totals))
                left = max(total + (j < w) for j, total in enumerate(totals) if j != w)
                right = totals[w]
                cost = min(t*(f+1)+((m-1)*(n-t)+w)*(p+1) for t in (left, right))
                self.assertEqual(cost, minimum_certificate(y, s).cost)

    def run_online(self, y, s, priority, advice, share):
        m = len(s)
        seen = {}

        def fetch(j, r, i):
            self.assertNotIn((j, r, i), seen)
            seen[j, r, i] = s[j][r][i]
            return seen[j, r, i]

        out = online(y, m, fetch, priority=priority, advice=advice, share=share)
        self.assertEqual(out.queries, tuple(seen))
        self.assertEqual(out.intervals, intervals(y, m, seen, priority=priority))
        self.assertEqual((out.winner,), leading(truth(y, s, priority), 1))
        self.assertTrue(certifies(out.intervals, (out.winner,)))
        return out.calls

    def test_robust_rule_and_advice(self):
        rng = Random(6407)
        for _ in range(100):
            m, n, k = rng.randint(2, 6), rng.randint(1, 8), rng.randint(2, 8)
            passes = rng.randint(1, k-1) if rng.randrange(2) else None
            y = []
            for _ in range(n):
                count = passes if passes else rng.randint(1, k-1)
                y.append(rng.sample([1]*count+[0]*(k-count), k))
            priority = [rng.sample(range(k), k) for _ in range(n)]
            s = [[rng.choices(range(4), k=k) for _ in range(n)] for _ in range(m)]
            opt = minimum_certificate(y, s, priority=priority)
            spent = self.run_online(y, s, priority, (), 1)
            self.assertLessEqual(opt.cost, spent)
            self.assertLessEqual(spent, opt.cost*ratio_bound(n, m, k, passes=passes))
            share = rng.randint(1, 5)
            good = self.run_online(y, s, priority, opt.queries, share)
            self.assertLessEqual(good, opt.cost + (opt.cost-1)//share)
            hints = list(product(range(m), range(n), range(k)))
            rng.shuffle(hints)
            bad = self.run_online(y, s, priority, hints[:rng.randint(1, len(hints))], share)
            self.assertLessEqual(bad, (share+1)*spent)

    def test_exhaustive_robust_tiny(self):
        for y in (((1, 0, 0), (1, 1, 0)), ((1, 1, 0), (1, 1, 0))):
            priority = ((0, 1, 2), (2, 1, 0))
            for bits in product((0, 1), repeat=6):
                s = scores_for(y, (bits[:2], bits[2:4], bits[4:]))
                cost = minimum_certificate(y, s, priority=priority).cost
                paid = self.run_online(y, s, priority, (), 1)
                self.assertLessEqual(paid, cost*ratio_bound(2, 3, 3))

    def test_exact_deterministic_game(self):
        # Independent minimax DP. The adversary can conceal each grade up
        # to K calls. Enumerate every possible next cell and both outcomes.
        for n, m in ((1, 2), (1, 4), (2, 2), (2, 3), (3, 2)):
            for p, f in ((1, 1), (1, 2), (4, 1), (1, 5), (8, 1), (1, 10)):
                k = p+f
                rows = [(1,)*p + (0,)*f]*n
                @lru_cache(None)
                def worlds(state):
                    if -1 in state:
                        i = state.index(-1)
                        x, y = [worlds(state[:i]+(g,)+state[i+1:]) for g in (0, 1)]
                        return x[0] | y[0], min(x[1], y[1])
                    outcomes = [state[j*n:(j+1)*n] for j in range(m)]
                    winner = leading(tuple(map(sum, outcomes)), 1)[0]
                    opt = minimum_certificate(rows, scores_for(rows, outcomes))
                    return frozenset((winner,)), opt.cost

                @lru_cache(None)
                def game(state):
                    possible, cheapest = worlds(state)
                    if len(possible) == 1:
                        return Fraction(k*(len(state)-state.count(-1)), cheapest)
                    return min(max(game(state[:i]+(g,)+state[i+1:]) for g in (0, 1))
                               for i, bit in enumerate(state) if bit == -1)

                self.assertEqual(game((-1,)*(n*m)), ratio_bound(n, m, k, passes=p))

    def test_matching_adversarial_scalar_runs(self):
        # Each row's first grade to be exhausted gets a high score. The
        # final unseen slot can then determine either desired grade.
        def hidden(y, slots, desired, i):
            if len(slots)+1 == len(y):
                return 10 if y[i] == desired else -10
            remains = {y[t] for t in range(len(y)) if t not in slots and t != i}
            seen = {y[t] for t in range(len(y)) if t not in slots}
            return 5 if len(remains) < len(seen) else -len(slots)

        for n, m in ((1, 2), (1, 5), (3, 2), (2, 4), (5, 3)):
            for p, f in ((1, 1), (1, 8), (2, 2), (8, 1), (3, 4)):
                k = p+f
                y = [(1,)*p + (0,)*f]*n
                ratios = []
                for scenario in ('pass', 'fail', 'near', 'late'):
                    desired = [[int(scenario == 'pass' or
                                    (scenario == 'near' and r+1 < n) or
                                    (scenario == 'late' and j in (0, m-1) and r+1 == n))
                                for r in range(n)] for j in range(m)]
                    seen = [[{} for _ in range(n)] for _ in range(m)]
                    def fetch(j, r, i):
                        row = seen[j][r]
                        self.assertNotIn(i, row)
                        row[i] = hidden(y[r], row, desired[j][r], i)
                        return row[i]
                    result = online(y, m, fetch)
                    for j, r, i in product(range(m), range(n), range(k)):
                        if i not in seen[j][r]:
                            fetch(j, r, i)
                    opt = minimum_certificate(y, seen)
                    self.assertEqual(opt.members, (result.winner,))
                    ratios.append(Fraction(result.calls, opt.cost))
                self.assertEqual(max(ratios), ratio_bound(n, m, k, passes=p))

    def test_hidden_failure_lower_bounds(self):
        n = 3
        for p, f in ((1, 3), (3, 1)):
            k = p+f
            y = [[1]*p+[0]*f]*n
            priority = [tuple(range(k))]*n
            total = count = 0
            # Last model perfect, first model with one hidden failing row.
            for marked in product(range(p), repeat=n):
                ordinary = [[int(i == a) for i in range(p)]+[0]*f for a in marked]
                for hidden in range(n):
                    for fail_slot in range(f):
                        challenger = [row[:] for row in ordinary]
                        if p == 1:
                            challenger[hidden][p+fail_slot] = 2
                        else:
                            # Change only the hidden pass score. Use strict
                            # inequality against negatives, avoiding tie luck.
                            challenger[hidden][marked[hidden]] = -1
                            challenger = [[x if x == 1 else -1 for x in row[:p]]
                                          + [0]*f for row in challenger]
                        s = [challenger, ordinary]
                        score = lambda j, r, i: s[j][r][i]
                        run = online(y, 2, score, priority=priority)
                        self.assertEqual(run.winner, 1)
                        total += sum(j == 0 for j, _, _ in run.queries)
                        count += 1
            lower = Fraction(n*f+1, 2) if f > p else Fraction((n+1)*(p+1), 4)
            self.assertGreaterEqual(Fraction(total, count), lower)

    def test_free_cases_and_rejection(self):
        for y, m in (([[1, 1], [0]], 4), ([[1, 0]], 1)):
            s = [[[0]*len(r) for r in y] for _ in range(m)]
            c = minimum_certificate(y, s)
            no = lambda *_: self.fail("unnecessary call")
            self.assertEqual(c.cost, 0)
            self.assertTrue(verify(y, m, c, no))
            self.assertEqual(online(y, m, no).calls, 0)
        y = [[0, 1]]
        s = [[[0, 1]], [[1, 0]]]
        c = minimum_certificate(y, s)
        fetch = lambda j, r, i: s[j][r][i]
        for altered in (replace(c, cost=33), replace(c, threshold=1-c.threshold),
                        replace(c, queries=c.queries[:-1], cost=1),
                        replace(c, queries=c.queries*2, cost=4)):
            self.assertFalse(verify(y, 2, altered, fetch))
        self.assertFalse(verify(y, 2, c, lambda j, r, i: -fetch(j, r, i)))
        for kwargs in ({"top": 3}, {"tolerance": -1}, {"priority": [[1, 1]]},
                       {"costs": [[[0, 1]], [[1, 1]]]}):
            with self.assertRaises(ValueError):
                minimum_certificate(y, s, **kwargs)
        with self.assertRaises(ValueError):
            online(y, 2, fetch, advice=[(0, 0, 3)])
        with self.assertRaises(ValueError):
            online(y, 2, lambda *_: float("nan"))


if __name__ == "__main__":
    unittest.main()
