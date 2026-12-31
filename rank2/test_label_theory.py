"""Synthetic exact checks for the fixed-label design note."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import ceil, comb
from unittest import TestCase, main


@lru_cache(None)
def w(t, k, r):
    return Q(comb(t-r, k-1), comb(t, k))


@lru_cache(None)
def g(t, r, s):
    return max(w(t, k, r)-w(t, k, s) for k in range(2, t+1))


def extreme(t, j):
    return sum(g(t, ceil(i/j), t+1-ceil((t+1-i)/j)) for i in range(1, t+1))


def sign_changes(x):
    signs = [v > 0 for v in x if v]
    return sum(u != v for u, v in zip(signs, signs[1:]))


def pivotal(p):
    """Exhaust the randomization, always pivoting on the first two free slots."""
    todo = [(list(p), Q(1))]
    law = defaultdict(Q)
    while todo:
        vals, prob = todo.pop()
        free = [i for i, v in enumerate(vals) if 0 < v < 1]
        if not free:
            law[tuple(vals)] += prob
            continue
        i, j = free[:2]
        plus = min(1-vals[i], vals[j])
        minus = min(vals[i], 1-vals[j])
        for step, chance in ((plus, minus/(plus+minus)), (-minus, plus/(plus+minus))):
            trial = vals.copy()
            trial[i] += step
            trial[j] -= step
            todo.append((trial, prob*chance))
    return law


def clipped(a, p):
    vals = [(abs(v)*(1-u), u) for v, u in zip(a, p)]
    high = vals
    while True:
        tau = sum(v for v, _ in high)/(1+sum(u for _, u in high)) if high else Q(0)
        reduced = [(v, u) for v, u in high if v > tau*u]
        if reduced == high:
            break
        high = reduced
    d = [min(abs(v)*(1-u), u*tau)*(1 if v >= 0 else -1) for v, u in zip(a, p)]
    coef = [v+b/u if u else 0 for v, b, u in zip(a, d, p)]
    gamma = sum(v*v*(1-u) for v, u in zip(a, p))+tau*tau
    gamma += sum(b*b/u for b, u in zip(d, p) if u)
    return coef, gamma, tau


class LabelTheory(TestCase):
    def test_interval_turns_and_two_anchor_inequality(self):
        for t in range(3, 8):
            terms = []
            for u, v in combinations_with_replacement(range(1, t+1), 2):
                terms.append([sum(w(t, k, j) for j in range(u, v+1))/(v-u+1)
                              for k in range(2, t+1)])
            for x, y in combinations(terms, 2):
                f = {k: (x[k-2]-y[k-2])/(k*(k-1)) for k in range(2, t+1)}
                self.assertLessEqual(sign_changes(f.values()), 1)
                self.assertLessEqual(sign_changes(f[k+1]-f[k] for k in range(2, t)), 1)
                for r, s, k in combinations(range(2, t+1), 3):
                    self.assertLessEqual(abs(f[k])*(s-r), (k-r)*(abs(f[r])+abs(f[s])))
        self.assertEqual(w(4, 2, 3), sum(w(4, 2, r) for r in (2, 3, 4))/3)
        self.assertNotEqual(w(4, 3, 3), sum(w(4, 3, r) for r in (2, 3, 4))/3)

    def test_uncrossing_and_single_rank_peak(self):
        for t in range(2, 19):
            for r, s, u, v in combinations_with_replacement(range(1, t+1), 4):
                self.assertGreaterEqual(g(t, r, u)+g(t, s, v), g(t, r, v)+g(t, s, u))
            for r in range(1, t+1):
                opt = min(t, max(2, (t+1)//r))
                self.assertEqual(w(t, opt, r), max(w(t, k, r) for k in range(2, t+1)))

    def test_sharp_envelope_all_permutations(self):
        for t, j in ((2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4), (5, 2), (5, 3)):
            identity = tuple(range(1, t+1))
            orders = list(permutations(identity))
            def exposure(rest):
                return sum(g(t, min(r), max(r)) for r in zip(identity, *rest))
            actual = max(exposure(rest) for rest in product(orders, repeat=j-1))
            self.assertEqual(actual, extreme(t, j))
            if j >= t:
                self.assertEqual(actual, t)

    def test_hard_cap_and_variance(self):
        p = tuple(Q(i, 20) for i in (4, 7, 12, 17, 20))
        law = pivotal(p)
        self.assertEqual(sum(law.values()), 1)
        self.assertTrue(all(sum(z) == 3 for z in law))
        for i, v in enumerate(p):
            self.assertEqual(sum(q*z[i] for z, q in law.items()), v)
            for j in range(i):
                self.assertLessEqual(sum(q*z[i]*z[j] for z, q in law.items()), v*p[j])
        a = [Q(i, 12) for i in (4, -3, 1, 3, -5)]
        h = [v/u for v, u in zip(a, p)]
        upper = sum(v*v*(1-u)/u for v, u in zip(a, p))/2
        for x in product([Q(-1, 2), Q(1, 2)], repeat=len(a)):
            f = sum(v*y for v, y in zip(a, x))
            errors = {z: sum(i*c*y for i, c, y in zip(z, h, x))-f for z in law}
            self.assertEqual(sum(q*errors[z] for z, q in law.items()), 0)
            self.assertLessEqual(sum(q*errors[z]**2 for z, q in law.items()), upper)

    def test_clipped_estimator_mse(self):
        p = tuple(Q(i, 10) for i in (0, 1, 3, 7, 9))
        law = pivotal(p)
        a = [Q(i, 8) for i in (2, -5, 1, 3, -1)]
        h, gamma, tau = clipped(a, p)
        self.assertEqual(tau, sum(max(0, (1-u)*abs(v)-u*tau) for u, v in zip(p, a)))
        for x in product([Q(-1, 2), Q(1, 2)], repeat=len(a)):
            f = sum(v*y for v, y in zip(a, x))
            mse = sum(q*(sum(i*c*y for i, c, y in zip(z, h, x))-f)**2 for z, q in law.items())
            self.assertLessEqual(mse, gamma)

    def test_adaptive_orthogonality(self):
        vectors = []
        for y in product([-1, 1], repeat=5):
            seen = {0}
            seen.add(1 if y[0] > 0 else 3)
            seen.add(2 if sum(y[j] for j in seen) == 0 else 4)
            vectors.append([v if i in seen else 0 for i, v in enumerate(y)])
        for i, j in combinations(range(5), 2):
            self.assertEqual(sum(v[i]*v[j] for v in vectors), 0)

    def test_scale_isolation(self):
        for t in (128, 512, 4096):
            low, high = 0, 1
            while high <= t//4:
                k = t if high == 1 else ceil(3*t/high)
                own = Q(comb(t-low, k)-comb(t-high, k), comb(t, k))
                other = Q(comb(t-high, k), comb(t, k))
                self.assertGreater(own, Q(5, 6))
                self.assertGreater(2*own-1-other, Q(1, 2))
                low, high = high, high*32


if __name__ == '__main__':
    main()
