"""Synthetic checks for the finite-panel extensions in label_audit.md."""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import ceil, comb, exp, gcd, log, prod, sqrt
import unittest


@lru_cache(None)
def weight(t, k, r):
    return Fraction(comb(t - r, k - 1), comb(t, k))


@lru_cache(None)
def interval(t, a, b):
    return tuple(sum(weight(t, k, r) for r in range(a, b + 1)) / (b - a + 1)
                 for k in range(2, t + 1))


def variation(path):
    return sum(abs(x - y) for x, y in zip(path, (0,) + path))


def scaled_paths(t):
    """Use a common integer scale for all normalized tie paths at width t."""
    paths = [[Fraction(), Fraction()] + [x / (k * (k - 1))
              for k, x in enumerate(interval(t, a, b), start=2)]
             for a, b in combinations_with_replacement(range(1, t + 1), 2)]
    scale = 1
    for path in paths:
        for x in path:
            scale *= x.denominator // gcd(scale, x.denominator)
    return [tuple(int(x * scale) for x in path) for path in paths]


def clipped(row, p):
    v = [abs(a) * (1 - u) for a, u in zip(row, p)]
    active = list(range(len(row)))
    while True:
        tau = sum((v[i] for i in active), Fraction()) / (1 + sum(p[i] for i in active))
        smaller = [i for i in active if v[i] > p[i] * tau]
        if smaller == active:
            break
        active = smaller
    d = [min(x, u * tau) for x, u in zip(v, p)]
    coeff = [x / (u * tau) if u and tau else Fraction(y > 0)
             for x, y, u in zip(d, v, p)]
    c = tau**2 + sum(x*x/u for x, u in zip(d, p) if u)
    return d, coeff, c


class LabelAudit(unittest.TestCase):
    def test_stronger_anchor(self):
        for t in range(4, 11):
            paths = scaled_paths(t)
            for left, right in combinations(paths, 2):
                f = [abs(x - y) for x, y in zip(left, right)]
                for r, s, k in combinations(range(2, t + 1), 3):
                    self.assertLessEqual(f[k] * (s-r), (k-r) * f[s] + (k-s) * f[r])

    def test_raw_turns_and_variation(self):
        sharp = False
        for t in range(2, 13):
            slots = list(combinations_with_replacement(range(1, t + 1), 2))
            # Convert all tie paths to integer vectors on the same scale.
            paths = scaled_paths(t)
            for (i, left), (j, right) in combinations(enumerate(paths), 2):
                a, b = slots[i]
                c, d = slots[j]
                f = [k*(k-1)*(x-y) for k, (x, y) in enumerate(zip(left, right))][1:]
                signs = [x > y for x, y in zip(f, f[1:]) if x != y]
                turns = sum(u != v for u, v in zip(signs, signs[1:]))
                self.assertLessEqual(turns, 2 - int(f[-1] != 0))
                if (t, a, b, c, d) == (7, 2, 5, 3, 3):
                    self.assertEqual(turns, 2)
                    sharp = True
                for start in range(1, t):
                    peak = total = prev = 0
                    for y in f[start:]:
                        total += abs(y-prev)
                        peak = max(peak, abs(y))
                        self.assertLessEqual(total, 4*peak)
                        prev = y
        self.assertTrue(sharp)

    def test_all_tie_partitions_and_tail_cutoffs(self):
        for t in range(2, 10):
            for mask in range(1 << (t-1)):
                ends = [r for r in range(1, t) if mask & (1 << (r-1))] + [t]
                blocks = list(zip([1] + [r+1 for r in ends[:-1]], ends))
                for a, b in blocks:
                    self.assertLessEqual(variation(interval(t, a, b)) * b, 4)
                for h in range(t + 1):
                    k = max(2, ceil((t+1)/(h+1)))
                    tail = sum((b-a+1) * variation(interval(t, a, b)[k-2:])
                               for a, b in blocks if b > h)
                    self.assertLessEqual(tail, 4)
                s = 2
                while s <= t:
                    local = sum((b-a+1) * variation(interval(t, a, b)[s-2:2*s-2])
                                for a, b in blocks)
                    self.assertLessEqual(local, 4)
                    s *= 2

    def test_mirrored_lower_family(self):
        for t in list(range(2, 19)) + [64, 65, 93, 256, 257]:
            for b in range(1, t//2 + 1):
                k = min(t, ceil(3*t/b))
                c = [weight(t, k, h) - weight(t, k, t+1-h) for h in range(1, t//2+1)]
                self.assertGreaterEqual(min(c), 0)
                self.assertLessEqual(max(c) * b, 4)
                self.assertLessEqual(sum(c), 1)
                self.assertGreater(sum(c[:b]), Fraction(9, 10))
                block = sum(c[b//32:b])
                self.assertGreater(2*block - sum(c), Fraction(2, 3))

    def test_scale_count_and_census(self):
        for t, j in [(2, 2), (41, 3), (100, 61), (10**12, 2), (10**42, 77)]:
            for n, delta, alpha in product([1, 11, 50000, 10**11],
                                           [1/32, 1/1000, 1/10**6], [.05, .0001]):
                q0 = log(j/alpha)
                d0 = q0/delta**2
                u = 1 + max(0, log((t/j)*min(1, n/d0)))
                q = log(j*u/alpha)
                d = q/delta**2
                m = j//2
                size = t//(2*m)
                if u < 16:
                    self.assertLess(u*d, 29*d0)
                    continue
                first = ceil(64*d/n)
                self.assertGreaterEqual(log(size/first), u/2)
                length = 1
                while first*32**length <= size:
                    length += 1
                self.assertGreaterEqual(length, u/(2*log(32)))
                self.assertLessEqual(length, u)
                self.assertLessEqual(2*m*length*exp(-delta**2*n*first/2), alpha/4)

    def test_adaptive_likelihood_and_mse_bounds(self):
        # The last slot is never read. The first is always read. Two choices
        # depend adaptively on the observed signs. The unknown cube is binary.
        transcripts = []
        for y in product([-1, 1], repeat=6):
            j = 1 if y[0] > 0 else 2
            k = 3 if y[0] + y[j] == 2 else 4
            transcripts.append((y, {0, j, k}))
        p = [Fraction(sum(i in seen for _, seen in transcripts), len(transcripts))
             for i in range(6)]
        for row in [(3, -1, 8, -4, 5, 2), (1, -2, 1, -9, -4, 0),
                    (0, 0, 0, 0, 0, 1), (1, 0, 0, 0, 0, 0)]:
            d, u, cost = clipped(row, p)
            a = sum((1-x) * abs(v) * s for x, v, s in zip(p, row, u))
            b = sum(x*s*s for x, s in zip(p, u))
            w = sum((1-x)*v*v for x, v in zip(p, row))
            self.assertEqual(cost * (1+b), a*a)
            for x, v, h in zip(p, row, d):
                if x:
                    diff = (1-x)*v*v + h*h/x - x*(1-x)*(abs(v)+h/x)**2
                    self.assertEqual(diff, ((1-x)*abs(v)-h)**2)
            c = 1 / sqrt(1+b)
            totals = [0.0, 0.0]
            weighted = 0.0
            for y, seen in transcripts:
                laws = [prod(1+sgn*c*u[i]*y[i]*(1 if row[i] > 0 else -1)
                             for i in seen) for sgn in [-1, 1]]
                totals = [x+y for x, y in zip(totals, laws)]
                s = sum(abs(v)*u[i] for i, v in enumerate(row) if i not in seen)
                weighted += sqrt(prod(laws))*s
            for total in totals:
                self.assertAlmostEqual(total / len(transcripts), 1)
            self.assertGreaterEqual(weighted / len(transcripts) + 1e-12,
                                    exp(-0.5)*(a-sqrt(b*w)/2))

    def test_marginals_alone_are_insufficient(self):
        u = log(40)
        self.assertGreater(50, 2*sqrt(25*u) + 2*u/3)


if __name__ == '__main__':
    unittest.main()
