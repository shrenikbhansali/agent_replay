"""Tiny synthetic checks for reporting_audit.md. All arithmetic is rational."""

from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb
import unittest


def dot(v, w):
    assert len(v) == len(w)
    return sum(x * y for x, y in zip(v, w))


def diff(v, w):
    return tuple(x - y for x, y in zip(v, w))


def rotate(v, j):
    return v[j:] + v[:j]


def weights(t, k):
    return tuple(Q(comb(t - i, k - 1), comb(t, k)) for i in range(1, t + 1))


def support(v):
    t = len(v)
    words = (tuple(int(i in chosen) for i in range(t))
             for chosen in combinations(range(t), t // 2))
    return max(dot(v, diff(y, rotate(y, j))) for y in words for j in range(t))


def labeled_orders(word, shift):
    """Give each pass/fail a permanent label in order of initial appearance."""
    t = len(word)
    labels = {1: iter(range(t // 2)), 0: iter(range(t // 2, t))}
    order = tuple(next(labels[int(a)]) for a in word)
    return tuple(tuple(t - ids.index(i) for i in range(t))
                 for ids in (order, rotate(order, shift)))


def credits(scores):
    """Total over each perfect matching. Labels 0..p-1 are passes."""
    p = len(scores) // 2
    return tuple(sum(int(scores[i] > scores[j]) + Q(scores[i] == scores[j], 2)
                     for i, j in enumerate(perm))
                 for perm in permutations(range(p, 2 * p)))


def profile(s):
    p = len(s) // 2
    return tuple(Q(s[:p].count(z), s.count(z)) for z in sorted(s, reverse=True))


def verify_files(rows):
    deltas = [diff(credits(a), credits(b)) for a, b in rows]
    assert all(len(set(d)) == 1 for d in deltas)
    assert sum(d[0] for d in deltas) == 0
    gaps = [diff(profile(a), profile(b)) for a, b in rows]
    return tuple(Q(sum(col), len(rows)) for col in zip(*gaps))


class Audit(unittest.TestCase):
    def test_strict_gain(self):
        w = [weights(6, k) for k in range(1, 5)]
        d = tuple(Q(a, 5) for a in (4, -5, -5, 5, 5, -4))
        self.assertEqual([dot(v, d) for v in w], [0, 0, 0, Q(1, 5)])
        v = tuple(i + Q(2, 3) * j - Q(16, 9) * k for i, j, k in zip(w[3], w[1], w[2]))
        self.assertEqual(sum(map(abs, v)), Q(1, 5))
        rows = [labeled_orders(s, 2) for s in ("100110", "010110")]
        gap = verify_files(rows)
        self.assertEqual([dot(v, gap) for v in w], [0, 0, 0, Q(2, 15)])
        v = tuple(i + Q(7, 6) * j - 2 * k for i, j, k in zip(w[3], w[1], w[2]))
        self.assertEqual(support(v), Q(2, 15))
        cuts = [diff(profile(s), profile(t)) for s, t in rows]
        for e in (Q(0), Q(1, 20000), Q(3, 80)):
            dd = tuple(x + e * Q(h, 3) for x, h in zip(d, (16, 0, 0, -40, 0, 24)))
            self.assertLessEqual(max(map(abs, dd)), 1)
            self.assertEqual([dot(v, dd) for v in w],
                             [0, 0, 2*e, Q(1, 5) + Q(32, 9)*e])
            p = Q(1, 2) + 10*e
            dg = tuple(p*x + (1-p)*y for x, y in zip(*cuts))
            self.assertEqual([dot(v, dg) for v in w], [0, 0, 2*e, Q(2, 15) + 4*e])

    def test_tied_counterexample(self):
        a = labeled_orders("110001", 3)
        b = ((3, 1, 1, 3, 2, 2), (2, 3, 3, 3, 1, 1))
        gap = verify_files([a] * 3 + [b] * 2)
        self.assertEqual([dot(weights(6, k), gap) for k in (1, 2)], [0, 0])
        v = (-2, -1, -3, -2, -1, 0)
        self.assertEqual(support(v), 3)
        self.assertEqual(dot(v, gap), Q(16, 5))

    def test_two_budget_equivalence(self):
        for t in range(4, 24, 2):
            m = t // 4
            h = (1,) * m + (0,) * ((t // 2) % 2) + (-1,) * m
            d = h + h[::-1]
            self.assertEqual(rotate(d, t // 2), tuple(-v for v in d))
            self.assertEqual([dot(weights(t, k), d) for k in (1, 2)], [0, 0])
            for k in range(3, t + 1):
                w = weights(t, k)
                l, r = m, t - m - 1
                v = tuple(w[i] - w[l] - Q(i-l, r-l) * (w[r]-w[l]) for i in range(t))
                self.assertEqual(dot(w, d), sum(map(abs, v)))

    def test_randomized_action(self):
        width = Q(1, 4)
        for j in (2, 3, 4):
            for c in product((Q(1, 4), Q(3, 8), Q(5, 8)), repeat=j):
                c = sorted(c, reverse=True)
                tau = max((sum(c[:i]) - width) / i for i in range(1, j + 1))
                p = tuple(max(0, a - tau) / width for a in c)
                self.assertEqual(sum(p), 1)
                regret = max(max(u) - dot(u, p) for u in
                             product(*((a - width / 2, a + width / 2) for a in c)))
                bound = width * Q(j - 1, j)
                self.assertLessEqual(regret, bound)
                if c[0] == c[-1]:
                    self.assertEqual(regret, bound)


if __name__ == "__main__":
    unittest.main()
