"""Synthetic majorization checks and a rational dual certificate evaluator."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import comb
import unittest


def w(t, k):
    return tuple(Q(comb(t-i, k-1), comb(t, k)) for i in range(1, t+1))


def dot(v, x):
    return sum(a*b for a, b in zip(v, x))


def rotate(x, c):
    return x[c:] + x[:c]


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y))


def words(t, p):
    return tuple(tuple(int(i in s) for i in range(t))
                 for s in combinations(range(t), p))


def top(v, p):
    return sum(sorted(v, reverse=True)[:p])


def rot_support(v, p):
    return max(top(sub(v, rotate(v, c)), p) for c in range(len(v)))


def coeff(x):
    """Only exact rational inputs or serialized decimals/fractions are allowed."""
    if not isinstance(x, (int, str, Q)):
        raise ValueError("use rational inputs")
    return Q(x)


def certificate(t, passes, k, a, eps, *, beta=None, b=0):
    """Return table residual center (None for files) and guaranteed radius.

    passes gives one fixed grade count per prompt. If beta is supplied, include
    all strict indexed reports with aggregate scale beta[r] on each grid-win
    count. b multiplies that report. Zero tolerance must be explicit.
    """
    assert t >= 1 and 1 <= k <= t and len(passes)
    assert all(isinstance(p, int) and 0 <= p <= t for p in passes)
    assert all(1 <= s <= t and coeff(eps[s]) >= 0 for s in a)
    v = w(t, k)
    for s, value in a.items():
        v = sub(v, tuple(coeff(value)*x for x in w(t, s)))
    penalty = sum(abs(coeff(a[s]))*coeff(eps[s]) for s in a)
    n = len(passes)
    if beta is None:
        assert coeff(b) == 0
        z = sorted(v, reverse=True)
        h = sum(sum(z[:p]) for p in passes)
        l = sum(sum(z[t-p:]) for p in passes)
        return Q(h+l, 2*n), Q(h-l, 2*n) + penalty
    assert len(beta) == n
    total = 0
    for p, beta_r in zip(passes, beta):
        u = tuple(x - coeff(b)*coeff(beta_r)*(t-i)
                  for i, x in enumerate(v, 1))
        total += rot_support(u, p)
    return None, Q(total, 2*n) + penalty


def column_sums(rows):
    return tuple(map(sum, zip(*rows)))


def majorized(x, c):
    a, b = sorted(x, reverse=True), sorted(c, reverse=True)
    return sum(x) == sum(c) and all(sum(a[:j]) <= sum(b[:j])
                                     for j in range(1, len(c)))


class Majorization(unittest.TestCase):
    def test_all_integer_columns_and_dual(self):
        for t, ps in [(3, [1]), (4, [0, 1, 2, 4]), (5, [1, 1, 3])]:
            n = len(ps)
            c = tuple(sum(p >= j for p in ps) for j in range(1, t+1))
            actual = {column_sums(M) for M in product(*(words(t, p) for p in ps))}
            predicted = {x for x in product(range(n+1), repeat=t) if majorized(x, c)}
            self.assertEqual(actual, predicted)
            for k in range(2, t+1):
                center, radius = certificate(t, ps, k, {2: "7/5"}, {2: "1/20000"})
                v = sub(w(t, k), tuple(Q(7, 5)*x for x in w(t, 2)))
                values = [dot(v, x)/n for x in actual]
                self.assertEqual(center, (max(values)+min(values))/2)
                self.assertEqual(radius, (max(values)-min(values))/2 + Q(7, 100000))

    def test_rotation_support(self):
        for t in range(2, 8):
            for p in range(t+1):
                ys = words(t, p)
                for v in [w(t, t), tuple((3*i*i+i) % 7 for i in range(t))]:
                    h = max(dot(v, sub(y, rotate(y, c)))
                            for c in range(t) for y in ys)
                    self.assertEqual(h, rot_support(v, p))
                    free = top(v, p) + top(tuple(-a for a in v), p)
                    self.assertLessEqual(h, free)
                    self.assertLessEqual(t*free, 2*(t-1)*h)

    def test_replication_gap_and_half_credit(self):
        rows = words(3, 1)
        self.assertEqual(len({dot(w(3, 2), x) for x in rows}), len(rows))
        x, y = (Q(1, 2), 0, Q(1, 2)), (0, 1, 0)
        self.assertEqual(dot(w(3, 2), x), dot(w(3, 2), y))
        self.assertEqual(dot(w(3, 3), sub(x, y)), Q(1, 2))
        self.assertEqual(certificate(3, [1], 3, {2: "3/2"}, {2: 0}),
                         (Q(-1, 4), Q(1, 4)))
        self.assertEqual(certificate(3, [1], 3, {}, {}, beta=[1], b="1/2"),
                         (None, Q(1, 4)))
        flat = (Q(1, 3),)*3
        self.assertEqual(dot(w(3, 2), flat), dot(w(3, 2), y))
        self.assertEqual(dot(w(3, 3), sub(flat, y)), Q(1, 3))

    def test_literal_bins(self):
        # T=3, p=1. At F2=f, F3 ranges from max(0,3f-1) to min(1,3f/2).
        def diameter(lo, hi):
            return min(1, 3*hi/2) - max(0, 3*lo-1)
        e = Q(1, 8)
        gap = max(diameter(Q(j, 4)-e, Q(j, 4)+e) for j in range(5))
        self.assertEqual(gap / 2, Q(13, 32))
        arbitrary = diameter(Q(1, 3), Q(1, 3)+2*e)/2
        self.assertEqual(arbitrary, Q(7, 16))
        self.assertEqual(certificate(3, [1], 3, {2: "3/2"}, {2: e})[1], arbitrary)

    def test_pooled_normalization(self):
        # Each row's entire cross-grade matrix is identically zero or one.
        a = [(1, 0, 0, 0), (0, 0, 1, 1)]
        b = [rotate(a[0], 1), rotate(a[1], 2)]
        ranks = (3, 2, 1, 0)
        shifts = [dot(ranks, sub(x, y)) for x, y in zip(a, b)]
        self.assertEqual(shifts, [3, -4])
        self.assertEqual(dot(shifts, (Q(1, 3), Q(1, 4))), 0)
        self.assertEqual(dot(w(4, 2), sub(column_sums(a), column_sums(b)))/2,
                         Q(-1, 12))


if __name__ == "__main__":
    unittest.main()
