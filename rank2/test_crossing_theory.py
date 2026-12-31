"""Synthetic checks and compact reference routines for crossing_theory.md."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate, combinations, product
from math import comb
from unittest import TestCase, main


def diff(x, y):
    return tuple(u-v for u, v in zip(x, y, strict=True))


def prefixes(seq):
    return (0, *accumulate(seq))


def variations(seq):
    signs = [v > 0 for v in seq if v != 0]
    return sum(a != b for a, b in zip(signs, signs[1:]))


def numerator(word, k):
    return sum(y*comb(len(word)-i-1, k-1) for i, y in enumerate(word))


def profile(word):
    return tuple(numerator(word, k) for k in range(1, len(word)+1))


def wins(word):
    n = word.count(0)
    return tuple(n-j+i for i, j in enumerate(t for t, g in enumerate(word) if g))


def rank_matrix(r, n):
    return tuple(tuple(int(j >= n-v) for j in range(n)) for v in r)


def conditional_num(r, a, b):
    return sum(comb(len(r)-i-1, a-1)*comb(u, b) for i, u in enumerate(r))


def mixed_matrix_num(w, a, b):
    p, n = len(w), len(w[0])
    return sum(comb(p-i-1, a-1)*comb(n-j-1, b-1)*v
               for i, row in enumerate(w) for j, v in enumerate(row))


def tilted(diff_table, p, n, odds):
    return tuple(sum(diff_table[a-1][k-a-1]*odds**a
                     for a in range(max(1, k-n), min(p, k-1)+1)) for k in range(2, p+n+1))


def tie_matrix(blocks):
    """Average comparison of the ith-best pass against the jth-best failure."""
    p, n = map(sum, zip(*blocks))
    out = [[0]*n for _ in range(p)]
    i = j = 0
    for u, v in blocks:
        for a in range(1, u+1):
            for b in range(1, v+1):
                size = a+b-1
                out[i+a-1][j+b-1] = Fraction(
                    sum(comb(u, k)*comb(v, size-k) for k in range(a, min(u, size)+1)),
                    comb(u+v, size))
            for col in range(j+v, n):
                out[i+a-1][col] = 1
        i += u
        j += v
    return tuple(map(tuple, out))


def anchors(r, knots):
    total = prefixes(r)
    return tuple((i, total[i]) for i in knots)


def envelopes(observed, n):
    """Sharp pointwise min/max partial sums of a nonincreasing integer win vector."""
    widths = [b-a for (a, u), (b, v) in zip(observed, observed[1:])]
    sums = [v-u for (a, u), (b, v) in zip(observed, observed[1:])]
    low, high = [0], [0]
    for i, (w, s) in enumerate(zip(widths, sums)):
        cap = sums[i-1]//widths[i-1] if i else n
        floor = -(-sums[i+1]//widths[i+1]) if i+1 < len(sums) else 0
        if not w*floor <= s <= w*cap:
            raise ValueError("inconsistent anchors")
        value = observed[i][1]
        q, rem = divmod(s, w)
        for h in range(1, w+1):
            low.append(value+h*q+min(h, rem))
            high.append(value+min(h*cap, s-(w-h)*floor))
    return tuple(low), tuple(high)


def conditional_bounds(observed, n, a, b):
    """Exact lower/upper successful-subset counts from anchors for composition a,b."""
    p = observed[-1][0]
    lower, _ = envelopes(observed, n)
    r_min = tuple(y-x for x, y in zip(lower, lower[1:]))
    dp = {n: 0}
    for (i, x), (j, y) in zip(observed, observed[1:]):
        width, s = j-i, y-x
        nxt = {}
        for ceiling, prior in dp.items():
            for floor in range(ceiling+1):
                if not floor*width <= s <= ceiling*width:
                    continue
                extra = s-floor*width
                value = prior
                for z in range(i, j):
                    t = min(extra, ceiling-floor)
                    extra -= t
                    value += comb(p-z-1, a-1)*comb(floor+t, b)
                nxt[floor] = max(nxt.get(floor, 0), value)
        dp = nxt
    return conditional_num(r_min, a, b), dp[0]


@lru_cache(None)
def words(p, n):
    return tuple(tuple(int(i in indices) for i in range(p+n))
                 for indices in combinations(range(p+n), p))


def example(a, b):
    return tuple(map(int, a)), tuple(map(int, b))


class Crossing(TestCase):
    def test_pascal_variation_and_deficit(self):
        for t in range(2, 9):
            for d in product((-1, 0, 1), repeat=t):
                if sum(d):
                    continue
                seq = profile(d)
                cur = d
                for h in range(1, t):
                    cur = prefixes(cur)[1:]
                    self.assertEqual(cur[t-h], seq[h-1])
                    self.assertLessEqual(variations(seq[h-1:]), variations(cur[:t-h+1]))
                    for k in range(h+1, t+1):
                        self.assertEqual(seq[k-1], sum(cur[j]*comb(t-h-1-j, k-h-1)
                                                       for j in range(t-h)))
                rho = max(0, -min(prefixes(prefixes(d)[1:])[:-1]))
                for k in range(2, t+1):
                    self.assertGreaterEqual(seq[k-1], -rho*comb(t-2, k-2))

    def test_duality_compositions_and_odds(self):
        for p, n in ((1, 3), (3, 1), (2, 3), (3, 3), (3, 4), (4, 3)):
            for x, y in product(words(p, n), repeat=2):
                rx, ry = wins(x), wins(y)
                d = diff(x, y)
                h = prefixes(prefixes(d)[1:])
                rho = max(diff(prefixes(ry), prefixes(rx)))
                self.assertEqual(rho, -min(h))
                rect = max([0]+[sum(max(0, v-u) for v in ry[:i]) -
                                 sum(max(0, v-u) for v in rx[:i])
                                 for i in range(1, p+1) for u in range(n)])
                self.assertEqual(rect, rho)
                w = tuple(diff(a, b) for a, b in zip(rank_matrix(rx, n), rank_matrix(ry, n)))
                table = []
                for a in range(1, p+1):
                    row = []
                    for b in range(1, n+1):
                        value = conditional_num(rx, a, b)-conditional_num(ry, a, b)
                        self.assertEqual(value, mixed_matrix_num(w, a, b))
                        self.assertGreaterEqual(value, -rho*comb(p-1, a-1)*comb(n-1, b-1))
                        row.append(value)
                    table.append(row)
                self.assertEqual(tilted(table, p, n, 1), profile(d)[1:])
                changes = diff(rx, ry)
                self.assertEqual(variations(changes), variations(prefixes(d)))
                if variations(changes) == 1:
                    first = next(v for v in changes if v)
                    for odds in (Fraction(1, 3), 1, 2, 8):
                        seq = tilted(table, p, n, odds)
                        self.assertLessEqual(variations(seq), 1)
                        self.assertGreater(first*next(v for v in reversed(seq) if v), 0)
                    for a, b in product(range(p), range(n)):
                        if first*table[a][b] > 0:
                            self.assertTrue(all(first*table[i][j] >= 0
                                                for i in range(a, p) for j in range(b, n)))

    def test_sparse_anchor_sharpness(self):
        for p, n in ((1, 4), (3, 4), (4, 3)):
            for bits in product((0, 1), repeat=p-1):
                knots = [0]+[j for j in range(1, p) if bits[j-1]]+[p]
                groups = defaultdict(list)
                for w in words(p, n):
                    r = wins(w)
                    groups[anchors(r, knots)].append(r)
                for obs, all_r in groups.items():
                    values = list(map(prefixes, all_r))
                    lo, hi = envelopes(obs, n)
                    self.assertEqual(lo, tuple(map(min, zip(*values))))
                    self.assertEqual(hi, tuple(map(max, zip(*values))))
                    self.assertIn(lo, values)
                    for a, b in product(range(1, p+1), range(1, n+1)):
                        true = [conditional_num(r, a, b) for r in all_r]
                        self.assertEqual(conditional_bounds(obs, n, a, b), (min(true), max(true)))

    def test_tie_averaging(self):
        for blocks in (((2, 2),), ((1, 1), (1, 1)), ((1, 0), (2, 2), (0, 1)),
                       ((0, 1), (2, 1), (1, 2))):
            p, n = map(sum, zip(*blocks))
            w = tie_matrix(blocks)
            strict = [sum(seq, ()) for seq in product(*(words(u, v) for u, v in blocks))]
            for a, b in product(range(1, p+1), range(1, n+1)):
                direct = Fraction(sum(conditional_num(wins(z), a, b) for z in strict), len(strict))
                self.assertEqual(mixed_matrix_num(w, a, b), direct)
        x, y = tie_matrix(((2, 2),)), tie_matrix(((1, 1), (1, 1)))
        self.assertEqual(mixed_matrix_num(x, 2, 1)/2, Fraction(2, 3))
        self.assertEqual(mixed_matrix_num(y, 2, 1)/2, Fraction(3, 4))

    def test_examples(self):
        x, y = example('100110100', '011100001')
        self.assertEqual(profile(diff(x, y))[1:], (1, -1, 5, 21, 29, 20, 7, 1))
        x, y = example('10110010100', '01111000001')
        self.assertTrue(all(z > 0 for z in profile(diff(x, y))[1:]))
        self.assertEqual(conditional_num(wins(x), 1, 2)-conditional_num(wins(y), 1, 2), -1)
        self.assertEqual(conditional_num(wins(x), 2, 1)-conditional_num(wins(y), 2, 1), 2)
        x, y = example('1101111110000000', '1111110000000011')
        self.assertEqual(sum(wins(x)), 58)
        self.assertEqual(sum(wins(y)), 48)
        self.assertEqual(profile(diff(x, y))[3], -111)
        self.assertEqual(conditional_num(wins(x), 1, 8)-conditional_num(wins(y), 1, 8), -4)
        low, _ = envelopes(((0, 0), (8, 58)), 8)
        _, high = envelopes(((0, 0), (2, 14), (8, 48)), 8)
        self.assertTrue(all(a >= b for a, b in zip(low, high)))


if __name__ == '__main__':
    main()
