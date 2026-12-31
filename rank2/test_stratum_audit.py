"""Synthetic audit of the inverse experiment. No archive input."""

from collections import Counter, defaultdict
from itertools import permutations, product
from math import gcd
from random import Random
import unittest

from rank2.unequal import Row, grid_counts, options, pooled, stratum


def files(P, N, length, simple=False):
    """Explicit small integer transportation tables."""
    m, n = length//P, length//N
    rows = [v for v in product(range(2 if simple else m+1), repeat=N) if sum(v) == m]
    return [M for M in product(rows, repeat=P) if all(sum(v) == n for v in zip(*M))]


def probes(P, N):
    """Compressed unrestricted L=PN experiment. Larger grade indexes rows."""
    a, b = max(P, N), min(P, N)
    mat = [[b-1]+[0]*(b-1)] + [[0]+[1]*(b-1) for _ in range(a-1)]
    for i in range(a):
        mat[i][i+1 if i < b-1 else 0] += 1
    out = [mat]
    if b > 1:
        for i in range(1, a):
            change = [v[:] for v in mat]
            for j, delta in enumerate([b-1]+[-1]*(b-1)):
                change[0][j] -= delta
                change[i][j] += delta
            out.append(change)
    if P < N:
        out = [list(zip(*v)) for v in out]
    return out


def circle(P, N, reports):
    a, b = max(P, N), min(P, N)
    bit = int(P >= N)
    if b == 1:
        return (bit,)*a+(1-bit,)
    gaps = Counter(((x-reports[0])*(2*bit-1)) % b for x in reports)
    return tuple(v for t in range(b) for v in (bit,)*gaps[t] + (1-bit,))


def grid_wins(word):
    seen = total = 0
    for bit in word:
        if bit:
            seen += 1
        else:
            total += seen
    return total


def grid_interval(rows):
    P, N = (sorted(row.count(g) for row in rows) for g in (1, 0))
    wins = sum(map(grid_wins, rows))
    losses = sum(row.count(0)*row.count(1) for row in rows)-wins
    lo = len(P)-max(t for t in range(len(P)+1) if sum(P[:t]) <= losses)
    hi = max(t for t in range(len(P)+1) if sum(N[:t]) <= wins)
    return tuple(range(lo, hi+1))


def shifts_by_count(rows, p, n):
    """Unpacked grade-count convolution, keeping all offsets explicitly."""
    d = {0: {0}}
    for row in rows:
        new = defaultdict(set)
        offset = 0
        for bit in row.grades:
            for count, vals in d.items():
                new[count+bit].update(z+offset for z in vals)
            offset += -n if bit else p
        d = new
    return d


class StratumAudit(unittest.TestCase):
    def test_all_labeled_orders_and_explicit_indexed_files(self):
        for p, n, length, simple in ((2, 3, 6, False), (2, 3, 12, False),
                                     (1, 4, 4, True), (2, 4, 4, True),
                                     (3, 3, 6, True), (3, 3, 9, False)):
            M = files(p, n, length, simple)
            self.assertTrue(M)
            classes = defaultdict(set)
            for rank in permutations(range(p+n)):
                winners = [(i, j) for i in range(p) for j in range(n)
                           if rank[i] < rank[p+j]]
                scores = tuple(sum(mat[i][j] for i, j in winners) for mat in M)
                signature = tuple(t-scores[0] for t in scores)
                word = tuple(int(rank.index(k) < p) for k in range(p+n))
                classes[signature].add((word, scores[0]))
            for group in classes.values():
                w, score = next(iter(group))
                expected = set()
                for k in range(p+n):
                    passes = sum(w[:k])
                    d = (k-passes)*(length//n)-passes*(length//p)
                    expected.add((w[k:]+w[:k], score+d))
                self.assertEqual(group, expected)
                self.assertEqual(options(Row(w, length=length)),
                                 {(v-score, x[0]) for x, v in expected})

    def test_one_file_is_enough_without_rectangle_span(self):
        # Both diagonal and off-diagonal sums are digits in base three.
        for a, b, c, d in product((0, 1), repeat=4):
            code = 3*(a+d)+b+c
            diagonal, other = divmod(code, 3)
            for x in range(5):
                self.assertEqual(x*diagonal+(4-x)*other, x*(a+d)+(4-x)*(b+c))

    def test_compressed_decoder(self):
        for P, N in ((1, 4), (4, 1), (2, 2), (2, 4), (4, 2), (3, 3), (3, 4)):
            query = probes(P, N)
            for mat in query:
                self.assertTrue(all(min(row) >= 0 and sum(row) == N for row in mat))
                self.assertTrue(all(sum(col) == P for col in zip(*mat)))
            for rank in permutations(range(P+N)):
                wins = [(i, j) for i in range(P) for j in range(N)
                        if rank[i] < rank[P+j]]
                reports = [sum(mat[i][j] for i, j in wins) for mat in query]
                canonical = circle(P, N, reports)
                word = tuple(int(rank.index(t) < P) for t in range(P+N))
                self.assertIn(canonical,
                              [word[i:]+word[:i] for i in range(P+N)])
                self.assertEqual({(grid_wins(canonical)+d, y)
                                  for d, y in options(canonical)},
                                 {(len(wins)+d, y) for d, y in options(word)})

    def test_residue_formula_and_integer_bounds(self):
        rng = Random(167128)
        for _ in range(75):
            p, n = rng.randint(1, 6), rng.randint(1, 6)
            div = gcd(p, n)
            p, n = p//div, n//div
            scale = rng.randint(1, 4)
            rows = []
            for _ in range(rng.randint(2, 5)):
                g = rng.randint(1, 3)
                word = [1]*(g*p)+[0]*(g*n)
                rng.shuffle(word)
                rows.append(Row(word, length=scale*g*p*n))
            true = shifts_by_count(rows, p, n)
            D = set.union(*true.values())
            R = len(rows)
            for d in D:
                L = min(x for x in D if (x-d) % n == 0)
                H = max(x for x in D if (x-d) % p == 0)
                self.assertLessEqual(L-min(D), p*(n-1))
                self.assertLessEqual(max(D)-H, n*(p-1))
                lower = max(1, R-(H-d)//p)
                upper = min(R-1, (d-L)//n)
                interior = [t for t in range(1, R) if d in true[t]]
                self.assertEqual(list(range(lower, upper+1)), interior)
                counts = set(interior) | {t for t in (0, R) if d in true[t]}
                self.assertEqual(sorted(counts), list(range(min(counts), max(counts)+1)))
                if d == 0 or d == max(D):
                    self.assertEqual(stratum(rows, d*scale), tuple(sorted(counts)))
            if scale > 1:
                self.assertEqual(stratum(rows, 1), ())

    def test_complete_grid_varying_sizes(self):
        rng = Random(82454)
        for _ in range(125):
            rows = []
            for _ in range(rng.randint(1, 8)):
                word = [1]*rng.randint(1, 6) + [0]*rng.randint(1, 6)
                rng.shuffle(word)
                rows.append(tuple(word))
            self.assertEqual(grid_counts(rows), grid_interval(rows))

    def test_half_credit_coprime_counterexample(self):
        # All ties vs one dominant pass and one dominated pass. All indexed
        # totals agree, but uniform top tie success is 2/5 rather than 1.
        a, b = (0,)*5, (5, 1, 4, 3, 2)
        for mat in files(2, 3, 6):
            def units(s):
                return sum(mat[i][j]*(int(s[i] > s[j+2]) + int(s[i] >= s[j+2]))
                           for i, j in product(range(2), range(3)))
            self.assertEqual(units(a), units(b))
        self.assertEqual(a[:2].count(max(a))/a.count(max(a)), 2/5)
        self.assertEqual(b[:2].count(max(b))/b.count(max(b)), 1)
        self.assertEqual(stratum(['10001']), (1,))

    def test_scope_examples(self):
        # Identical composition and unequal scales do not give a stratum.
        same = [Row("10")]*3+[Row("01", length=3)]
        self.assertEqual(pooled(same), (1, 3))
        with self.assertRaises(ValueError):
            stratum(same)
        self.assertEqual(pooled(same, weights=[3, 3, 3, 1]), (3,))
        # Special endpoint check is really needed.
        pair = ("00110", "11000")
        D = {a+b for (a, _), (b, _) in product(*map(options, pair))}
        self.assertTrue({-6, 0} <= D)
        self.assertEqual(stratum(pair), (0, 1))
        # Complete simple grid alone need not fix the local top grade.
        for word in ("10001", "01010"):
            self.assertEqual(grid_counts([word]), (0, 1))
            self.assertEqual(stratum([word]), (int(word[0]),))


if __name__ == "__main__":
    unittest.main()
