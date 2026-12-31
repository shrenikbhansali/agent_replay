"""Synthetic, exact checks and small reference decoder for joint_theory.md."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb, gcd
import unittest

from rank2 import repair


def assignments(p, n, c):
    """Canonical lifts. At most p^2+pn+n^2 attempts before validation."""
    classes = lambda a: [i for i, row in enumerate(a) if row not in a[:i]]
    ct = repair.transpose(c)
    rp, rn = classes(c), classes(ct)
    for side, rows, anchors in ((2, c, rp), (0, ct, rn)):
        for i in anchors:
            a, b = (i, None) if side == 2 else (None, i)
            for u in range(1, rows.count(rows[i])+1):
                for v in range(len(rows)-u+1):
                    try:
                        yield repair.from_extremes(c, (side, a, b, u, v))
                    except ValueError:
                        pass
    for a, b in product(rp, rn):
        for u in range(1, c.count(c[a])+1):
            for v in range(1, ct.count(ct[b])+1):
                yield repair.from_extremes(c, (1, a, b, u, v))


def profile(w):
    """Validate the entire matrix by stripping one top block at a time."""
    if any(x not in (0, 1, 2) for row in w for x in row):
        return None
    p, n = set(range(len(w))), set(range(len(w[0])))
    result = []
    while p and n:
        a = {i for i in p if all(w[i][j] == 2 for j in n)}
        b = {j for j in n if all(w[i][j] == 0 for i in p)}
        if not a and not b:
            a = {i for i in p if all(w[i][j] >= 1 for j in n)}
            b = {j for j in n if all(w[i][j] <= 1 for i in p)}
            if not a or not b or any(w[i][j] != 1+int(i in a)-int(j in b)
                                     for i in p for j in n if i in a or j in b):
                return None
        result.extend([Fraction(len(a), len(a)+len(b))]*(len(a)+len(b)))
        p -= a
        n -= b
    return tuple(result+[1]*len(p)+[0]*len(n))


def labelings(c, w, used):
    """Only endpoints touched by short files need explicit identities."""
    active = sorted(used)
    selected = {}

    def generate(t):
        if t == len(active):
            yield dict(selected)
            return
        i = active[t]
        seen = set()
        for j, r in enumerate(w):
            if c[i] == c[j] and j not in selected.values() and r not in seen:
                selected[i] = j
                seen.add(r)
                yield from generate(t+1)
                del selected[i]

    yield from generate(0)


def local_score(w, files, right, ri=None, cj=None):
    def one(i, j, left):
        x = w[ri[i] if ri else i][cj[j] if cj else j]
        return 2*int(not left) if x == 1 and right else x
    return tuple(sum(one(*edge) for edge in row) for row in files)


def records(c, files, right=False, strict=False):
    """Generate (doubled full-grid wins, doubled short reports, rank profile).

    c is the rectangle-contrast matrix. Each sparse file is a tuple of
    (pass index, failure index, pass_on_left) records. Use identical grades
    and exposure counts for all sparse files from one actual row.
    """
    p, n = len(c), len(c[0])
    passes = {i for seq in files for i, _, _ in seq}
    fails = {j for seq in files for _, j, _ in seq}
    out = set()
    for w in assignments(p, n, c):
        if strict and any(1 in r for r in w):
            continue
        y = profile(w)
        if y is None or repair.contrasts(w) != c:
            continue
        full = sum(map(sum, w))
        for ri in labelings(c, w, passes):
            for cj in labelings(repair.transpose(c), repair.transpose(w), fails):
                sparse = local_score(w, files, right, ri, cj)
                out.add((full, sparse, y))
    return out


def strict_interval(a, b):
    """Grid win counts admitting some strict opposite-top report pair."""
    p, n = len(a), len(b)
    g = gcd(p, n)
    for r in range(1, g//2+1):
        i, j = r*p//g, r*n//g
        if set(map(sum, combinations(a, i))) & set(map(sum, combinations(b, j))):
            x = i*(n-j)
            return range(x+j, p*n-x-i+1)
    return range(0)


def ternary_extrema(a, b):
    """Enumerate sharp extreme doubled grid counts for pure top flips.

    Here the short rule also gives half credit. Intended for tiny sizes only.
    """
    p, n = len(a), len(b)
    hits = []
    for z in product(range(3), repeat=p+n):
        x, y = z[:p], z[p:]
        if 0 not in x or 2 not in y or n*sum(x) != p*sum(y):
            continue
        if sum(v*t for v, t in zip(x, a)) != sum(v*t for v, t in zip(y, b)):
            continue
        g = sum(max(0, u-v) for u in x for v in y)
        hits.append((g+2*n-sum(y), 2*p*n-g-sum(x)))
    return (min(u for u, _ in hits), max(v for _, v in hits)) if hits else None


def brute(p, n, strict=False):
    result = {}
    ranks = range(p+n)
    for t in permutations(ranks) if strict else product(ranks, repeat=p+n):
        w = tuple(tuple(int(u >= v)+int(u > v) for v in t[p:]) for u in t[:p])
        if w not in result:
            y = []
            for z in sorted(set(t), reverse=True):
                y.extend([Fraction(t[:p].count(z), t.count(z))]*t.count(z))
            result[w] = tuple(y)
    return result


def margins(n, size):
    return [a for a in product(range(size+1), repeat=n) if sum(a) == size]


def ambiguous(table, a, b, strict):
    left = [i for i, k in enumerate(a) for _ in range(k)]
    right = [i for i, k in enumerate(b) for _ in range(k)]
    data = defaultdict(set)
    for w, y in table.items():
        s = sum(w[i][j] for i, j in zip(left, right))
        total = sum(map(sum, w))
        data[repair.contrasts(w), total//2 if strict else total, s].add(y[0])
    return {t for (_, t, _), ys in data.items() if {0, 1} <= ys}


class Theorems(unittest.TestCase):
    def test_integer_interval(self):
        for p, n in ((1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (4, 2)):
            panel = brute(p, n, True)
            for size in (1, 2, 3):
                for a, b in product(margins(p, size), margins(n, size)):
                    self.assertEqual(ambiguous(panel, a, b, True), set(strict_interval(a, b)))

    def test_weak_endpoints(self):
        for p, n in ((1, 4), (2, 2), (2, 3), (3, 2)):
            panel = brute(p, n)
            for a, b in product(margins(p, 2), margins(n, 2)):
                vals = ambiguous(panel, a, b, False)
                self.assertEqual((min(vals), max(vals)) if vals else None,
                                 ternary_extrema(a, b), (a, b))

    def test_decoder(self):
        for p, n in ((1, 4), (2, 2), (2, 3), (3, 2), (4, 1)):
            short = ((0, 0, True), (p-1, n-1, True), (p-1, 0, False))
            swap = ((0, n-1, True), (p-1, 0, True), (p-1, 0, False))
            files = (short, swap)
            for strict in (True, False):
                panel = brute(p, n, strict)
                for right in (False, True):
                    actual = defaultdict(set)
                    for w, y in panel.items():
                        actual[repair.contrasts(w)].add((sum(map(sum, w)),
                                                         local_score(w, files, right), y))
                    for c, values in actual.items():
                        self.assertEqual(records(c, files, right, strict), values, (p, n, c))

    def test_high_score(self):
        # Two unobserved passes and failures. Both 5-pair files, all possible
        # rematchings and all individual decisions within them are strict wins.
        for p, n in ((15, 17), (13, 19), (11, 21), (7, 25)):
            x = [0, 2]+[1]*(p-2)
            y = [0, 2]+[1]*(n-2)
            old = tuple(tuple(2-u if j == 1 else 2-max(0, u-v)
                              for j, v in enumerate(y)) for u in x)
            new = tuple(tuple(z+u-v for z, v in zip(r, y)) for r, u in zip(old, x))
            self.assertEqual((profile(old)[0], profile(new)[0]), (1, 0))
            self.assertEqual(repair.contrasts(old), repair.contrasts(new))
            self.assertEqual(sum(map(sum, old)), sum(map(sum, new)))
            self.assertEqual(sum(map(sum, old)), 2*p*n-(2*p+n-2))
            for i, j in product(range(2, p), range(2, n)):
                self.assertEqual(old[i][j], 2)
                self.assertEqual(new[i][j], 2)

    def test_tie_threshold(self):
        for p in range(1, 16, 2):
            n = 32-p
            for r, s in product(range(0, p, 2), range(0, n, 2)):
                if r+s:
                    self.assertGreaterEqual(r*(n-s)+s*(p-r), 2*p)
            old = ((0, 2)+(2,)*(n-2),)*p
            new = ((1, 1)+(2,)*(n-2),)*p
            self.assertEqual(repair.contrasts(old), repair.contrasts(new))
            self.assertEqual(sum(map(sum, old)), sum(map(sum, new)))
            self.assertEqual(sum(r.count(1) for w in (old, new) for r in w), 2*p)
            self.assertEqual(profile(old)[0], 0)
            self.assertEqual(profile(new)[0], Fraction(p, p+2))
            self.assertTrue(all(r[2:] == t[2:] for r, t in zip(old, new)))

    def test_detection(self):
        for m in range(2, 17):
            for s in (1, 5):
                losses = [sum(comb(s, k)**2*t**(2*k)*(m-t)**(2*s-2*k)
                              for k in range(s+1)) for t in range(1, m)]
                self.assertEqual(max(losses), losses[0])


if __name__ == "__main__":
    unittest.main()
