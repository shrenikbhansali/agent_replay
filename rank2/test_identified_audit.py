"""Synthetic certificates for identified_audit.md. Standard library only."""
from fractions import Fraction
from math import comb
import unittest

from rank2.identified import counts, endpoints, wins


def rows_needed(k, minority, m=1):
    """Sufficient through k=64, necessary under the parity conditions in the note."""
    a, b = 2**(k-3), comb(k-1, (k-1)//2)
    return max(m*b, 2*((m*a + minority-1)//minority))


def pack(columns, r):
    """Prescribed column sums and equal row sums. Compress identical intervals."""
    assert all(0 <= c <= r for c in columns)
    if not r:
        return
    starts, edges, pos = [], {0, r}, 0
    for c in columns:
        starts.append(pos)
        pos = (pos+c) % r
        edges.add(pos)
    assert pos == 0
    edges = sorted(edges)
    for x, y in zip(edges, edges[1:]):
        yield y-x, tuple(int((x-z) % r < c) for c, z in zip(columns, starts))


def rotation(x, step):
    step %= len(x)
    return x[-step:] + x[:-step]


def pair(a, d, stride):
    """Two rotations with aggregate difference (I-S^stride)a."""
    assert all(abs(x) <= 1 for x in a) and sum(a) == 0
    fill = d - a.count(1)
    assert 0 <= fill <= a.count(0)
    common = {i for i, v in enumerate(a) if v == 0}
    common = set(sorted(common)[:fill])
    x = tuple(int(v == 1 or i in common) for i, v in enumerate(a))
    y = tuple(int(v == -1 or i in common) for i, v in enumerate(a))
    yield 1, x, rotation(x, stride)
    yield 1, rotation(y, stride), y


def signed_steps(a, r, d):
    """Two batches of r opposite one-step moves for a signed antiderivative."""
    assert sum(a) == 0 and max(map(abs, a)) <= r
    slack = r*d - sum(max(z, 0) for z in a)
    assert slack >= 0
    common = []
    for v in a:
        add = min(slack, r-abs(v))
        slack -= add
        common.append(add)
    assert slack == 0
    for sign in (1, -1):
        cols = [c + max(0, sign*v) for v, c in zip(a, common)]
        for n, x in pack(cols, r):
            y = rotation(x, 1)
            yield n, (x if sign == 1 else y), (y if sign == 1 else x)


def reflection(t, k, m, total):
    """Two minority slots, k even. Reflecting a pair is a rotation."""
    cols = [0]*(t-k) + [m*comb(k-1, i) if i%2 == 0 else 0 for i in range(k)]
    fill = total - sum(cols)//2
    for i in range(k//2):
        j, h = t-k+i, t-1-i
        amount = min(fill, total-max(cols[j], cols[h]))
        cols[j] += amount
        cols[h] += amount
        fill -= amount
    assert fill == 0
    for n, x in pack(cols, total):
        yield n, x, x[:-k] + x[-k:][::-1]


def certificate(t, k, d, m=1):
    """Yield multiplicity and two grade words. d counts the minority grade."""
    assert 3 <= k <= min(t, 64) and 1 <= d <= t//2 and m > 0
    total = rows_needed(k, d, m)
    a = [0]*(t-k) + [(-1)**j * m*comb(k-2, j) for j in range(k-1)] + [0]
    if k%2 or total >= 2*max(map(abs, a)):
        assert total%2 == 0
        yield from signed_steps(a, total//2, d)
        return
    if d == 2:
        yield from reflection(t, k, m, total)
        return
    u = (k-2)//2
    center = t-u-2
    if u%2:
        a = [-v for v in a]
    assert a[center] == max(a)
    b, c = comb(2*u, u), comb(2*u, u-1)
    if d*c >= 2**(k-3):
        h, odd = divmod(m*(b-c), 2)
        if odd:
            z = [int(i in (center, center+3)) for i in range(t)]
            # Wrap the prescribed coordinate when k=4.
            z[(center+3) % t] = 1
            spare = [i for i in range(t) if (i-center) % t >= 4]
            for i in spare[:d-2]:
                z[i] = 1
            x = [z[(i+1)%t] + z[(i+2)%t] for i in range(t)]
            for off, val in ((-1,-1), (0,2), (1,-1)):
                x[center+off] += val
                a[center+off] -= val
            for n, row in pack(x, 2):
                yield n, row, rotation(row, 1)
            yield 1, tuple(z), rotation(tuple(z), -2)
            total -= 3
        if h:
            impulse = [0]*t
            impulse[center-2:center+2] = [-1, 1, 1, -1]
            for n, x, y in pair(impulse, d, 2):
                yield h*n, x, y
            a[center] -= 2*h
            a[center-2] += h
            a[center+2] += h
            total -= 2*h
    else:
        # In these six cases more of the mass must be moved in each pair.
        assert total%2 == 0
        h = m*b-total//2
        impulse = [0]*t
        for i in range(-d-1+d%2, d+d%2):
            if i != -1:
                impulse[center+i] = 1 if i%2 == 0 else -1
        for n, x, y in pair(impulse, d, 3):
            yield h*n, x, y
        for i in range(t):
            a[i] -= h * (impulse[i]+impulse[i-1]+impulse[i-2])
        total -= 2*h
    assert total%2 == 0
    yield from signed_steps(a, total//2, d)


def error_bound(t, k, h):
    r = ((2*h*t-k+h) + k+h-1)//(k+h)
    return Fraction(comb(r, 2*h)*comb(t-r, k-h),
                    comb(t, 2*h)*comb(t-2*h, k-h)*comb(2*h, h))


class Certificates(unittest.TestCase):
    def check(self, t, k, d, m=1):
        delta = [0]*t
        total = 0
        for n, x, y in certificate(t, k, d, m):
            self.assertTrue(n > 0 and len(x) == len(y) == t and sum(x) == sum(y) == d)
            self.assertIn(bytes(y), bytes(x)*2)
            total += n
            delta = [v+n*(a-b) for v, a, b in zip(delta, x, y)]
        self.assertEqual(total, rows_needed(k, d, m))
        sign = 1 if delta[-1] > 0 else -1
        expected = [0]*(t-k) + [sign*m*(-1)**j*comb(k-1, j) for j in reversed(range(k))]
        self.assertEqual(delta, expected)
        self.assertEqual(sum(i*v for i, v in enumerate(delta)), 0)
        self.assertEqual(counts(delta), tuple(delta[-k]*int(j==k) for j in range(1, t+1)))

    def test_every_target_up_to_64(self):
        for k in range(3, 65):
            for d in (1, 2, 3, 4, 5, 6, 32):
                self.check(64, k, d)
        for t in (4, 6, 7, 8, 11, 22, 24, 32, 40, 42, 62, 65):
            for d in range(1, min(t//2, 6)+1):
                self.check(t, min(t,64), d, 17)

    def test_capacity_conditions(self):
        special = set()
        for u in range(1, 32):
            b, c, a = comb(2*u, u), comb(2*u, u-1), 2**(2*u-1)
            for d in range(3, 100):
                if c*d >= a:
                    e = (b-c)%2
                    self.assertLessEqual(a-2*e, d*(c-e))
                elif b*d > a:
                    special.add((2*u+2, d))
                    self.assertGreaterEqual(2*comb(2*u, u-d-1-d%2), b-c)
                    self.assertTrue((b+c)%2 == 0 or 2*a > d*(b+c))
            self.assertLess(a, 100*c)
        self.assertEqual(special, {(22,3), (24,3), (40,4), (42,4), (62,5), (64,5)})

    def test_exceptional_circles(self):
        def necklace(y):
            return min(rotation(y, s) for s in range(len(y)))
        for p, n, c, match in [(3,4,11,True), (3,4,13,True), (3,4,12,True),
                               (3,4,7,False), (2,3,3,False), (1,7,2,True)]:
            low, high = endpoints(p,n,3,c)
            self.assertEqual(sum(map(wins, low)), c)
            self.assertEqual(sum(map(wins, high)), c)
            self.assertEqual(sorted(map(necklace, low)) == sorted(map(necklace, high)), match)

    def test_interpolation_by_prefix(self):
        for t, k, h in ((32,8,1), (32,8,2), (64,8,2), (64,8,3), (8,4,3), (4,3,1)):
            errors = []
            for r in range(t+1):
                num = counts([1]*r + [0]*(t-r))
                terms = [(-1)**abs(i) * comb(2*h, h+i) * Fraction(num[k+i-1], comb(t,k+i))
                         for i in range(-h,h+1)]
                errors.append(sum(terms)/comb(2*h,h))
            # A linear form on all binary words attains its maximum by taking
            # exactly the positive coefficient positions.
            self.assertEqual(sum(max(0,y-x) for x,y in zip(errors, errors[1:])),
                             error_bound(t,k,h))
            self.assertEqual(max(map(abs, errors)), error_bound(t,k,h))


if __name__ == "__main__":
    unittest.main()
