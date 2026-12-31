"""Integer-only replay for ordered-box lower certificates. See ten.md.

Run python3 -B -m rank2.ten /path/to/ten_64_10.json.gz
No solver, arrays or archived data are required.
"""
from functools import lru_cache
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import gzip
import json
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def initial(t, m):
    require(0 < m < t-1, 'need 1..T-2 noisy observations')
    return tuple(range(2, m+2)), tuple(range(t+1-m, t+1))


def split(box, j, v):
    a, b = box
    require(0 <= j < len(a) and a[j] <= v < b[j], 'invalid coordinate split')
    left = a, tuple(min(h, v+i-j) if i <= j else h for i, h in enumerate(b))
    right = tuple(max(l, v+1+i-j) if i >= j else l for i, l in enumerate(a)), b
    return left, right


def cover(box):
    a, b = box
    return tuple(sorted({s for l, h in zip(a, b) for s in range(l, h+1)}))


def gap(t, box, i):
    a, b = box
    require(0 <= i <= len(a), 'invalid gap')
    return b[i-1] if i else 1, a[i] if i < len(a) else t+1


def nearest(box, i):
    a, b = box
    return b[:i]+a[i:]


def dot(a, b):
    return sum(map(int.__mul__, a, b))


@lru_cache(maxsize=8)
def rows(t):
    # The column coordinate j runs in reverse rank order, from 0 to t-1.
    return (None,)+tuple(tuple(comb(j, s-1) for j in range(t)) for s in range(1, t+1))


def solve_integer(aug):
    """Return determinant-scaled solution of an integer system with positive pivots."""
    n = len(aug)
    prev = 1
    for j in range(n):
        pivot = aug[j]
        d = pivot[j]
        require(d > 0, 'singular or negative leading minor')
        for i in range(j+1, n):
            row = aug[i]
            v = row[j]
            for k in range(j+1, n+1):
                row[k] = (row[k]*d - v*pivot[k])//prev
        prev = d
    ans = [0]*n
    for i in range(n-1, -1, -1):
        a = aug[i]
        ans[i] = (d*a[n]-dot(a[i+1:n], ans[i+1:]))//a[i]
    return d, ans


def kernel(t, nodes, basis, signs):
    """Exact centered null vector with prescribed signs at the nonbasis columns."""
    eq = (1,)+nodes
    n = len(eq)
    require(len(basis) == n and basis == sorted(set(basis))
            and 0 <= basis[0] <= basis[-1] < t, 'invalid pivot set')
    require(0 <= signs < 1 << t, 'invalid sign bits')
    values = [1 if signs >> j & 1 else -1 for j in range(t)]
    for j in basis:
        values[j] = 0
    mat = [rows(t)[s] for s in eq]
    aug = [[r[j] for j in basis]+[-dot(r, values)] for r in mat]
    d, sol = solve_integer(aug)
    vals = [v*d for v in values]
    for j, v in zip(basis, sol):
        vals[j] = v
    require(all(dot(r, vals) == 0 for r in mat), 'kernel correction failed')
    return vals, 2*max(map(abs, vals))


def radius(t, k, z):
    vals, den = z
    return Q(abs(dot(rows(t)[k], vals)), den*comb(t, k))


def perturb(t, subject, noise, h, k, base=Q()):
    """Rescale an integer auxiliary direction to fit all reports and the cube."""
    den, vals = h
    require(len(vals) == t and sum(vals) == 0 and den > 0, 'invalid auxiliary vector')
    vmax = 2*max(map(abs, vals))
    den = max(den, vmax)
    for s in subject:
        y = abs(dot(rows(t)[s], vals))*noise.denominator
        u = comb(t, s)*noise.numerator
        den = max(den, (y+u-1)//u)
    return radius(t, k, (vals, den)) + base*Q(den-vmax, den)


def simple(t, k, noise, base):
    """Balanced step of amplitude noise. At odd T use a zero-valued center."""
    return (1-2*noise)*base+noise*Q(comb(t, k)-comb(t//2, k)-comb((t+1)//2, k),
                                   comb(t, k))


class Checker:
    def __init__(self, t, m, noise, target):
        require(type(t) is type(m) is int and 0 < noise < target < Q(1, 2), 'bad parameters')
        self.t, self.m, self.noise, self.target = t, m, noise, target
        self.stats = dict(leaves=0, bare=0, mixed=0, direct=0)
        self.worst_lower = Q(1, 2)
        self.kern = lru_cache(maxsize=512)(self._kern)

    def _kern(self, nodes, basis, signs):
        return kernel(self.t, nodes, list(basis), signs)

    def leaf(self, box, i, k, basis, signs, h):
        t = self.t
        l, r = gap(t, box, i)
        require(l < k < r, 'target is available for observation')
        if basis:
            z = self.kern(nearest(box, i), tuple(basis), signs)
            base = radius(t, k, z)
            if h is None:
                bound = simple(t, k, self.noise, base)
                code = 'bare'
            else:
                bound = perturb(t, cover(box), self.noise, h, k, base)
                code = 'mixed'
        else:
            bound = perturb(t, cover(box), self.noise, h, k)
            code = 'direct'
        require(bound > self.target, 'insufficient separation')
        self.stats[code] += 1
        self.stats['leaves'] += 1
        self.worst_lower = min(bound, self.worst_lower)

    def run(self, root):
        # Every internal record partitions its ordered grid box into two children.
        tasks = [(initial(self.t, self.m), root)]
        while tasks:
            box, rec = tasks.pop()
            if len(rec) == 4:
                j, v, x, y = rec
                left, right = split(box, j, v)
                tasks.extend(((left, x), (right, y)))
            else:
                i, k, basis, signs, h = rec
                self.leaf(box, i, k, basis, signs, h)
        return dict(t=self.t, m=self.m, target=str(self.target), noise=str(self.noise),
                    lower=str(self.worst_lower), **self.stats)


def verify(record):
    return Checker(record['t'], record['m'], Q(record['noise']), Q(record['target'])).run(record['tree'])


def read(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        return json.load(f)


if __name__ == '__main__':
    for path in sys.argv[1:]:
        print(Path(path).name, verify(read(path)), flush=True)
