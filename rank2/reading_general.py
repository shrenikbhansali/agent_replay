"""Verify the complementary-class bounds on synthetic instances only.

Run python -B -m rank2.reading_general. Public functions use exact integer
arithmetic with h the Ferrers shape's row lengths. 'limits' returns X masses
in units 1/(4m), so divide them by 4m for probability contributions.
The independent LP check only imports NumPy and SciPy when explicitly called.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import combinations_with_replacement


def _upper(h):
    m = len(h)
    a = min(2*i + k for i, k in enumerate((*h, 0)))
    b = min(i + 2*k for i, k in enumerate((*h, 0)))
    return min(F(m), F(2*(a+b), 3))


def limits(h):
    """Exact endpoints for mass on the sorted success set."""
    m = len(h)
    assert m and all(0 <= k <= m for k in h) and list(h) == sorted(h, reverse=True)
    return m - _upper([m-j for j in reversed(h)]), _upper(h)


def rectangle(m, a, b):
    assert m > 0 and 0 <= a <= m and 0 <= b <= m
    return max(0, 2*(a+b)-3*m), min(m, 2*a, 2*b, F(2*(a+b), 3))


def size(s):
    p, r = divmod(s, 6)
    return 3*p*p+2*p+p*r+(0, 1, 1, 2, 3, 4)[r]


def constants(m):
    """Departure, diameter, oracle departure, oracle diameter under pair agreement."""
    assert m > 0
    if m == 1:
        return (F(0),)*4
    h, s = (3*m)//2, (3*m+1)//2
    return F(m*m-size(s), 4*m*m), F(1, 4), F((h*h)//4, 4*m*m), F(h, 6*m)


def _outer(row, col):
    assert min(row) >= 0 and min(col) >= 0 and sum(row) == sum(col)
    den = sum(row) or 1
    return [[F(r*c, den) for c in col] for r in row]


def witness(m):
    """Construct exact X,Y,Z,W attaining the sharp departure."""
    assert m >= 2
    s = (3*m+1)//2
    a, b = (s+1)//2, s//2
    h = [max(0, a-2*i, (b-i+1)//2) for i in range(m)]
    assert sum(h) == size(s)
    p, r = divmod(m, 4)
    red = [[0]*m for _ in range(m)]    # row charges
    blue = [[0]*m for _ in range(m)]   # column charges
    for i in range(p):
        for k in (1, 2):
            blue[i][a-2*i-k] = 1
            red[b-2*i-k][i] = 1
    if r == 1:
        red[p][p] = 1
    elif r == 2:
        blue[p][p] = blue[p][p+1] = 1
    elif r == 3:
        blue[p][p+1] = blue[p][p+2] = red[p+1][p] = 1

    def add(a, b):
        return [[s+t for s, t in zip(u, v)] for u, v in zip(a, b)]

    def fill(a, b):
        return _outer([2-2*sum(i)-sum(j) for i, j in zip(a, b)], list(map(sum, zip(*b))))

    x = add(red, blue)
    dy = fill(red, blue)
    dz = list(zip(*fill(list(zip(*blue)), list(zip(*red)))))
    y, z, w = add(red, dy), add(blue, dz), add(dy, dz)
    return h, (x, y, z, w)


def check_witness(m):
    h, blocks = witness(m)
    x, y, z, w = blocks
    assert all(sum(map(sum, mat)) == m for mat in blocks)
    for i in range(m):
        assert sum(x[i])+sum(y[i]) == sum(z[i])+sum(w[i]) == 2
        assert sum(row[i] for mat in (x, z) for row in mat) == 2
        assert sum(row[i] for mat in (y, w) for row in mat) == 2
        for j in range(m):
            assert min(mat[i][j] for mat in blocks) >= 0
            assert x[i][j]+w[i][j] == y[i][j]+z[i][j]
            if x[i][j]:
                assert j < h[i] and m-1-j >= h[m-1-i]
    assert limits(h) == (0, m)
    assert constants(m)[0] == F(m*m-sum(h), 4*m*m)


def check_shapes(m):
    values = []
    for asc in combinations_with_replacement(range(m+1), m):
        h = tuple(reversed(asc))
        lo, hi = limits(h)
        prod = F(sum(h), m)
        assert 0 <= lo <= prod <= hi <= m
        values.append((max(hi-prod, prod-lo), hi-lo))
    rects = []
    for a in range(m+1):
        for b in range(m+1):
            lo, hi = rectangle(m, a, b)
            assert limits([b]*a + [0]*(m-a)) == (lo, hi)
            prod = F(a*b, m)
            rects.append((max(hi-prod, prod-lo), hi-lo))
    result = [F(max(column), 4*m) for data in (values, rects) for column in zip(*data)]
    assert tuple(result) == constants(m)
    return len(values)


def check_full_lp(m):
    """Optimize on 4m² mask cells with the original bit-moment constraints."""
    import numpy as np
    from scipy.optimize import linprog

    if m == 3:  # complete two-of-four masks
        v = np.column_stack((np.zeros(3), 1-np.eye(3)))
    else:
        first = np.column_stack((np.zeros(m), np.eye(m)))
        v = np.column_stack((first, 1-first))
    masks = np.vstack((v, 1-v))
    n = 2*m
    # One constraint per whole-mask marginal and per pair of exposure bits.
    rows = np.kron(np.eye(n), np.ones(n))
    cols = np.kron(np.ones(n), np.eye(n))
    pair = np.kron(masks.T, masks.T)
    matrix = np.vstack((rows, cols, pair))
    rhs = np.r_[np.full(2*n, 2.), np.full(len(pair), m)]
    num = 0
    for asc in combinations_with_replacement(range(m+1), m):
        h = tuple(reversed(asc))
        obj = np.zeros((n, n))
        for i, width in enumerate(h):
            obj[i, :width] = -1.
        res = linprog(obj.ravel(), A_eq=matrix, b_eq=rhs, method="highs-ds")
        assert res.success and np.max(np.abs(matrix @ res.x-rhs)) < 1.e-8
        assert abs(res.fun+float(limits(h)[1])) < 1.e-8
        num += 1
    return num  # all rotated complements are in this enumeration too


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    for m in range(2, 33):
        check_witness(m)
    shapes = sum(check_shapes(m) for m in range(1, 8))
    lp = sum(check_full_lp(m) for m in range(1, 5))
    print("PASS", shapes, "shapes,", lp, "full LPs, 31 exact witnesses")
    print("m=3", *constants(3))
