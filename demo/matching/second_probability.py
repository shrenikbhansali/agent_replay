import numpy as np
from fractions import Fraction

def check(rows, target):
    assert len(rows) == 512 and target == 10
    branches = ([], [])

    for x in rows:
        assert x.ndim == 2 and x.shape[1] == 13
        assert np.issubdtype(x.dtype, np.integer)
        assert np.all((0 <= x) & (x <= 5))
        x = x.astype(np.int64)
        n = len(x)
        assert 1 <= n <= 120
        t = x[:, target]
        cut = np.sort(t)[-((2*n + 2)//3)]
        a = int(np.count_nonzero(t > cut))
        b = int(np.count_nonzero(t == cut))
        r = 2*n - 3*a
        assert 0 < r <= 3*b

        high = np.where(t > cut, 3*b, np.where(t == cut, r, 0))
        low = 3*b - high
        assert high.sum() == 2*n*b and low.sum() == n*b
        for branch, w in zip(branches, (high, low)):
            w = w // np.gcd.reduce(w)
            branch.append((x, w))

    def bounds(branch):
        D = 1
        for _, w in branch:
            D *= int(w.sum())
        failures = []

        for j in range(13):
            if j == target:
                continue
            p = np.array([1], dtype=object)
            offset = 0
            for x, w in branch:
                h = np.zeros(11, dtype=np.int64)
                np.add.at(h, x[:, target] - x[:, j] + 5, w)
                nz = np.flatnonzero(h)
                lo, hi = int(nz[0]), int(nz[-1])
                offset += lo - 5
                q = np.array(h[lo:hi+1].tolist(), dtype=object)
                p = np.convolve(p, q)
            assert sum(p) == D
            failures.append(sum(p[:max(0, 1-offset)]))

        return (Fraction(max(0, D-sum(failures)), D),
                Fraction(D-max(failures), D))

    H, L = map(bounds, branches)
    return tuple((2*h + l)/3 for h, l in zip(H, L))
