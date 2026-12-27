"""Correct two histories under both orders without changing answer scores on average."""

import numpy as np

from . import offsets as off, hx


def fixed(lo, hi):
    stats, cert = off.certify(lo, hi)
    return dict(stats, witness=hx(cert))


def ranges(x, y, eps=0.0):
    """Intervals for always picking the better and always picking the worse item.

    x and y are oriented toward the same item, and columns correspond to that
    item being first and second. Subtract a from x0,y1, add it to x1,y0.
    """
    assert x.shape == y.shape and x.ndim == 2 and x.shape[1] == 2
    assert eps >= 0 and np.isfinite(x).all() and np.isfinite(y).all()
    a, b = x[:, 0], y[:, 1]
    c, d = -x[:, 1], -y[:, 0]
    good = np.maximum(c, d) - eps, np.minimum(a, b) + eps
    bad = np.maximum(a, b) - eps, np.minimum(c, d) + eps
    return good, bad


def union(ranges):
    """Maximum overlap when a case can supply up to two closed intervals.

    At positive tolerance a case can allow two *disjoint* pieces. Subtract the
    intersection once. Endpoints suffice for both optima, plus zero for safety.
    """
    (a, b), (c, d) = ranges
    assert a.shape == b.shape == c.shape == d.shape
    pts = np.concatenate(([0.0], a, b, c, d))
    assert np.isfinite(pts).all()

    def count(l, r):
        valid = l <= r
        return np.searchsorted(np.sort(l[valid]), pts, side="right") - np.searchsorted(
            np.sort(r[valid]), pts, side="left"
        )

    def cover(p):
        return off.contains(a, b, p) | off.contains(c, d, p)

    def curve(i):
        return (
            count(a[i], b[i])
            + count(c[i], d[i])
            - count(np.maximum(a[i], c[i]), np.minimum(b[i], d[i]))
        )

    n = len(a)
    values = curve(slice(None))
    baseline = cover(0.0)
    keep = curve(baseline) == baseline.sum()
    best = pts[int(values.argmax())]
    safe = pts[int(np.where(keep, values, -1).argmax())]
    assert len(values) == len(pts) and 0 <= values.min() <= values.max() <= n
    assert values[0] == baseline.sum()
    assert values.max() == cover(best).sum()
    assert keep[0] and cover(safe)[baseline].all() and cover(safe).sum() == values[keep].max()
    impossible = (a > b) & (c > d)
    return dict(
        n=n,
        before=int(n - values[0]),
        minimum=int(n - values.max()),
        protected=int(n - values[keep].max()),
        impossible=int(impossible.sum()),
        witness=hx([float(best), float(safe), impossible.tolist()]),
    )


def all_four(x, y, eps=0.0):
    pieces = ranges(x, y, eps)
    result = union(pieces)
    if eps == 0:
        # Both allowed intervals can coexist only if all breakpoints coincide.
        (a, b), (c, d) = pieces
        good, bad = a <= b, c <= d
        assert np.all(a[good & bad] == d[good & bad])
        take = good | bad
        l, r = np.where(good, a, c)[take], np.where(good, b, d)[take]
        cert = fixed(l, r)
        for k in ("n", "before", "minimum", "protected"):
            assert cert[k] + result["impossible"] == result[k]
        result["chains"] = cert["witness"]
    return result


def same_reader(x, eps=0.0):
    return fixed(*off.requirements(x[:, 0], x[:, 1], "symmetric", eps))


def same_display(x, y, eps=0.0):
    return fixed(*off.requirements((x * [1, -1]).ravel(), (y * [1, -1]).ravel(), "symmetric", eps))


def opposite(x, y, eps=0.0):
    return ((x > eps) & (y < -eps)) | ((x < -eps) & (y > eps))


def stability(x, y, eps=0.0):
    """Strict same sign within each fit family for every seed, including after averaging."""

    def tally(a, b):
        i = np.all(a > eps, axis=0)
        j = np.all(a < -eps, axis=0)
        u = np.all(b > eps, axis=0)
        v = np.all(b < -eps, axis=0)
        return dict(
            n=i.size,
            stable=int(((i | j) & (u | v)).sum()),
            opposite=int(((i & v) | (j & u)).sum()),
            correct_left=int((i & v).sum()),
            correct_right=int((j & u).sum()),
        )

    return dict(
        first=tally(x[:, :, 0], y[:, :, 0]),
        second=tally(x[:, :, 1], y[:, :, 1]),
        average=tally(x.mean(2), y.mean(2)),
    )


def between(x, y, eps=0.0):
    four = all_four(x, y, eps)
    show = same_display(x, y, eps)
    cent_x, cent_y = x.mean(1), y.mean(1)
    left, right = cent_x > eps, cent_y > eps
    unavoidable = opposite(cent_x, cent_y, eps)
    assert int(unavoidable.sum()) <= four["impossible"] <= four["minimum"] <= four["before"]
    assert show["before"] == int(opposite(x, y, eps).sum())
    return dict(
        both=show,
        four=four,
        average=dict(
            n=len(x),
            minimum=int(unavoidable.sum()),
            correct_left=int((left & unavoidable).sum()),
            correct_right=int((right & unavoidable).sum()),
        ),
    )
