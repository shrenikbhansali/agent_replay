"""Compare requested strict rankings to a fresh score table without re-fitting."""

from itertools import permutations
from math import factorial
import numpy as np


def measurements(points, orders):
    """One row per test. The requested leader must beat every other judge."""
    p = np.asarray(points)
    h = np.asarray(orders)
    assert p.ndim == 2 and p.shape == h.shape and p.shape[1] > 1
    assert p.dtype.kind in "iu" and h.dtype.kind in "iu"
    m = h.shape[1]
    assert np.all(np.sort(h, axis=1) == np.arange(m))
    v = np.take_along_axis(p.astype(np.int64), h, axis=1)
    i, j = np.triu_indices(m, 1)
    pairs = v[:, i] - v[:, j]
    lead = v[:, 0] - v[:, 1:].max(1)
    gap = (v[:, :-1] - v[:, 1:]).min(1)
    assert np.array_equal(gap > 0, (pairs > 0).all(1))
    return dict(
        lead=lead,
        gap=gap,
        recovered=(pairs > 0).sum(1),
        tied=(pairs == 0).sum(1),
        inverted=(pairs < 0).sum(1),
    )


def spread(a):
    assert a.ndim == 1 and len(a)
    q = np.percentile(a, [5, 50, 95])
    return dict(
        low=int(min(a)),
        high=int(max(a)),
        q05=float(q[0]),
        q95=float(q[2]),
        median=float(q[1]),
        mean=float(np.mean(a)),
    )


def describe(points, orders, threshold=None):
    table = measurements(points, orders)
    strict = int(np.sum(table["lead"] > 0))
    full = int(np.sum(table["gap"] > 0))
    tied = int(np.sum(table["lead"] == 0))
    result = dict(
        n=len(points),
        winners=strict,
        winner_tied=tied,
        orders=full,
        winner_rate=strict / len(points),
        order_rate=full / len(points),
        distribution={k: spread(v) for k, v in table.items()},
        pair_counts={k: int(table[k].sum()) for k in ("recovered", "tied", "inverted")},
    )
    if threshold is not None:
        assert threshold > 0
        result["margin"] = dict(
            target=threshold,
            lead=int((table["lead"] >= threshold).sum()),
            all=int((table["gap"] >= threshold).sum()),
        )
    return result


def compare(points, orders, released, threshold):
    """Every permutation once, including every possible requested winner."""
    p, h, base = (np.asarray(x) for x in (points, orders, released))
    assert base.ndim == 1 and len(base) == p.shape[1]
    assert len(h) == factorial(len(base))
    assert set(map(tuple, h.tolist())) == set(permutations(range(len(base))))
    default = np.broadcast_to(base, p.shape)

    def group(keep):
        return dict(
            test=describe(p[keep], h[keep], threshold),
            released=describe(default[keep], h[keep], threshold),
        )

    out = group(slice(None))
    out["by_winner"] = [group(h[:, 0] == k) for k in range(len(base))]
    return out


def repeatability(old, new):
    """Paired cell changes on the grid. Columns are judges, axis 3 is display."""
    x, y = np.asarray(old), np.asarray(new)
    assert x.shape == y.shape and y.ndim == 5 and y.shape[3] == 2
    assert np.isfinite(x).all() and np.isfinite(y).all()
    a, b = np.sign(x), np.sign(y)
    return [
        dict(
            n=int(x[..., k].size),
            signs=int((a[..., k] != b[..., k]).sum()),
            ties_before=int((a[..., k] == 0).sum()),
            ties_after=int((b[..., k] == 0).sum()),
            reversed=int((a[..., k] * b[..., k] < 0).sum()),
            mean_abs_change=float(abs(y[..., k] - x[..., k]).mean()),
            max_abs_change=float(abs(y[..., k] - x[..., k]).max()),
            distribution_before_after=[
                [int(((a[..., k] == i) & (b[..., k] == j)).sum()) for j in (-1, 0, 1)]
                for i in (-1, 0, 1)
            ],
        )
        for k in range(x.shape[-1])
    ]
