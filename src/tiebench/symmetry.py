"""Contrasts that repeat across paired training seeds, split by display symmetries.

Every tensor has shape paired fits x [order x [format x]] examples.
The outcome must keep the same meaning after a display change.
"""

from __future__ import annotations

from itertools import combinations
import numpy as np


def pairs(s):
    if s < 2:
        raise ValueError("Need at least two paired runs")
    return np.array(list(combinations(range(s), 2))).T


def cross(z):
    """Return products between distinct paired fits, averaged over display axes."""
    assert z.ndim >= 2 and np.isfinite(z).all()
    i, j = pairs(len(z))
    return (z[i] * z[j]).mean(axis=tuple(range(1, z.ndim - 1)))


def split(z):
    assert 2 <= z.ndim <= 4 and all(d == 2 for d in z.shape[1:-1])
    names = {0: "constant", 1: "order", 2: "format", 3: "joint"}
    groups = {0: z}
    for axis in range(1, z.ndim - 1):
        for mask, v in list(groups.items()):
            groups[mask] = (v[:, 0] + v[:, 1]) / 2
            groups[mask + 2 ** (axis - 1)] = (v[:, 0] - v[:, 1]) / 2
    return {names[k]: v for k, v in groups.items()}


def resample(raw, ids, draws=10000, seed=48139):
    """Percentile intervals conditional on the observed fits, resampling groups."""
    if not draws:
        return {}
    assert raw and draws >= 2
    values = np.stack(list(raw.values()), axis=1)
    groups, g = np.unique(np.asarray(ids), return_inverse=True)
    g = g.reshape(-1)
    a, b = len(groups), len(values)
    assert values.ndim == 2 and b == g.size and a > 0
    sums = np.zeros((a, values.shape[1]))
    np.add.at(sums, g, values)
    counts = np.bincount(g, minlength=a)
    rng = np.random.default_rng(seed)
    result = []
    for start in range(0, draws, 512):
        # Sampling via indices is substantially faster than a multinomial for singleton groups.
        n = min(512, draws - start)
        x = rng.integers(a, size=(n, a), dtype=np.int32)
        offsets = np.arange(n, dtype=np.int32)[:, None] * a
        assert n * a < 2**31
        blocks = np.bincount((x + offsets).ravel(), minlength=n * a).reshape((n, a)).astype(float)
        result.append((blocks @ sums) / (blocks @ counts[:, None]))
    lo, hi = np.quantile(np.concatenate(result), [0.025, 0.975], axis=0)
    return {k: [float(l), float(r)] for k, l, r in zip(raw, lo, hi, strict=True)}


def contrast(left, right, groups, draws=10000):
    x, y = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    assert x.shape == y.shape and len(groups) == x.shape[-1] and x.shape[-1] > 0
    diff = x - y
    pieces = split(diff)
    values = {}
    columns = {}
    expected = 0
    summed = 0

    def put(k, z):
        by = cross(z)
        point = float(by.mean())
        uniform = cross(z.mean(axis=-1, keepdims=True))
        s = z.reshape((len(z), -1))
        val = dict(
            effect=point,
            pairs=by.mean(axis=1).tolist(),
            seed_means=s.mean(axis=1).tolist(),
            observed=float(np.mean(z**2)),
            means_product=float(uniform.mean()),
            heterogeneous=point - float(uniform.mean()),
        )
        values[k] = val
        columns[k] = by.mean(axis=0)
        return by

    ref = put("total", diff)
    for k, component in pieces.items():
        expected = expected + put(k, component)
        summed += values[k]["observed"]
    np.testing.assert_allclose(ref, expected, atol=1e-11, rtol=1e-12)
    np.testing.assert_allclose(values["total"]["observed"], summed, atol=1e-11, rtol=1e-12)
    # A perfect sign change in the contrast does not imply that First predicted
    # at order zero agrees with Last at order one. Check the latter separately.
    for label, axes in (("reverse_order", (1,)), ("reverse_format", (2,)), ("reverse_both", (1, 2))):
        if max(axes) >= y.ndim - 1:
            continue
        z = x - np.flip(y, axis=axes)
        other = put(label, z)
        unchanged = split(z)["constant"]
        np.testing.assert_allclose(unchanged, pieces["constant"], rtol=1e-10, atol=1e-11)
        columns["gain_" + label] = (ref - other).mean(axis=0)
    intervals = resample(columns, groups, draws)
    return dict(
        n=x.shape[-1],
        groups=len(np.unique(groups)),
        seeds=len(x),
        statistics=values,
        fixed=intervals,
        draws=draws,
    )


def orient(x, which):
    """Turn the order where the reference option is first into column zero."""
    w = np.asarray(which)
    assert (
        x.ndim in (3, 4) and x.shape[1] == 2 and w.shape == (x.shape[-1],) and np.isin(w, [0, 1]).all()
    )
    return np.where(w, x[:, ::-1], x)


def signed(z):
    return 0.5 * (1 + np.sign(z))
