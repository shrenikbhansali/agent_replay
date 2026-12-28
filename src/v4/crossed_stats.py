"""Paired fits crossed with an independent resampling of questions or groups of questions."""

import numpy as np


def summary(values, group, *, rng=83849010, draws=10000):
    """Arrays have shape (fit, problem) with all paired differences taken first.

    Percentages throughout. Each problem has equal weight. For the cluster
    sensitivity we resample groups, retain all members, and divide by their
    resampled total. All arms and metrics see the same bootstrapped panel.
    """
    assert values and draws > 0
    names = sorted(values)
    x = np.stack([values[k] for k in names], axis=-1).astype(float)
    n_fit, n, dim = x.shape
    assert n and n_fit and n == len(group) and np.isfinite(x).all()
    keys = sorted(set(group))
    ix = {k: i for i, k in enumerate(keys)}
    order = [ix[k] for k in group]
    m = len(keys)
    totals = np.zeros((m, n_fit, dim))
    np.add.at(totals, order, x.transpose(1, 0, 2))
    size = np.bincount(order, minlength=m)
    assert np.allclose(totals.sum(0), x.sum(1)) and size.sum() == n
    gen = np.random.default_rng(rng)
    resampled = np.empty((draws, dim))
    for i in range(0, draws, 256):
        z = min(256, draws - i)
        a = gen.multinomial(m, np.full(m, 1.0 / m), size=z).astype(float)
        b = gen.multinomial(n_fit, np.full(n_fit, 1.0 / n_fit), size=z).astype(float)
        u = (a @ totals.reshape(m, -1)).reshape(z, n_fit, dim)
        resampled[i : i + z] = (
            100 * np.einsum("ij,ijk->ik", b, u) / (a @ size * n_fit)[:, None]
        )
    lo, lo2, hi2, hi = np.percentile(resampled, [1.25, 2.5, 97.5, 98.75], axis=0)
    fits = x.mean(1) * 100
    return dict(
        n=n,
        groups=m,
        fits=n_fit,
        draws=draws,
        rng=rng,
        stats={
            k: dict(
                mean=float(fits[:, j].mean()),
                by_fit=fits[:, j].tolist(),
                ci975=[float(lo[j]), float(hi[j])],
                ci95=[float(lo2[j]), float(hi2[j])],
            )
            for j, k in enumerate(names)
        },
    )
