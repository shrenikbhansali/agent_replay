"""Exact calibration curves from old unlabeled text matches, no deployment labels."""

import numpy as np
from .cross_metrics import clean
from .shared_order import position, prefer

SIZES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
CHANNELS = ("randomized", "only_left", "only_right")


def vote(y, a, b):
    """Return one sign per observation, awarding zero to all ambiguous matches."""
    y, a, b = [np.array([clean(t) for t in c], object) for c in (y, a, b)]
    assert y.shape == a.shape == b.shape and y.ndim == 1
    return ((y == a).astype(int) - (y == b).astype(int)) * (y != "") * (a != b)


def counts(logs, channel, clusters=None):
    """Return (history,seed,held-out group,vote) counts and target case -> group."""
    traces = np.asarray(logs, int)
    h, s, d, n = traces.shape
    assert h == 2 and d == 2 and np.isin(traces, (-1, 0, 1)).all()
    ix = CHANNELS.index(channel)
    if ix:
        traces = traces[:, :, ix - 1 : ix]
    vals = np.stack([(traces == k).sum(axis=2) for k in (-1, 0, 1)], -1)
    full = vals.sum(2, keepdims=True)
    if clusters is None:
        return full, None
    names, mapping = np.unique(clusters, return_inverse=True)
    assert len(names) > 1 and len(mapping) == n
    by = np.zeros((len(names), h, s, 3), int)
    np.add.at(by, mapping, vals.transpose(2, 0, 1, 3))
    outside = full - by.transpose(1, 2, 0, 3)
    assert (outside >= 0).all()
    np.testing.assert_array_equal(outside.sum(-1)[0, 0], traces.shape[2] * (n - np.bincount(mapping)))
    return outside, mapping


def curve(frequencies, sizes=SIZES):
    f = np.asarray(frequencies, int)
    assert (f >= 0).all() and f.shape[-1] == 3 and (f.sum(-1) > 0).all()
    p = f.reshape(-1, 3)
    weights = p / p.sum(-1)[:, None]
    mass = np.ones((len(p), 1))
    forecasts = {}
    for n in range(0, max(sizes) + 1):
        if n:
            new = np.zeros((len(p), 2 * n + 1))
            for k in range(3):
                new[:, k : k + 2 * n - 1] += mass * weights[:, k : k + 1]
            mass = new
        if n in sizes:
            np.testing.assert_allclose(mass.sum(1), 1, atol=1.0e-12)
            val = mass[:, n + 1 :].sum(1) + mass[:, n] / 2
            forecasts[n] = np.clip(val, 0, 1).reshape(f.shape[:-1])
    return forecasts


def deployment(writers, pair, support, labels, probs, p=0.5):
    assert 0 <= p <= 1
    idx, _, _ = prefer(pair, support)
    x, y = writers["first"], writers["last"]
    a, b = x.assisted.astype(float), y.assisted.astype(float)
    assert a.shape == b.shape
    n, s, k = probs.shape
    assert n == 2 and s == a.shape[0] and k in (1, a.shape[2])
    assert np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
    px, py = np.broadcast_to(probs, (2, s, a.shape[2]))
    # px, py are the probabilities of predicting that this is First, counted
    # under First and Last respectively. They use independent old calls.
    fp, fn = position(x, idx), position(x, 1 - idx)
    lp, ln = position(y, idx), position(y, 1 - idx)
    vx = px * fp + (1 - px) * fn
    vy = py * lp + (1 - py) * ln
    common = (p * a + (1 - p) * b).max(1)
    individual = p * a.max(1) + (1 - p) * b.max(1)
    switches = (a[:, 1] - a[:, 0]) * (b[:, 1] - b[:, 0]) == -1
    np.testing.assert_allclose(individual - common, min(p, 1 - p) * switches, atol=1e-12)
    informed = p * fp + (1 - p) * ln
    estimate = p * vx + (1 - p) * vy
    zero = (p * a + (1 - p) * b).mean(1)
    first, second = labels
    direct = np.where(idx, second, first)
    out = dict(
        accuracy=estimate,
        informed=informed,
        shared=common,
        no_calls=zero,
        separate=individual,
        gain=estimate - common,
        vs_mixed=estimate - zero,
        vs_informed=estimate - informed,
        err_first=1 - px,
        err_last=py,
        error=p * (1 - px) + (1 - p) * py,
        vs_direct=estimate - direct,
        vs_solo=estimate - (p * x.solo + (1 - p) * y.solo),
    )
    for arm in ("base", "equal"):
        if arm in writers:
            out["vs_" + arm] = estimate - writers[arm].assisted.mean(1)
    return out


def evaluate(probs, writers, pair, support, labels, summary):
    results = {}
    for channel, spec in probs.items():
        profile = {}
        for n, priors in spec.items():
            stats = deployment(writers, pair, support, labels, priors)
            if n == 0:
                np.testing.assert_allclose(stats["vs_mixed"], 0, atol=1e-12)
            keys = ("accuracy", "gain", "error", "err_first", "err_last")
            profile[str(n)] = {k: (x.mean(1) * 100).tolist() for k, x in stats.items() if k in keys}
        fixed = {}
        for p in (0.25, 0.5, 0.75) if channel == "randomized" else (0.5,):
            vec = deployment(writers, pair, support, labels, spec[32], p=p)
            fixed[str(p)] = {k: summary(v) for k, v in vec.items()}
        results[channel] = dict(curve=profile, n32=fixed)
    return results
