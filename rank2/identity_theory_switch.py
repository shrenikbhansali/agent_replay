"""Small transport-free diagnostics for a fixed identity judge.

No data loaders. Labels and scores are on the caller's native scale.
The only command-line action is a deterministic self-test.
"""
from itertools import combinations, permutations
from math import comb
import numpy as np


def _check(z, weights):
    z = np.asarray(z, dtype=float)
    w = np.asarray(weights, dtype=float)
    assert z.ndim == 2 and z.shape[1] > 1 and np.isfinite(z).all()
    assert w.shape == (len(z),) and (w > 0).all() and abs(w.sum() - 1) < 1e-10
    return z, w / w.sum()


def rank_weights(t, widths):
    ks = list(widths)
    assert ks and min(ks) >= 1 and max(ks) <= t
    return np.array([[comb(t - 1 - j, k - 1) / comb(t, k) for j in range(t)]
                     for k in ks])


def ordering(score, priority=None):
    """Return ordering and its exact tie blocks, ignoring ties for fixed priority."""
    z = np.asarray(score, dtype=float)
    assert z.ndim == 2 and np.isfinite(z).all()
    n, t = z.shape
    ordered = np.arange(t)
    if priority is not None:
        ordered = np.asarray(priority)
        assert ordered.shape == (t,) and np.array_equal(np.sort(ordered), np.arange(t))
    order = ordered[np.argsort(-z[:, ordered], axis=1, kind="stable")]
    first = np.broadcast_to(np.arange(t), order.shape)
    last = first + 1
    if priority is None:
        sorted_z = np.take_along_axis(z, order, axis=1)
        jump = sorted_z[:, 1:] != sorted_z[:, :-1]
        flags = np.ones((n, 1), dtype=bool)
        first = np.maximum.accumulate(np.where(np.hstack([flags, jump]), first, 0), axis=1)
        last = np.minimum.accumulate(np.where(np.hstack([jump, flags]), last, t)[:, ::-1],
                                     axis=1)[:, ::-1]
    return order, first, last


def _sorted_avg(values, blocks):
    order, lo, hi = blocks
    v = np.take_along_axis(np.broadcast_to(values, order.shape), order, axis=1)
    c = np.column_stack([np.zeros(len(order)), np.cumsum(v, axis=1)])
    return (np.take_along_axis(c, hi, axis=1) - np.take_along_axis(c, lo, axis=1)) / (hi - lo)


def winners(score, widths, priority=None):
    """n by T by K. Uniform exact top ties, unless priority specifies a strict order."""
    o, first, last = ordering(score, priority)
    w = rank_weights(o.shape[1], widths)
    # Accumulate from the lower tail to retain tiny nonzero selection masses.
    cumulative = np.vstack([w[:, ::-1].cumsum(axis=1)[:, ::-1].T, np.zeros(len(w))])
    ordered = (cumulative[first] - cumulative[last]) / (last - first)[..., None]
    p = np.empty_like(ordered)
    np.put_along_axis(p, o[..., None], ordered, axis=1)
    assert np.allclose(p.sum(1), 1., atol=1e-12)
    return p


def center(z, w):
    residual = z - z.mean(1, keepdims=True)
    return residual - np.einsum("i,is->s", w, residual)


def switch(z, score, weights, widths, y=None):
    """Check centered score exposure and grade alignment for score = a*z + offsets.

    For a>0, exposure must be nonnegative. This function accepts arbitrary
    scores too, but the double-difference interpretation then need not hold.
    """
    z, w = _check(z, weights)
    assert np.shape(score) == z.shape
    p = winners(score, widths)
    q = np.einsum("i,isk->ks", w, p)
    share_sq = (q * q).sum(1)
    norm = np.einsum("i,isk,isk->k", w, p, p) - share_sq
    x = center(z, w)
    f = np.einsum("i,isk,is->k", w, p, x)
    d = np.einsum("i,is,is->", w, x, x)
    b = 0. if d == 0. else 1. / d
    balance = np.maximum(norm - f**2 * b, 0.)
    out = dict(shares=q, exposure=f, flow_norm=np.sqrt(np.maximum(norm, 0.)),
               orthogonal_norm=np.sqrt(balance), score_norm=np.sqrt(d))
    if y is not None:
        y = np.asarray(y, dtype=float)
        assert y.shape == z.shape and np.isfinite(y).all()
        true = center(y, w)
        signal = np.einsum("i,isk,is->k", w, p, true)
        beta = b * np.einsum("i,is,is->", w, x, true)
        u = true - beta * x
        radius = np.sqrt(np.einsum("i,is,is->", w, u, u))
        out.update(signal=signal, mix=q @ (w @ y), beta=beta, residual_norm=radius,
                   error=signal - beta * f, error_bound=radius * np.sqrt(balance),
                   decision_slope=np.divide(signal, f, out=np.full_like(signal, np.nan),
                                            where=abs(f) > 1e-12))
    return out


def path(anchors, increments, weights, widths, y=None, priority=None):
    """Compare a fixed anchor order with anchors + increments at all requested widths.

    Prefix costs use ranks 1 through T-1. Each prefix corresponds to an
    unordered top set, averaging over all possible score tie refinements.
    """
    v, w = _check(increments, weights)
    a = np.asarray(anchors, dtype=float)
    assert a.shape == (v.shape[1],)
    pi = np.argsort(-a, kind="stable") if priority is None else np.asarray(priority)
    assert np.array_equal(np.sort(pi), np.arange(len(a)))
    assert np.max(np.diff(a[pi])) < 1e-10
    old = ordering(np.broadcast_to(-np.argsort(pi), v.shape))
    new = ordering(v + a, None)
    rank = rank_weights(v.shape[1], widths)
    c = rank[:, :-1] - rank[:, 1:]
    def diff(field):
        row = _sorted_avg(field, new) - _sorted_avg(field, old)
        return np.cumsum(w @ row)[:-1]
    cost = -diff(a)
    innovation = diff(v)
    assert cost.min() > -1e-8 and (innovation - cost).min() > -1e-8
    ck, dk = c @ cost, c @ innovation
    def ratio(x, y):
        return np.divide(x, y, out=np.full_like(x, np.nan), where=y > 1e-12)
    out = dict(prefix_cost=cost, prefix_innovation=innovation,
               prefix_break_even=ratio(cost, innovation), cost=ck, innovation=dk,
               break_even=ratio(ck, dk), model_gain=dk - ck)
    if y is not None:
        gain = diff(y)
        out.update(prefix_actual=gain, actual=c @ gain,
                   effective_slope=ratio(c @ gain + ck, dk))
    return out


def transfer(z0, y0, w0, z1, w1, widths, beta=None, history_priority=None):
    """Forecast full and partial deployment from historical labels and future scores.

    Inputs are a single judge. No historical judge selection is done here.
    Call this routine afresh inside each chronological or grouped fold.
    """
    z0, w0 = _check(z0, w0)
    z1, w1 = _check(z1, w1)
    y0 = np.asarray(y0, dtype=float)
    assert z0.shape == y0.shape and z0.shape[1] == z1.shape[1]
    mean = w0 @ y0
    oldscore = w0 @ z0
    p0 = switch(z0, z0, w0, widths, y0)
    if beta is None:
        beta = max(0., p0["beta"])
    priority = (np.argsort(-mean, kind="stable") if history_priority is None
                else np.asarray(history_priority))
    assert np.array_equal(np.sort(priority), np.arange(len(mean)))
    assert np.max(np.diff(mean[priority])) < 1e-10
    hist = rank_weights(z0.shape[1], widths) @ mean[priority]
    d0 = beta * (z0 - oldscore)
    d1 = beta * (z1 - oldscore)
    result = {"history": hist, "anchors": mean, "beta": beta}
    policies = (("raw", p0, z1),
                ("offset", switch(z0, mean + d0, w0, widths, y0), mean + d1))
    for key, old, fresh in policies:
        p = switch(z1, fresh, w1, widths)
        mix = p["shares"] @ mean
        old_slope = old["decision_slope"]
        # A zero historical exposure does not identify a slope. No default
        # imputation. If deployment exposure is also zero the signal is zero.
        scaled = np.where(abs(p["exposure"]) <= 1e-12, 0., old_slope * p["exposure"])
        result[key] = dict(historical=old, future=p, cost=hist - mix,
                           constant_signal_value=mix + old["signal"],
                           transported_slope_value=mix + scaled,
                           least_squares_value=mix + beta * p["exposure"])
    result["path"] = path(mean, d1, w1, widths, priority=priority)
    return result


def _direct(z, score, y, w, k):
    n, t = z.shape
    assignments = np.zeros((n, t))
    comparisons = np.zeros(2)
    total = 0
    for menu in combinations(range(t), k):
        for priority in permutations(menu):
            # Same priority across both independent prompts.
            chosen = [max(priority, key=lambda s: row[s]) for row in score]
            assignments[np.arange(n), chosen] += 1
            for i in range(n):
                for j in range(n):
                    a, b = chosen[i], chosen[j]
                    if a != b:
                        vals = [(u[i, a] - u[i, b]) - (u[j, a] - u[j, b])
                                for u in (z, y)]
                        assert vals[0] > 0
                        comparisons += .5 * w[i] * w[j] * np.asarray(vals)
            total += 1
    return assignments / total, comparisons / total


def synthetic():
    rng = np.random.default_rng(98217)
    for t in (3, 4):
        for _ in range(4):
            n = 4
            widths = list(range(1, t + 1))
            z = rng.integers(0, 5, size=(n, t)).astype(float)
            m = rng.integers(0, 3, size=t).astype(float)
            score = z + m
            y = rng.random((n, t))
            w = rng.dirichlet(np.ones(n))
            result = switch(z, score, w, widths, y)
            prob = winners(score, widths)
            steps = path(m, z, w, widths, y=y)
            old = winners(np.broadcast_to(m, z.shape), widths, np.arange(t))
            for i, k in enumerate(widths):
                p, vals = _direct(z, score, y, w, k)
                np.testing.assert_allclose(prob[:, :, i], p, atol=1e-12)
                np.testing.assert_allclose([result["exposure"][i], result["signal"][i]],
                                           vals, atol=1e-12)
                direct = np.einsum("i,is,is->", w, p - old[:, :, i], y)
                np.testing.assert_allclose(steps["actual"][i], direct, atol=1e-12)
            assert np.max(abs(result["error"]) - result["error_bound"]) <= 1e-10
            pred = transfer(z, y, w, z, w, widths)
            np.testing.assert_allclose(pred["raw"]["constant_signal_value"],
                                       pred["raw"]["transported_slope_value"], atol=1e-12)
    z = np.stack([np.roll([4, 3, 2, 1, 0], j) for j in range(5)])
    w = np.full(5, .2)
    for grades, expected in (([1, 0, 0, 1, 0], 1.), ([0, 1, 1, 0, 0], 0.)):
        y = np.stack([np.roll(grades, j) for j in range(5)])
        x = switch(z, z, w, [2, 5], y)
        np.testing.assert_allclose(x["mix"] + x["signal"], [.5, expected], atol=1e-12)
        np.testing.assert_allclose(x["beta"], .1)
    print("PASS exact synthetic checks for ties, independent prompts, widths and slopes")


if __name__ == "__main__":
    synthetic()
