"""Pure paired decision metrics. All scores and gains in percentage points.

The last two axes are (action incl. retaining incumbent, slot). Earlier axes may
be training seeds, hypothetical trials or resampled estimates.
"""

import numpy as np


def gains(absolute):
    return absolute[..., 1:, :] - absolute[..., :1, :]


def from_gains(baseline, change):
    """The old service was already evaluated in both slots."""
    prefix = np.zeros(change.shape[:-2] + (1, 2))
    return np.concatenate((prefix, change), axis=-2) + baseline[..., None, :]


def chosen_value(choices, truth):
    # One prediction per snapshot and trial. Broadcast over any extra dimensions.
    a, b = np.broadcast_arrays(choices, truth)
    shape = a.shape[:-2] + (-1,)
    a = a.reshape(shape)
    b = b.reshape(shape)
    picked = np.argmax(a, axis=-1)
    return np.take_along_axis(b, picked[..., None], axis=-1)[..., 0]


def scores(estimate, truth):
    e, y = np.broadcast_arrays(estimate, truth)

    def value_regret(a, b):
        return np.maximum(0, b.max(axis=(-2, -1)) - chosen_value(a, b))

    dg = gains(e)
    dy = gains(y)
    gap = lambda v: v[..., 0] - v[..., 1]
    return dict(
        regret=value_regret(e, y),
        gain_mae=np.abs(dg - dy).mean(axis=(-2, -1)),
        fixed0=value_regret(e[..., 0:1], y[..., 0:1]),
        fixed1=value_regret(e[..., 1:], y[..., 1:]),
        slot_mae=np.abs(gap(dg) - gap(dy)).mean(axis=-1),
        correct_placement=((gap(dg) >= 0) == (gap(dy) >= 0)).mean(axis=-1),
        direction=((dg > 1e-9) == (dy > 1e-9)).mean(axis=(-2, -1)),
        ignored_upgrade=(np.argmax(e.reshape(e.shape[:-2] + (-1,)), axis=-1) < 2).astype(float),
    )


def action(a, names):
    assert a.shape == (len(names), 2)
    place = int(np.argmax(a))
    return [names[place // 2], 1 + place % 2]


def trials(n, sizes, draws, seed):
    """Nested uniform draws, shared across readers, treatments and actions."""
    assert max(sizes) < n
    rng = np.random.default_rng(seed)
    orders = np.array([rng.choice(n, size=max(sizes), replace=False) for _ in range(draws)])
    weights = np.zeros((draws, n))
    for m in sizes:
        weights[np.arange(draws)[:, None], orders[:, :m]] = 1.0
        assert np.all(weights.sum(axis=1) == m)
        yield m, weights / m


def trial_scores(items, estimates, names, *, sizes=(32, 64, 128), draws=2000, seed=140540):
    """Compare direct paired trials on full and disjoint items.

    items has (seed, action, slot, question) axes. All estimates are absolute
    forecasts using the incumbent's already measured full-population accuracy.
    Compare the same retained decisions on the complement without refitting.
    """
    s, a, t, n = items.shape
    assert a == len(names) and t == 2
    truth = items.mean(-1)
    result = {}
    for m, w in trials(n, sizes, draws, seed):
        measured = (w @ items.reshape((-1, n)).T).reshape((draws, s, a, t))
        holdout = (n * truth - m * measured) / (n - m)
        paired = from_gains(truth[:, 0, :], gains(measured))
        # Switching based on the small sample alone is also a fair comparator.
        diagnostics = {}
        for key, f in [("paired_trial", paired), ("raw_trial", measured), *estimates.items()]:
            out = {}
            for split, target in [("full", truth), ("disjoint", holdout)]:
                q = scores(f, target)
                out[split] = {k: float(v.mean()) for k, v in q.items()}
                out[split]["policy_average_regret"] = float(
                    scores(f.mean(axis=-3), target.mean(axis=-3))["regret"].mean()
                )
            diagnostics[key] = out
        result[str(m)] = dict(
            n=m,
            n_left=n - m,
            draws=draws,
            new_reader_calls_per_seed=2 * (a - 1) * m,
            metrics=diagnostics,
        )
    return result


def cluster_boot(items, estimates, groups, *, draws=5000, seed=140550):
    """Conditional sensitivity of frozen choices, with paired seed and cluster draws.

    The decision for a deployed checkpoint is held fixed. Every candidate shares
    the same resampled questions, and all checkpoints share the same cluster
    sample. Use absolute-value error *after* averaging over the sampled items.
    This isn't a predictive interval for a future independently trained reader.
    """
    items = np.asarray(items, float)
    s, a, t, n = items.shape
    k, ix = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    sw = rng.multinomial(s, np.ones(s) / s, size=draws).astype(float) / s
    cw = rng.multinomial(len(k), np.ones(len(k)) / len(k), size=draws).astype(float)
    sizes = np.bincount(ix)
    totals = items @ np.eye(len(k))[ix]

    def samples(w):
        counts = w @ totals.reshape((-1, len(k))).T
        return (counts / (w @ sizes)[:, None]).reshape(-1, s, a, t)

    truth = samples(cw)
    loco = samples(1.0 - np.eye(len(k)))
    out = {}
    drawsets = {}
    for name, f in estimates.items():
        measures = {}
        drawsets[name] = {}
        bt = scores(f, truth)
        drop = scores(f, loco)
        for key in ("regret", "gain_mae", "fixed0", "fixed1"):
            obs = (bt[key] * sw).sum(axis=1)
            drawsets[name][key] = obs
            omitted = drop[key].mean(axis=-1)
            measures[key] = dict(
                ci95=np.percentile(obs, [2.5, 97.5]).tolist(),
                loco=[float(omitted.min()), float(omitted.max())],
            )
        out[name] = measures
    return out, drawsets
