"""Decision-theoretic readout of complete rated lists. No model calls."""

from collections import defaultdict
from itertools import combinations
import numpy as np

FIELDS = (
    "sum",
    "best",
    "worst",
    "dominated",
    "helpfulness",
    "correctness",
    "coherence",
    "complexity",
    "verbosity",
    "tokens",
    "characters",
)


def choice(features, priority, size):
    """Exact expectation over equally likely size-k subsets, then among tied winners.

    features is [question, option, 7] = 5 rubric items and two lengths.
    priority is [seed, policy, question, option]. The last axis is maximized.
    'dominated' is measured within the offered set, not the parent list.
    """
    b, m, n = features.shape
    assert n == 7 and 1 <= size <= m and priority.ndim == 4 and priority.shape[-2:] == (b, m)
    assert np.isfinite(priority).all() and np.isfinite(features).all()
    assert ((features[..., :5] >= 0) & (features[..., :5] <= 4)).all()
    out = np.zeros((*priority.shape[:-1], len(FIELDS)))
    weight = 0
    for subset in combinations(range(m), size):
        p = priority[..., list(subset)]
        f = features[:, list(subset), :]
        g = f[:, :, :4]
        quality = g.sum(-1)
        hi = quality == quality.max(-1, keepdims=True)
        lo = quality == quality.min(-1, keepdims=True)
        dom = (g[:, :, None, :] < g[:, None, :, :]).all(-1).any(-1)
        valued = np.concatenate((np.stack((quality, hi, lo, dom), -1), f), -1)
        w = (p == p.max(-1, keepdims=True)).astype(float)
        w /= w.sum(-1, keepdims=True)
        out += np.einsum("spqm,qmf->spqf", w, valued)
        weight += 1
    return out / weight


def grouped(y, labels):
    """Estimate on normalized prompt means, retaining paired seeds for each unit."""
    assert len(labels) == y.shape[-2] > 0
    if len(labels) == len(set(labels)):
        return y
    by = defaultdict(list)
    for i, k in enumerate(labels):
        by[k].append(i)
    return np.stack([y[..., z, :].mean(-2) for z in by.values()], -2)


def stats(x):
    """One policy or paired difference, with dimensions seed x prompt x metric."""
    assert x.ndim == 3 and x.shape[2] == len(FIELDS) and np.isfinite(x).all()
    z = x.mean(0)
    mu = z.mean(0)
    ci = None
    if len(z) > 1:
        se = z.std(0, ddof=1) / np.sqrt(len(z))
        ci = np.stack([mu - 1.96 * se, mu + 1.96 * se]).tolist()
    return dict(means=mu.tolist(), ci95=ci, seeds=x.mean(1).tolist() if len(x) > 1 else None)


def analyze(features, rewards, labels, pairs):
    """Compute outcomes for all complete lists and all subsets of the four-answer lists."""
    slots = defaultdict(list)
    for j, f in enumerate(features):
        assert len(f) >= 2
        slots[len(f)].append(j)
    assert len(labels) == len(features) > 0 and all(a in rewards and b in rewards for a, b in pairs)
    assert all(len(r) == len(features) for r in rewards.values())
    names = [
        "uniform",
        "oracle",
        "floor",
        "short_tokens",
        "long_tokens",
        "short_chars",
        "long_chars",
        *rewards,
    ]
    assert len(names) == len(set(names))
    aggregate = defaultdict(list)
    idx = defaultdict(list)
    for n, order in slots.items():
        f = np.stack([features[j] for j in order])
        q = f[..., :4].sum(-1)
        other = [np.stack([r[j] for j in order], axis=1) for r in rewards.values()]
        seeds = other[0].shape[0]
        scores = np.stack(
            [
                np.broadcast_to(a, (seeds, *a.shape))
                for a in (0 * q, q, -q, -f[..., 5], f[..., 5], -f[..., 6], f[..., 6])
            ]
            + other,
            axis=1,
        )
        close = 10 * f[..., 5].max(-1) <= 11 * f[..., 5].min(-1)
        for k in range(1, n + 1) if n == 4 else (n,):
            z = choice(f, scores, k)
            assert np.all(z[:, 2, :, 0, None] <= z[..., 0].transpose(0, 2, 1) + 1e-10)
            assert np.all(z[:, 1, :, 0, None] >= z[..., 0].transpose(0, 2, 1) - 1e-10)
            if k == 1:
                assert np.max(np.abs(z - z[:, :1])) < 1e-10
            if n == 4:
                key = f"four_{k}"
                aggregate[key].append(z)
                idx[key].extend(order)
                if close.any():
                    aggregate[key + "_close"].append(z[:, :, close])
                    idx[key + "_close"].extend(np.asarray(order)[close])
            if k == n:
                aggregate["complete"].append(z)
                idx["complete"].extend(order)
    panels = {}
    for key, block in aggregate.items():
        y = grouped(np.concatenate(block, 2), [labels[j] for j in idx[key]])
        data = {name: y[:, s] for s, name in enumerate(names)}
        base = data["uniform"]
        pairs_out = {a + "_minus_" + b: stats(data[a] - data[b]) for a, b in pairs}
        values = {a: stats(vec) for a, vec in data.items()}
        diffs = {a: stats(vec - base) for a, vec in data.items() if a != "uniform"}
        panels[key] = dict(
            prompts=y.shape[2],
            lists=len(idx[key]),
            methods=values,
            minus_uniform=diffs,
            paired=pairs_out,
        )
    return dict(metrics=list(FIELDS), panels=panels)
