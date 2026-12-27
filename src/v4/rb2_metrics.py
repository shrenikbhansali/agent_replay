"""Exact four-way choices, paired Ties scores, and seed/prompt uncertainty."""

from itertools import combinations
import numpy as np

DOMAINS = 5


def first(v):
    assert v.ndim == 3 and np.isfinite(v).all()
    top = v == v.max(-1, keepdims=True)
    return top[:, :, 0] / top.sum(-1)


def chance(v, k):
    """Condition on the correct answer being in the offered subset."""
    assert v.shape[-1] == 4 and k in range(1, 5)
    return np.mean([first(v[:, :, (0, *ids)]) for ids in combinations((1, 2, 3), k - 1)], 0)


def switched(x, y):
    """A shared random tiebreaker picks the same top item iff the best element of the
    union of maximizers is in their intersection."""
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
    a = x == x.max(-1, keepdims=True)
    b = y == y.max(-1, keepdims=True)
    return 1 - (a & b).sum(-1) / (a | b).sum(-1)


def margins(ref, sep, spread):
    """Combine the per-pair sufficient statistics specified by RewardBench 2."""
    assert ref.ndim == 2 and ref.shape == sep.shape == spread.shape and np.all(spread >= 0)
    positive = spread > 0
    limit = np.minimum(ref, sep)
    ratio = np.divide(limit, spread, where=positive, out=np.zeros_like(limit, dtype=float))
    norm = np.maximum(1, positive.sum(1))
    z = (positive * np.tanh(ratio - 1)).sum(1) / norm
    items = dict(
        ref=(ref > 0).mean(1),
        tied=(sep > 0).mean(1),
        margin=(sep > spread).mean(1),
        joint=(limit > spread).mean(1),
        adjustment=z,
    )
    final = sum(w * items[k] for k, w in zip(items, (0.30, 0.30, 0.20, 0.20, 0.01), strict=True))
    return final, {k: v.tolist() for k, v in items.items()}


def ties(score, x, mask):
    """Use intact ref/tied pairs. Output percentages on the published weighted scale."""
    selected = np.flatnonzero(mask & (x["section"] == DOMAINS))
    if not len(selected):
        return None, None
    rows = {}
    for i in selected:
        key = (int(x["unit"][i]), int(x["ref"][i]))
        assert key not in rows
        ids = x["index"][i]
        v = score[:, ids[ids >= 0]]
        n = int(x["right"][i])
        assert 0 < n < v.shape[1] and bool(key[1]) == (n == 1)
        lowest = v[:, :n].min(1)
        rows[key] = (lowest - v[:, n:].max(1), v[:, :n].max(1) - lowest)
    order = sorted({unit for unit, r in rows})
    assert len(order) * 2 == len(rows)
    ref = np.stack([rows[i, 1][0] for i in order], 1)
    sep = np.stack([rows[i, 0][0] for i in order], 1)
    spread = np.stack([rows[i, 0][1] for i in order], 1)
    value, details = margins(ref, sep, spread)
    return 100 * value, dict(
        units=len(order), terms=details, score=float(value.mean() * 100), seeds=(value * 100).tolist()
    )


def balanced(v, section):
    assert v.ndim == 2 and v.shape[1] == len(section) and set(section) == set(range(DOMAINS))
    return np.stack([v[:, section == j].mean(1) for j in range(DOMAINS)], 1)


def summary(v, section):
    z = balanced(v, section) * 100
    return dict(
        point=float(z.mean()),
        categories=z.mean(0).tolist(),
        seeds=z.mean(1).tolist(),
        micro=float(100 * v.mean()),
    )


def bootstrap(v, section, group, draws=10000, rngseed=146521):
    """Resample seeds jointly across categories and prompts separately within each category."""
    assert np.isfinite(v).all() and len(group) == v.shape[1]
    n = v.shape[0]
    rng = np.random.default_rng(rngseed)
    seeds = rng.multinomial(n, np.ones(n) / n, size=draws) / n
    agg = np.zeros((draws, n))
    for j in range(DOMAINS):
        sel = section == j
        order, ix = np.unique(group[sel], return_inverse=True)
        ix = ix.reshape(-1)
        x = np.zeros((len(order), n + 1))
        np.add.at(x, ix, np.column_stack((v[:, sel].T, np.ones(sel.sum()))))
        assert x[:, -1].sum() == sel.sum()
        rows, freq = np.unique(x, axis=0, return_counts=True)
        rep = rng.multinomial(len(order), freq / freq.sum(), size=draws) @ rows
        agg += rep[:, :-1] / rep[:, -1:]
    agg *= 100 / DOMAINS
    joint = (agg * seeds).sum(1)
    pct = lambda y: dict(
        ci95=np.percentile(y, [2.5, 97.5]).tolist(), ci975=np.percentile(y, [1.25, 98.75]).tolist()
    )
    return dict(**summary(v, section), joint=pct(joint), prompts=pct(agg.mean(1)), draws=draws)


def panel(scores, x, mask, comparisons, draws=10000):
    chosen = mask & (x["section"] < DOMAINS)
    section = x["section"][chosen]
    group = x["group"][chosen]
    idx = x["index"][chosen, :4]
    assert idx.min() >= 0 and all(np.isfinite(m).all() and m.ndim == 2 for m in scores.values())
    priorities = {key: s[:, idx] for key, s in scores.items()}
    top = {key: first(v) for key, v in priorities.items()}
    measures = {}
    for name, v in priorities.items():
        z = top[name]
        sixth, report = ties(scores[name], x, mask)
        w = summary(z, section)
        joint = (
            None if sixth is None else (np.sum(balanced(z, section), 1) * 100 + sixth) / (DOMAINS + 1)
        )
        strict = v[:, :, 0] > v[:, :, 1:].max(-1)
        extra = [float(summary(chance(v, k), section)["point"]) for k in (1, 2, 3)]
        assert abs(extra[0] - 100) < 1e-8
        measures[name] = dict(
            ordinary=w,
            regret=100 - w["point"],
            strict=summary(strict, section),
            ties=report,
            all_categories=float(joint.mean()) if joint is not None else None,
            by_size=extra + [w["point"]],
        )
    effects = {}
    for a, b in comparisons:
        p, q = priorities[a], priorities[b]
        changed = switched(p, q)
        baseline = None
        if len(p) > 1:
            within = np.stack(
                [switched(t[i], t[j]) for t in (p, q) for i, j in combinations(range(len(t)), 2)]
            )
            baseline = summary(within, section)
        effects[a + "_minus_" + b] = dict(
            delta=bootstrap(top[a] - top[b], section, group, draws),
            switched=bootstrap(changed, section, group, draws),
            between_seeds_same_policy=baseline,
            excess_disagreement=float(100 * balanced(changed, section).mean() - baseline["point"])
            if baseline
            else None,
        )
    return dict(
        rows=int(mask.sum()),
        ordinary=len(section),
        categories=np.bincount(section).tolist(),
        unique_normalized=len(set(group)),
        by_method=measures,
        contrasts=effects,
    )
