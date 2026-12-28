"""Measurement with four ordered answers. All decisions share the same score vector."""

import numpy as np

NAMES = "ABCD"
PAIRS = tuple((i, j) for i in range(4) for j in range(i + 1, 4))
BOOT = 10000


def dec(x):
    return 0.5 + 0.5 * np.sign(x)


def scores_columns(x, neg):
    """A,B,C,D in descending grade order. Ties receive uniform probability."""
    assert x.ndim == 2 and x.shape[1] == 4 and len(neg) == len(x)
    assert np.isfinite(x).all() and np.isin(neg, [1, 2, 3]).all()
    stats = {}
    for i, j in PAIRS:
        key = NAMES[i] + NAMES[j]
        gap = x[:, i] - x[:, j]
        stats[key] = dec(gap)
        stats["margin_" + key] = gap
    for start, key in [(0, "all"), (1, "remove")]:
        part = x[:, start:]
        best = part == part.max(1, keepdims=True)
        weights = best / best.sum(1, keepdims=True)
        stats[key + "_correct"] = weights[:, 0]
        stats[key + "_rank"] = weights @ np.arange(start + 1, 5)
        stats[key + "_worst"] = weights[:, -1]
    stats["role_pair"] = dec(x[:, 0] - x[np.arange(len(x)), neg])
    stats["rank_B"] = 1 + stats["AB"] + (1 - stats["BC"]) + (1 - stats["BD"])
    stats["best_to_fallback"] = stats["remove_correct"] - stats["all_correct"]
    return stats


def draws(x, groups, strata, reps, rng):
    """Paired resampling by question. Share draws if clusters cross cells."""
    group, ix = np.unique(groups, return_inverse=True)
    level = np.unique(strata)
    assert len(level) in (1, 2)
    means = []
    tables = []
    for s in level:
        seen = strata == s
        total = np.bincount(ix[seen], minlength=len(group))
        y = np.zeros((len(group), x.shape[1]))
        np.add.at(y, ix[seen], x[seen])
        means.append(y.sum(0) / total.sum())
        tables.append((y, total))
    center = np.mean(means, 0)
    separate = sum(np.count_nonzero(q) for _, q in tables) == len(group)

    def batch(count, n):
        return rng.integers(0, n, size=(count, n))

    result = []
    for j in range(0, reps, 128):
        count = min(128, reps - j)
        if not separate:
            common = batch(count, len(group))
            ok = np.logical_and.reduce([q[common].sum(1) > 0 for _, q in tables])
            while not np.all(ok):
                common[~ok] = batch(int((~ok).sum()), len(group))
                ok = np.logical_and.reduce([q[common].sum(1) > 0 for _, q in tables])
        parts = []
        for y, q in tables:
            if separate:
                pos = np.flatnonzero(q)
                which = pos[batch(count, len(pos))]
            else:
                which = common
            w = np.zeros((count, len(q)))
            np.add.at(w, (np.arange(count)[:, None], which), 1)
            parts.append((w @ y) / (w @ q)[:, None])
        result.append(np.mean(parts, 0))
    return center, np.percentile(np.concatenate(result, axis=0), [2.5, 97.5], axis=0)


def pair_summary(a, b, grp, strata=None, reps=0, seed=5802):
    """A is the policy rejecting the better answer. Intervals condition on fitted models."""
    n = len(grp)
    if not n:
        return dict(n=0)
    if strata is None:
        strata = np.zeros(n, int)
    assert a.keys() == b.keys() and len(strata) == n
    labels = list(a)
    x, y = [np.column_stack(list(z.values())) for z in (a, b)]
    assert x.shape == y.shape == (n, len(labels))
    data = np.hstack((x, y, x - y))
    assert np.isfinite(data).all()
    sizes = [int((strata == k).sum()) for k in np.unique(strata)]
    ans = dict(n=n, groups=len(set(grp)), strata=sizes)
    if reps:
        avg, ci = draws(data, grp, strata, reps, np.random.default_rng(seed))
    else:
        avg = np.mean([data[strata == k].mean(0) for k in np.unique(strata)], axis=0)
    for m, tag in enumerate(("first", "second", "difference")):
        z = {}
        for j, name in enumerate(labels, start=m * len(labels)):
            info = dict(mean=float(avg[j]))
            if reps:
                info["ci95"] = ci[:, j].tolist()
            z[name] = info
        ans[tag] = z
    return ans


def take(z, k):
    return {m: x[k] for m, x in z.items()}


def panels(m, o, aux, filters, reps=BOOT, details=True):
    roles, group = aux["role"], aux["query_group"]
    n = len(group)
    assert roles.shape == (n, 2)
    cols = [scores_columns(x, r) for x, r in zip([m, o], roles.T, strict=True)]
    grid = {}
    if details:
        for s in range(1, 4):
            for t in range(1, 4):
                k = (roles[:, 0] == s) & (roles[:, 1] == t)
                grid[NAMES[s] + NAMES[t]] = pair_summary(
                    *[take(x, k) for x in cols], group[k]
                )
    high = roles[:, 0] < roles[:, 1]
    a, b = [
        {key: np.where(high, x[key], y[key]) for key in x}
        for x, y in (cols, cols[::-1])
    ]
    different = {}
    for i, j in [(1, 3), (1, 2), (2, 3)]:
        k0 = (roles.min(1) == i) & (roles.max(1) == j)
        tag = NAMES[i] + NAMES[j]
        if not details and tag != "BD":
            continue
        subsets = {"all": k0}
        if details and tag == "BD":
            subsets.update({k: k0 & p for k, p in filters.items()})
        info = {}
        for key, k in subsets.items():
            if not k.any():
                info[key] = dict(n=0)
                continue
            levels = high[k].astype(int)
            sa, sb = take(a, k), take(b, k)
            q = group[k]
            bstrap = reps if tag == "BD" and key == "all" else 0
            core = pair_summary(sa, sb, q, levels, bstrap)
            core["counts"] = [int(np.sum(levels == v)) for v in (1, 0)]
            core["both_cells"] = bool(0 < levels.sum() < len(q))
            if not core["both_cells"]:
                # Never describe an observed single cell as a two-cell contrast.
                core["incomplete"] = True
            if tag == "BD" and key == "all":
                core["pooled"] = pair_summary(sa, sb, q)
                by_cell = {}
                for v, t in [(1, "mean_rejects_B"), (0, "overall_rejects_B")]:
                    ok = levels == v
                    by_cell[t] = pair_summary(take(sa, ok), take(sb, ok), q[ok])
                core["by_cell"] = by_cell
                if bstrap:
                    core["passed"] = bool(
                        core["both_cells"]
                        and all(
                            z["difference"]["BC"]["mean"] < 0 for z in by_cell.values()
                        )
                        and core["difference"]["BC"]["ci95"][1] < 0
                    )
                    core["below_half"] = bool(
                        core["passed"] and core["first"]["BC"]["ci95"][1] < 0.5
                    )
                    ci = core["difference"]["all_correct"]["ci95"]
                    core["equivalent_top"] = bool(
                        core["both_cells"] and ci[0] >= -0.03 and ci[1] <= 0.03
                    )
            info[key] = core
        different[tag] = info
    return dict(grid=grid, ordered=different)


def analyze(aux, values, length, reps=BOOT):
    """Map shuffled per-response scores back to descending source quality."""
    order = aux["read"]
    assert order.shape == length.shape and (length > 0).all()
    ids = np.arange(len(order))[:, None]
    l = length[ids, order]
    base = values["base"][ids, order]
    total = base.sum(-1)
    transformed = []
    for k in ("mean", "overall"):
        z = values[k][ids, order]
        raw = z.sum(-1)
        transformed.append(
            dict(
                gain=raw - total,
                raw=raw,
                body=z[:, :, 0] - base[:, :, 0],
                per_gain=(raw - total) / (l + 1),
                per_raw=raw / (l + 1),
                shortest=-l,
                longest=l,
                sft=total,
            )
        )
    grade, axes = aux["grade"], aux["axes"]
    delta = grade[:, :, 1] - grade[:, :, 2]
    filters = dict(
        close=5 * np.abs(l[:, 1] - l[:, 2]) <= l[:, 1:3].max(1),
        large=(delta >= np.median(delta, axis=0)).all(1),
        strict=(axes[:, 1] > axes[:, 2]).all(1),
        weak=(axes[:, 1] >= axes[:, 2]).all(1),
    )
    results = {
        k: panels(
            m, transformed[1][k], aux, filters, reps if k == "gain" else 0, k == "gain"
        )
        for k, m in transformed[0].items()
    }
    assert all(
        results[k]["ordered"]["BD"]["all"]["difference"]["BC"]["mean"] == 0
        for k in ("sft", "shortest", "longest")
    )
    return dict(
        draws=reps, median_gaps=np.median(delta, axis=0).tolist(), views=results
    )
