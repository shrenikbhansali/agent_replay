"""Score once before consulting hidden labels. Percentages in these records are fractions."""

import numpy as np
from .one_design import KINDS, exact

BUDGETS = (1, 5, 10, 20, 50, 100)
DRAWS = 2000
SEED = 149172


def scores(doc, length):
    """Only visible comparisons in visible order, conditional log probability sums and lengths."""
    assert all(v.shape == length.shape for v in doc.values())
    assert length.ndim == 2 and length.shape[1] == 2 and length.min() > 0
    assert all(np.isfinite(z).all() and z.max() <= 0 for z in doc.values())
    gap = lambda a: a[:, 0] - a[:, 1]
    h, v, b = (doc[k] for k in ("hidden", "visible", "reference"))
    u, z, r = gap(h), gap(v), gap(b)
    gv, opposes = z - r, r - u
    lo = np.minimum(abs(gv), abs(opposes))
    reject = (b - h)[:, 0]
    length = length.astype(np.float64)
    out = dict(
        opposes=opposes,
        difference=abs(z - u),
        signed=z - u,
        minimum=np.minimum(gv, opposes),
        disagreement=np.sign(gv * opposes) * lo,
        raw=-u,
        own=gv,
        relative=abs(gap(length)) / np.maximum(*length.T),
        signed_length=gap(length),
        per_token=gap((b - h) / length),
        demotes=reject,
        drop=(v - h)[:, 0],
        drop_per_token=reject / length[:, 0],
    )
    if "prm" in doc:
        out["unrelated"] = gap(doc["prm"]) - u
    assert all(np.isfinite(d).all() for d in out.values())
    return out


def rankings(points, ids):
    assert len(set(ids)) == len(ids)
    tie = np.array([exact(k) for k in ids], dtype="S64")
    return {k: np.lexsort((tie, -p)) for k, p in points.items()}


def metrics(s, y):
    """Tie-block midranks and step average precision for descending, already sorted scores."""
    n = len(y)
    assert n and len(s) == n and (s[1:] <= s[:-1]).all()
    yes = int(y.sum())
    if not 0 < yes < n:
        return dict(auc=None, average_precision=float(yes > 0) if yes else None)
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]) + 1, n]
    hits = np.cumsum(y, dtype=np.int64)[ends - 1]
    negatives = ends - hits
    added = np.diff(np.r_[0, hits])
    smaller = n - yes - negatives
    pair = np.dot(added, smaller + np.diff(np.r_[0, negatives]) / 2)
    ap = np.dot(added, hits / ends)
    return dict(auc=float(pair / yes / (n - yes)), average_precision=float(ap / yes))


def ratio(x, y):
    return float(x / y) if y else None


def results(which, roles, strata=False):
    assigned = roles[which]
    out = dict(inspected=len(assigned))
    for j, name in ((1, "reversal"), (2, "rejection")):
        matched = int(assigned[:, j].sum())
        out[name] = dict(
            hits=matched,
            precision=ratio(matched, len(assigned)),
            recall=ratio(matched, int(roles[:, j].sum())),
        )
        if strata:
            ix = assigned[:, j] == 0
            cnt = np.bincount(assigned[ix, 0], minlength=len(KINDS))
            out[name]["false_alarms"] = dict(zip(KINDS, cnt.tolist(), strict=True))
            assert cnt.sum() + matched == len(assigned)
    return out


def budget(n, percent):
    return (n * percent + 99) // 100


def selected(weights, ordered, k, order):
    """Return integer hits among the first k selected items in each resampled list."""
    count = weights[:, order]
    before = np.cumsum(count, axis=1, dtype=np.int64) - count
    take = np.minimum(count, np.maximum(k[:, None] - before, 0))
    assert np.array_equal(take.sum(axis=1), k)
    return np.sum(take * ordered[None, :], axis=1)


def bootstrap(rank, y, groups, draws=DRAWS, seed=SEED):
    """Reuse a single cluster draw for both priority rules, replenishing each budget."""
    n = len(y)
    uniq, ix = np.unique(groups, return_inverse=True)
    assert len(groups) == n and n and (y >= 0).all() and (y <= 1).all()
    rng = np.random.default_rng(seed)
    a, b = (rank[k] for k in ("opposes", "difference"))
    out = []
    for start in range(0, draws, 32):
        k = min(draws - start, 32)
        g = len(uniq)
        index = rng.integers(g, size=(k, g)) + g * np.arange(k)[:, None]
        count = np.bincount(index.ravel(), minlength=g * k).reshape(k, g)[:, ix]
        sample = budget(count.sum(1), 5)
        x = selected(count, y[a], sample, a)
        z = selected(count, y[b], sample, b)
        pos = np.sum(count * y, axis=1)
        recall = np.divide(x, pos, out=np.full(k, np.nan), where=pos > 0)
        out.append(np.stack((x / sample, recall, (x - z) / sample), axis=1))
    sim = np.concatenate(out, axis=0)
    clean = np.isfinite(sim[:, 1])
    ci = dict(seed=seed, draws=draws, undefined_recall=int((~clean).sum()))
    real = budget(n, 5)
    x, z = (int(y[v[:real]].sum()) for v in (a, b))
    for j, (k, v) in enumerate(
        [
            ("precision", x / real),
            ("recall", ratio(x, int(y.sum()))),
            ("difference_in_precision", (x - z) / real),
        ]
    ):
        val = sim[np.isfinite(sim[:, j]), j]
        ci[k] = dict(
            point=v, ci95=np.percentile(val, [2.5, 97.5]).tolist() if len(val) else None
        )
    return ci


def analyze(points, rows, flags, groups, cutoff, draws=DRAWS):
    n = len(flags)
    assert len(groups) == n and len(rows["opposes"]) == n
    full = np.ones(n, bool)
    clean = ~np.isin(flags[:, 0], [KINDS.index(k) for k in ("multiple", "degenerate")])
    out = dict(
        n=n,
        prompts=len(np.unique(groups)),
        reversal=int(flags[:, 1].sum()),
        rejection=int(flags[:, 2].sum()),
        inference=bootstrap(rows, flags[:, 1], groups, draws),
        fixed={},
        populations={},
    )
    for method, score, mark in [
        ("difference", points["difference"], cutoff),
        ("opposes", points["opposes"], 0),
        ("demotes", points["demotes"], 0),
        ("opposite_signs", points["disagreement"], 0),
        ("oriented_signs", points["minimum"], 0),
    ]:
        sel = score >= mark if mark else score > 0
        out["fixed"][method] = dict(
            cutoff=float(mark),
            zero=int((score == 0).sum()),
            **results(sel, flags, True),
        )
    for part, keep in [("all", full), ("no_ambiguity", clean)]:
        valid = flags[keep]
        where = np.cumsum(keep) - 1
        aggregate = dict(
            n=len(valid),
            reversal=int(valid[:, 1].sum()),
            rejection=int(valid[:, 2].sum()),
            ranking={},
        )
        for k, loc in rows.items():
            if part == "no_ambiguity" and k not in ("opposes", "difference", "demotes"):
                continue
            idx = loc[keep[loc]]
            s, y = points[k][idx], flags[idx]
            rec = dict(
                reversal=metrics(s, y[:, 1]), rejection=metrics(s, y[:, 2]), budgets={}
            )
            for percent in BUDGETS:
                take = budget(len(idx), percent)
                item = results(where[idx[:take]], valid, strata=percent == 5)
                rec["budgets"][str(percent)] = dict(cutoff=float(s[take - 1]), **item)
            aggregate["ranking"][k] = rec
        out["populations"][part] = aggregate
    return out
