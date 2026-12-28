"""How much of pairwise evaluation noise can be removed at unchanged score cost?"""

from itertools import combinations
import numpy as np

PROTOCOL = "1105202f3e87e77c738cde978e89704cff790b4b17d491b80d7756733211eb1d"
REDRAW = 5120
SEED = 551901
M = 5
METHODS = ("sample", "same_side", "all_observed")
STATIC = ("released", "tight", "same_side", "all_observed", "all_slots")


def residual(z):
    """Covariances from centered two-way projections, separately for each kernel."""
    u = z.mean(axis=(0, 1))
    row = z.mean(1) - u
    col = z.mean(0) - u
    err = z - u - row[:, None, :] - col[None, :, :]
    n = err.shape[-1]
    flat = err.reshape((-1, n))
    return u, row.T @ row / len(row), col.T @ col / len(col), flat.T @ flat / len(flat)


def counts(z):
    """Separate check via joint counts of concordances sharing X or sharing Y."""
    a, b, m = z.shape
    total = z.reshape((-1, m)).sum(0)
    base = np.outer(total, total)
    cx = z.sum(1)
    cy = z.sum(0)
    f = z.reshape((-1, m))
    xx = a * (cx.T @ cx) - base
    yy = b * (cy.T @ cy) - base
    xy = (a * b) * (f.T @ f) - base - xx - yy
    v = float(a * a * b * b)
    return total / (a * b), xx / v, yy / v, xy / v


def components(x, y, method=residual, m=M):
    greater = x[:, None, :] > y[None, :, :]
    tie = x[:, None, :] == y[None, :, :]
    u1, a1, b1, c1 = method(greater.astype(np.int64))
    u2, a2, b2, c2 = method((greater | tie).astype(np.int64))
    u, a, b, c = method(2 * greater.astype(np.int64) + tie)
    side = np.outer(u1 - u2, u1 - u2) * 0.25
    a0 = (a1 + a2) / 2
    b0 = (b1 + b2) / 2
    c0 = (c1 + c2) / 2
    base = (side + a0 + b0) / m
    return u / 2, dict(
        coin=side / m,
        positive=a0 / m,
        negative=b0 / m,
        interaction=c0 / m,
        sample=base + c0 / m,
        same_side=base + 2 * (1 - 2.0 ** (-m)) * c0 / (m * m),
        all_observed=(a + b + c / m) / (4 * m),
    )


def moments(labels, score):
    assert labels.dtype == bool and score.shape[:2] == labels.shape
    means = []
    acc = {}
    for y, z in zip(labels, score, strict=True):
        assert y.any() and (~y).any()
        x, w = z[y], z[~y]
        u, estimators = components(x, w)
        uu, other = components(x, w, counts)
        means.append(u)
        np.testing.assert_allclose(u, uu, atol=1e-14)
        for k, a in estimators.items():
            np.testing.assert_allclose(a, other[k], atol=2e-15)
            acc[k] = acc.get(k, 0) + a
    return np.mean(means, 0), {k: v / (len(labels) ** 2) for k, v in acc.items()}


def roll(good, bad, orient):
    """Arrays have arbitrary common leading axes then [5 occurrences, models]."""
    m = good.shape[-2]
    assert good.shape == bad.shape and orient.shape == good.shape[:-1]
    good = good[..., :, None, :]
    bad = bad[..., None, :, :]
    both = 2 * (good > bad).astype(np.int8) + (good == bad)
    a = both + (1 - 2 * orient.astype(np.int8))[..., None, None] * (both == 1)
    sides = orient[..., None, :] == orient[..., :, None]
    raw = np.trace(a, axis1=-3, axis2=-2) / (2 * m)
    w = sides / sides.sum(-1, keepdims=True)
    conditional = np.einsum("...ij,...ijk->...k", w, a) / (2 * m)
    crossed = both.sum(axis=(-3, -2)) / (2 * m * m)
    return np.stack([raw, conditional, crossed])


def published(labels, score, pairs):
    r = np.arange(len(labels))[:, None]
    x, y = pairs.transpose(2, 0, 1)
    left = labels[r, x]
    assert np.all(left != labels[r, y])
    a = np.where(left, x, y)
    b = np.where(left, y, x)
    return roll(score[r, a], score[r, b], left).mean(1)


def redraw(labels, score, rng, iterations=REDRAW):
    size = 32
    n, k = labels.shape
    assert k == 32 and iterations % size == 0
    ids = np.argsort(~labels, axis=1, kind="stable")
    counts = labels.sum(1)[None, :, None]
    rows = np.arange(n)[None, :, None]
    batches = []
    for _ in range(iterations // size):
        dims = (size, n, M)
        a = ids[rows, (rng.random(dims) * counts).astype(int)]
        b = ids[rows, counts + (rng.random(dims) * (k - counts)).astype(int)]
        assert labels[rows, a].all() and not labels[rows, b].any()
        side = rng.random(dims) < 0.5
        q = roll(score[rows, a], score[rows, b], side)
        # On a size-five sample a denominator of 600 suffices for every rule.
        scaled = q * 600
        assert np.abs(scaled - np.rint(scaled)).max() < 1e-9
        batches.append(np.rint(scaled).astype(np.int32).sum(axis=2) / (600 * n))
    return np.concatenate(batches, 1)


def coefficients(m):
    pairs = list(combinations(range(m), 2))
    z = np.eye(m)
    return np.vstack([z, np.array([z[a] - z[b] for a, b in pairs])]), pairs


def estimate(z):
    return dict(
        mean=float(z.mean()),
        mcse=float(z.std(ddof=1) / np.sqrt(len(z))) if len(z) > 1 else 0.0,
    )


def action(panel, full, utility, ids):
    """Deployment among the metric leaders with uniform resolution of ties."""
    v = np.atleast_2d(panel)[:, ids]
    assert v.ndim == 2
    ref = full[ids]
    top = utility[ids]
    i, j = np.triu_indices(len(ids), 1)
    before = np.sign(np.round(ref[i] - ref[j], 11))
    after = np.sign(np.round(v[:, i] - v[:, j], 11))
    votes = np.round(v - v.max(1, keepdims=True), 11) == 0
    choice = votes / votes.sum(1, keepdims=True)
    membership = np.round(ref - ref.max(), 11) == 0
    return dict(
        leaders=(np.asarray(ids)[votes[0]].tolist() if len(v) == 1 else []),
        share=choice.mean(0).tolist(),
        reversals=estimate((after * before < 0).sum(1)),
        new_ties=estimate(((after == 0) & (before != 0)).sum(1)),
        identifies=estimate(choice @ membership),
        loss_pp=estimate(100 * (ref.max() - choice @ ref)),
        utility=estimate(100 * (choice @ top)),
        utility_loss=estimate(100 * (top.max() - choice @ top)),
    )


def describe(panel):
    mu = panel["all_slots"]
    v = panel["moments"]
    sims = panel["trials"]
    h = len(mu)
    design, pairs = coefficients(h)
    raw = {}
    for k, s in v.items():
        q = ((design @ s) * design).sum(1)
        assert q.min() > -1e-14
        raw[k] = np.maximum(q, 0) * 10000
    stats = {}
    for j, k in enumerate(METHODS):
        pred = np.sqrt(raw[k])
        actual = np.std(sims[j] @ design.T, axis=0, ddof=1) * 100
        good = pred > 1e-9
        err = actual[good] / pred[good] - 1
        frac = 1 - raw[k] / np.where(raw["sample"] > 0, raw["sample"], np.nan)
        assert np.isfinite(frac).all() and frac.min() > -1e-8
        stats[k] = dict(
            sd_pp=pred.tolist(),
            simulation_sd_pp=actual.tolist(),
            reduction=frac.tolist(),
            median_error=float(np.median(np.abs(err))),
            max_error=float(np.max(np.abs(err))),
        )
    np.testing.assert_allclose(
        raw["sample"],
        sum(raw[k] for k in ("positive", "negative", "coin", "interaction")),
        atol=1e-11,
    )
    out = dict(
        variances_pp2={k: q.tolist() for k, q in raw.items()},
        methods=stats,
        pairs=[list(p) for p in pairs],
        count=panel["n"],
        trials=len(sims[0]),
    )
    lists = {
        "original": list(range(13)),
        "expanded": list(range(16)),
        "new": list(range(13, 16)),
    }
    out["subsets"] = {}
    for name, ids in lists.items():
        view = [h + j for j, (a, b) in enumerate(pairs) if a in ids and b in ids]
        prev = sorted(ids, key=lambda z: -panel["released"][z])[:2]
        anchor = h + pairs.index(tuple(sorted(prev)))
        summary = {}
        for k, body in stats.items():
            summary[k] = {}
            for metric in ("sd_pp", "reduction"):
                a = np.array(body[metric])
                summary[k][metric] = dict(
                    typical=float(np.median(a[view])),
                    leader_gap=float(a[anchor]),
                    single=float(np.median(a[ids])),
                )
        static = {k: action(panel[k], mu, panel["utility"], ids) for k in STATIC}
        actual = {
            k: action(x, mu, panel["utility"], ids)
            for k, x in zip(METHODS, sims, strict=True)
        }
        out["subsets"][name] = dict(
            ids=ids, leader_pair=prev, summary=summary, fixed=static, redrawn=actual
        )
    out["scores"] = {k: (100 * panel[k]).tolist() for k in (*STATIC, "utility")}
    return out


def merge(panels):
    n = len(panels)
    return dict(
        n=sum(p["n"] for p in panels),
        moments={
            k: sum(p["moments"][k] for p in panels) / n**2 for k in panels[0]["moments"]
        },
        **{k: sum(p[k] for p in panels) / n for k in (*STATIC, "trials", "utility")},
    )
