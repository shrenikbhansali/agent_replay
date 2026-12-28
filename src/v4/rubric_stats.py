"""Distinguish learning the grading rule from reconstructing a known comparison."""

import numpy as np
from .rubric_design import GROUPS, SOURCES, screen


def win(x):
    return 0.5 + 0.5 * np.sign(x)


def summary(x, g):
    assert x.ndim == g.ndim == 1 and len(x) == len(g) and np.isfinite(x).all()
    if not len(x):
        return dict(n=0, prompts=0)
    groups, ix = np.unique(g, return_inverse=True)
    avg = np.bincount(ix, weights=x) / np.bincount(ix)
    m = float(avg.mean())
    n = len(avg)
    out = dict(
        n=len(x),
        prompts=len(groups),
        mean=m,
        median=float(np.median(avg)),
        change_sum=float(x.sum()),
    )
    if n > 1:
        hw = 1.96 * float(avg.std(ddof=1)) / float(np.sqrt(n))
        out["ci95"] = [m - hw, m + hw]
    return out


def ridge(delta, train):
    """No intercept or grade. Equivalent to including the reversed pair at half weight."""
    assert train.dtype == bool and len(train) == len(delta) and train.any()
    scale = np.sqrt(np.mean(np.square(delta[train]), axis=0))
    x = delta / np.where(scale > 0, scale, 1.0)
    fit = x[train]
    w = np.linalg.solve(fit.T @ fit + np.eye(fit.shape[1]), fit.sum(0))
    return x @ w


def assignment(b, role, length, train):
    n = len(role)
    g = b["generator"]
    names = np.eye(int(g.max()) + 1)[g]
    pos = np.broadcast_to(np.eye(4), (n, 4, 4))
    short = np.concatenate(
        [np.log(length)[:, :, None], b["chars"][:, :, None], names], axis=2
    )
    full = np.concatenate([short, pos], axis=2)
    prior = {}
    for k, feat in (("basic", short), ("metadata", full)):
        chosen = feat[np.arange(n), role[:, 0]]
        second = feat[np.arange(n), role[:, 1]]
        prior[k] = ridge(chosen - second, train)
    return prior


def fit_prediction(b, l):
    role = b["role"]
    seen = role[:, 3:, 0].max(1) >= 0
    absent = role[:, 0, 0] >= 0
    train = seen & ~np.isin(b["query_group"], b["query_group"][absent])
    assert not set(b["query_group"][train]) & set(b["query_group"][absent])
    n = len(l)
    ix = np.full((n, 2), -1, int)
    ix[seen] = np.max(role[seen, 3:], axis=1)
    ix[absent] = role[absent, 0]
    assert np.min(ix[train | absent]) >= 0
    return assignment(b, ix, l, train), int(train.sum())


def scores(s, l):
    out = {}
    for k in SOURCES:
        out[k] = (s[k] - s["base"]).sum(2)
    out["contrast"] = out["mean"] - out["overall"]
    out["body"] = (s["mean"] - s["overall"])[:, :, 0]
    out["token"] = out["contrast"] / (l + 1)
    out["length"] = l
    out["early"] = np.broadcast_to(-np.arange(4), l.shape)
    return out


def choice(matrix):
    assert matrix.ndim == 2 and matrix.shape[1] == 4 and np.isfinite(matrix).all()
    top = matrix == matrix.max(1, keepdims=True)
    return top / top.sum(1, keepdims=True)


def ranking(u, grade, idx, g):
    n = len(idx)
    row = np.arange(n)
    weights = {k: choice(u[k]) for k in SOURCES}
    weights.update(
        long=choice(u["length"]),
        short=choice(-u["length"]),
        uniform=np.ones((n, 4)) * 0.25,
    )
    assert np.array_equal(grade.argmax(2), idx)
    out = {}
    for k, w in weights.items():
        out[k] = {}
        for a, name in enumerate(SOURCES):
            out[k][name] = dict(
                selected=summary(w[row, idx[:, a]], g),
                grade=summary((w * grade[:, a]).sum(1), g),
            )
    compare = {
        "disagree": summary(1 - (weights["mean"] * weights["overall"]).sum(1), g),
        "both_winners": summary(
            weights["mean"][row, idx[:, 0]] * weights["overall"][row, idx[:, 1]], g
        ),
    }
    for j, key in enumerate(SOURCES):
        compare[key] = {}
        for alt, w in weights.items():
            diff = weights[key] - w
            compare[key][alt] = dict(
                hit=summary(diff[row, idx[:, j]], g),
                grade=summary((diff * grade[:, j]).sum(1), g),
            )
    return dict(scores=out, comparison=compare)


def evaluate(u, idx, g, origin, gens, prior=None):
    n = len(idx)
    r = np.arange(n)
    a, b = idx.T
    assert np.all(a != b)
    change = {k: w[r, a] - w[r, b] for k, w in u.items()}
    m, o = change["mean"], change["overall"]
    d = change["contrast"]
    assert np.allclose(d, m - o)
    winner = win(d)
    length = u["length"]
    long = change["length"]
    signs = dict(
        complete=np.ones(n, bool),
        near=np.abs(long) * 10 <= np.maximum(length[r, a], length[r, b]),
        same=long == 0,
        longer=long > 0,
        shorter=long < 0,
    )
    roles = dict(earlier=change["early"] > 0, later=change["early"] < 0)
    results = dict(
        contrast=winner,
        body=win(change["body"]),
        token=win(change["token"]),
        longer=win(long),
        earlier=win(change["early"]),
        m_wins=win(m),
        o_wins=win(-o),
        opposed=win(-m * o),
        both=win(m) * win(-o),
        margin=d,
        zero=(d == 0) * 1.0,
    )
    if prior:
        results.update({k: win(y) for k, y in prior.items()})
    slices = {}
    for k, mask in {**signs, **roles}.items():
        if mask.any():
            slices[k] = {key: summary(v[mask], g[mask]) for key, v in results.items()}

    def subgroups(cat):
        return {
            str(int(z)): summary(winner[cat == z], g[cat == z]) for z in np.unique(cat)
        }

    more = dict(
        origin=subgroups(origin),
        mean_generator=subgroups(gens[r, a]),
        overall_generator=subgroups(gens[r, b]),
    )
    rec = dict(views=slices, composition=more)
    if "longer" in slices and "shorter" in slices:
        rec["balanced"] = float(
            np.mean([slices[k]["contrast"]["mean"] for k in ("longer", "shorter")])
        )
    if prior:
        rec["paired"] = {
            k: summary(winner - results[k], g) for k in ["longer", "earlier", *prior]
        }
        rec["direction"] = slices["complete"]["contrast"].get("ci95", [0])[0] > 0.5
        rec["superior"] = all(
            x.get("ci95", [-1])[0] > 0 for x in rec["paired"].values()
        )
    return rec


def analyze(b, s, l):
    grade = b["grade"]
    has = screen(b["role"], grade)
    masks = {key: (i, has[:, i]) for i, key in enumerate(GROUPS)}
    for i, label in enumerate(("absent", "common")):
        masks[label + "_primary"] = (i, has[:, i] & ~b["exclude"][:, 0])
        masks[label + "_strict"] = (i, has[:, i] & ~b["exclude"].any(1))
    predictions, count = fit_prediction(b, l)
    values = scores(s, l)
    all_results = {}
    for key, (k, mask) in masks.items():
        idx = b["role"][mask, k]
        groups = b["query_group"][mask]
        card = dict(n=len(idx), prompts=len(np.unique(groups)))
        if len(idx):
            obs = {name: v[mask] for name, v in values.items()}
            if k != 1:
                prior = (
                    {name: v[mask] for name, v in predictions.items()}
                    if k == 0
                    else None
                )
                card["pair"] = evaluate(
                    obs, idx, groups, b["origin"][mask], b["generator"][mask], prior
                )
            if k != 2:
                card["list"] = ranking(obs, grade[mask], idx, groups)
        all_results[key] = card
    return dict(metadata_training=count, panels=all_results)
