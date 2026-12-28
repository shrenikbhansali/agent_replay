"""Matched-cost two-pass designs for scoring a panel of joint judges.

cells[r,i,j,s,k] is the correctness credit of judge k on row r when
preferred occurrence i meets alternative j. s=0 puts i on the left.
Only synthetic examples or aggregate statistics are public.
"""

import numpy as np
from itertools import permutations
from functools import lru_cache
from math import factorial
from variance import coefficients, estimate

SEED = 552913
DRAWS = 5120
NAMES = ("mirror", "independent", "change", "single")
PROTOCOL = "3e6f1b122860a0aa239a5fce9ca13170fd0bc04d51d0cc95ace728fe2f05c497"


def valid(cells):
    n, m, h, s, k = cells.shape
    assert n and m == h and 1 < m <= 5 and s == 2 and k > 1
    assert cells.min() >= 0 and cells.max() <= 1 and np.isfinite(cells).all()
    return n, m, k


def center(x):
    return (
        x
        - x.mean(1, keepdims=True)
        - x.mean(2, keepdims=True)
        + x.mean((1, 2), keepdims=True)
    )


def moments(cells):
    """Covariance of mean scores, including all inter-judge covariances."""
    n, m, k = valid(cells)
    x = cells.astype(float)
    a, b = np.moveaxis(center(x), 3, 0)
    def var(v, w):
        return v.reshape(-1, k).T @ w.reshape(-1, k) / (m * m * (m - 1) * n * n)
    vx, vy, c = var(a, a), var(b, b), var(a, b)
    terms = designs(vx, vy, c, m)
    delta = (x[:, :, :, 0] - x[:, :, :, 1]).reshape(-1, k)
    terms["single"] = terms["mirror"] + delta.T @ delta / (4 * m**3 * n * n)
    return dict(a=vx, b=vy, c=(c + c.T) / 2, **terms)


def designs(a, b, c, m):
    assert m >= 2
    x, y = (a + b) / 4, (c + c.T) / 4
    return dict(mirror=x + y, independent=x, change=x - y / (m - 1))


@lru_cache(maxsize=4)
def choices(m):
    perms = np.array(list(permutations(range(m))), int)
    assert len(perms) == factorial(m)
    nohit = (perms[:, None, :] != perms[None, :, :]).all(2)
    assert nohit.sum(1).min() == nohit.sum(1).max() > 0
    other = np.nonzero(nohit)[1].reshape(len(perms), -1)
    return perms, other


def enumerate_perms(cells):
    """Direct permutation score arrays. Row by choice by orientation by judge."""
    n, m, k = valid(cells)
    perms, _ = choices(m)
    w = np.eye(m)[perms]
    z = (w.reshape(len(w), -1) @ cells.reshape(n, m * m, 2 * k)).reshape(
        n, len(w), 2, k
    ) / m
    return z


def validate(cells, parts, full):
    n, m, k = valid(cells)
    ref = cells.mean((1, 2))
    np.testing.assert_allclose(ref, full.mean(1), atol=3e-14, rtol=1e-13)
    residual = full - ref[:, None, :, :]
    a, b = [v.reshape(-1, k) for v in np.moveaxis(residual, 2, 0)]
    scale = n * n * factorial(m)
    vx, vy, c = a.T @ a / scale, b.T @ b / scale, a.T @ b / scale
    direct = dict(a=vx, b=vy, c=(c + c.T) / 2)
    direct["mirror"] = (a + b).T @ (a + b) / (4 * scale)
    direct["independent"] = (vx + vy) / 4
    # For every first permutation, average each available second permutation
    # explicitly. The resulting bilinear form contains the cross covariance.
    _, choices2 = choices(m)
    mat = np.zeros((factorial(m), factorial(m)))
    mat[np.arange(len(mat))[:, None], choices2] = 1 / choices2.shape[1]
    second = (mat @ residual[:, :, 1]).reshape(-1, k)
    cross = a.T @ second / scale
    direct["change"] = (vx + vy + cross + cross.T) / 4
    d = (cells[:, :, :, 0] - cells[:, :, :, 1]).reshape(-1, k)
    direct["single"] = direct["mirror"] + d.T @ d / (4 * m**3 * n * n)
    for tag, v in direct.items():
        np.testing.assert_allclose(v, parts[tag], atol=5e-15, rtol=1e-10)
    return float(max(np.abs(v - parts[tag]).max() for tag, v in direct.items()))


def simulate(cells, full, rng, draws=DRAWS):
    n, m, k = valid(cells)
    perms, change = choices(m)
    strata = np.arange(n)
    out = np.zeros((len(NAMES), draws, k))
    for offset in range(0, draws, 32):
        size = min(32, draws - offset)
        shape = size, n
        a = rng.integers(len(perms), size=shape)
        b = rng.integers(len(perms), size=shape)
        c = change[a, rng.integers(change.shape[1], size=shape)]
        u = full[strata, a, 0]
        for i, v in enumerate([a, b, c]):
            out[i, offset : offset + size] = (u + full[strata, v, 1]).mean(1) / 2
        coin = rng.integers(2, size=(size, n, m))
        out[-1, offset : offset + size] = cells[
            strata[:, None], np.arange(m), perms[a], coin
        ].mean((1, 2))
    return out


def panel(cells, rng=None, draws=DRAWS):
    marks = enumerate_perms(cells)
    parts = moments(cells)
    diff = validate(cells, parts, marks)
    return dict(
        n=len(cells),
        parts=parts,
        max_error=diff,
        target=cells.mean((0, 1, 2, 3)),
        trials=simulate(cells, marks, rng, draws) if rng is not None else None,
    )


def merge(groups):
    """Tasks are weighted equally regardless of the number of questions."""
    z = len(groups)
    return dict(
        n=sum(g["n"] for g in groups),
        parts={
            k: sum(g["parts"][k] for g in groups) / (z * z) for k in groups[0]["parts"]
        },
        max_error=max(g["max_error"] for g in groups),
        target=np.mean([g["target"] for g in groups], 0),
        trials=np.mean([g["trials"] for g in groups], 0)
        if groups[0]["trials"] is not None
        else None,
    )


def action(rows, goal):
    """Expected utility with ties resolved uniformly over the top-scoring group."""
    ids = np.triu_indices(len(goal), 1)
    ref = np.sign(np.round(goal[ids[0]] - goal[ids[1]], 11))
    x = np.sign(np.round(rows[:, ids[0]] - rows[:, ids[1]], 11))
    winners = np.round(rows - rows.max(-1, keepdims=True), 11) == 0
    prob = winners / winners.sum(1, keepdims=True)
    return dict(
        reversals=(x * ref < 0).sum(1),
        ties=((x == 0) & (ref != 0)).sum(1),
        winner=prob @ (np.round(goal - goal.max(), 11) == 0),
        regret=100 * (goal.max() - prob @ goal),
    )


def ratios(numerator, denominator):
    good = denominator > 1e-12
    out = np.zeros_like(denominator)
    np.divide(numerator, denominator, out=out, where=good)
    return [float(x) if ok else None for x, ok in zip(out, good, strict=True)]


def summary(p, ids):
    target = p["target"][ids]
    c, combos = coefficients(len(ids))
    q = {
        name: ((c @ v[np.ix_(ids, ids)]) * c).sum(1) * 10000
        for name, v in p["parts"].items()
    }
    for k in NAMES:
        assert np.all(q[k] >= -1e-12)
        q[k] = np.maximum(q[k], 0)
    frac = ratios(q["mirror"] - q["change"], q["mirror"])
    pair = frac[len(ids) :]
    valid_pairs = np.array([a for a in pair if a is not None])
    leader = np.argsort(-target, kind="stable")[:2].tolist()
    pos = combos.index(tuple(sorted(leader))) + len(ids)
    info = dict(
        n=p["n"],
        scores=target.tolist(),
        ids=list(ids),
        pairs=[list(x) for x in combos],
        moments={k: v.tolist() for k, v in q.items()},
        reduction=frac,
        median=float(np.median(valid_pairs)) if len(valid_pairs) else None,
        positive=int((valid_pairs > 1e-9).sum()),
        negative=int((valid_pairs < -1e-9).sum()),
        assessed=len(valid_pairs),
        reference=leader,
        best_pair=pos,
        first_pair=dict(
            fraction=frac[pos],
            gap=float(abs(np.diff(target[leader]).item()) * 100),
            **{k: float(np.sqrt(q[k][pos])) for k in NAMES},
        ),
    )
    if p["trials"] is not None:
        sim = {}
        outcome = []
        for key, trial in zip(NAMES, p["trials"], strict=True):
            responses = trial[:, ids]
            a = action(responses, target)
            outcome.append(a)
            sd = (responses @ c.T).std(axis=0, ddof=1) * 100
            actual = np.sqrt(q[key])
            good = actual > 1e-6
            rel = np.abs(sd[good] / actual[good] - 1)
            sim[key] = dict(
                metrics={k: estimate(x) for k, x in a.items()},
                sd_pp=sd.tolist(),
                max_bias_pp=float(np.abs(responses.mean(0) - target).max() * 100),
                relative_error_max=float(rel.max()) if good.any() else None,
                relative_error_median=float(np.median(rel)) if good.any() else None,
            )
        info["trials"] = sim
        info["change_minus_mirror"] = {
            k: estimate(outcome[2][k] - outcome[0][k]) for k in outcome[0]
        }
    return info
