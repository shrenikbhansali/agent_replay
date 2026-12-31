"""Choose one scalar field per direction without seeing its future scores or grades."""
import hashlib
import os
from pathlib import Path

import numpy as np

from rank2 import screen_pdp as pdp, screen_panel as reader
from rank2.decision import save

LOCAL = ("pdp", "occurrence", "weighted", "pair", "utility")
PRIMARY = ("U3_U-PDP", "U3_U-Pair", "U2_Pair-U")
EPS = 1.e-12
SALT = "screen-cv-2026123201"


def weights(p):
    """Direction-specific group, item, screen weights."""
    groups, gi = np.unique(p.group, return_inverse=True)
    items, first, ii, reps = np.unique(p.item, return_counts=True, return_index=True,
                                      return_inverse=True)
    assert np.array_equal(gi[first][ii], gi)
    per_group = np.bincount(gi[first])
    w = 1. / (len(groups)*per_group[gi]*reps[ii])
    assert np.allclose(np.bincount(gi, weights=w), 1./len(groups), atol=1.e-12, rtol=0.)
    return w


def top(scores):
    match = scores == scores.max(axis=1, keepdims=True)
    return match/match.sum(axis=1, keepdims=True)


def actions(p):
    full = top(p.x)
    pair = np.zeros_like(full)
    for a, b in zip(pdp.PAIR_A, pdp.PAIR_B):
        pair[:, [a, b]] += top(p.x[:, [a, b]])/3
    assert np.allclose(pair.sum(axis=1), 1.)
    return pair, full


def utilities(p):
    return [(p.y[:, :, None]*v).sum(1) for v in actions(p)]


def objectives(p):
    w = weights(p)
    pair, full = utilities(p)
    dedup = np.zeros(p.x.shape[2])
    # A globally constant column has zero difference norm.
    active = (p.x != p.x[:1, :1]).any(axis=(0, 1))
    if active.any():
        dedup[active] = pdp.pdp(p.x[:, :, active], p.y, p.s, p.item)
    return dict(pdp=dedup, occurrence=pdp.occurrence_pdp(p.x, p.y),
                weighted=pdp.occurrence_pdp(p.x, p.y, w),
                pair=w@pair, utility=w@full, uniform=full.mean(0))


def choose(values, keep=None):
    ix = np.arange(len(values)) if keep is None else np.flatnonzero(keep)
    return int(ix[pdp.choose(values[ix], atol=EPS)])


def offset(p, j):
    """Use the same slope for all generators, with their own intercepts."""
    x, y = p.x[:, :, j], p.y
    w = weights(p)[:, None]*np.ones_like(y)/3
    def aggregate(v):
        return np.bincount(p.s.ravel(), weights=(w*v).ravel(), minlength=len(p.systems))
    mass = aggregate(1.)
    def mean(v):
        return np.divide(aggregate(v), mass, out=np.full_like(mass, (w*v).sum()), where=mass > 0)
    mx, my = mean(x), mean(y)
    xc, yc = x-mx[p.s], y-my[p.s]
    var = (w*xc**2).sum()
    slope = max(0., float((w*xc*yc).sum()/var)) if var > 0 else 0.
    return dict(pdp=j, priority=np.where(mass > 0, my, -1.).tolist(),
                slope=slope, intercept=(my-slope*mx).tolist(), exposure=mass.tolist())


def effects(pair, full, policy):
    a, b, c = [policy[k] for k in ("utility", "pdp", "pair")]
    return np.stack([full[..., a]-full[..., b], full[..., a]-full[..., c],
                     pair[..., c]-pair[..., a]], axis=-1)


def crossfit(p):
    key = lambda g: hashlib.sha256((SALT+g).encode()).hexdigest()
    groups = sorted(set(p.group), key=key)
    table = {g: j % 5 for j, g in enumerate(groups)}
    assert len(groups) >= 5
    fold = np.array([table[g] for g in p.group])
    out = np.full((len(fold), 3), np.nan)
    choices = []
    pair, full = utilities(p)
    for k in range(5):
        train = fold != k
        obj = objectives(p.subset(train))
        z = {name: choose(obj[name]) for name in LOCAL}
        choices.append(z)
        out[~train] = effects(pair[~train], full[~train], z)
    assert np.isfinite(out).all()
    return out, choices


def rosters(labels):
    numeric = np.array([v.isdigit() for v in labels])
    assert numeric.any() and (~numeric).any()
    return {"numeric": numeric, "named": ~numeric,
            **{"except_"+v: np.arange(len(labels)) != j for j, v in enumerate(labels)}}


def selection(pairs):
    names = sorted(pairs)
    assert all(a.x is not None and b.x is None and b.y is None for a, b in pairs.values())
    s = {k: objectives(pairs[k][0]) for k in names}
    common = {m: np.mean([s[k][m] for k in names], axis=0) for m in ("utility", "pdp")}
    settings = {}
    history = {}
    influence = {}
    for k in names:
        a, b = pairs[k]
        z = s[k]
        action = {m: choose(v) for m, v in z.items()}
        for m, v in common.items():
            action["common_"+m] = choose(v)
            action["blend_"+m] = choose((v+z[m])/2)
        for r, valid in rosters(a.judges).items():
            for m in common:
                action[r+"/"+m] = choose(z[m], valid)
        settings[k] = action
        base = effects(z["pair"], z["utility"], action)
        v, folds = crossfit(a)
        avg = weights(a)@v
        groups, ix = np.unique(a.group, return_inverse=True)
        count = len(groups)
        components = np.zeros((count, len(avg)))
        np.add.at(components, ix, (v-avg)*weights(a)[:, None])
        assert np.allclose(components.sum(0), 0, rtol=0, atol=1.e-12)
        ratio = np.sqrt(count/len(set(b.group)))
        for g, val in zip(groups, components):
            influence[g] = influence.get(g, 0.)+val*ratio/len(names)
        history[k] = dict(objectives={m: v.tolist() for m, v in z.items()},
                          support=pdp.support(a.s, a.item), controls=offset(a, action["pdp"]),
                          folds=folds, contrasts=base.tolist(), crossfit=avg.tolist())
    mde = np.sqrt(np.sum(np.square(np.stack(list(influence.values()))), axis=0))*2.802
    return dict(policies=settings, history=history, keys=list(PRIMARY), mde80=mde.tolist(),
                apparent=np.mean([r["contrasts"] for r in history.values()], axis=0).tolist(),
                cv=np.mean([r["crossfit"] for r in history.values()], axis=0).tolist())


def main():
    assert __debug__ and not reader.FORECAST.exists()
    pinned = reader.pins()
    pairs = reader.read()
    result = selection(pairs)
    out = reader.seal(pairs, result)
    assert out["pins"] == pinned and len(pairs) == 17
    save(Path(os.environ["RANK_PRIVATE"])/reader.FORECAST.name,
         dict(job=os.environ["SLURM_JOB_ID"], **out))
    print("PASS masked", len(pairs), result["cv"], result["mde80"])


if __name__ == "__main__":
    main()
