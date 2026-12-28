"""Outcome definitions, fractional rankings and controlled same-grade comparisons."""

import numpy as np
from .fourway_design import FILES
from .sibling_counts import statistics


def metric(y, g):
    if not len(y):
        return dict(n=0, prompts=0)
    v = statistics(y, g)
    v["sum"] = float(y.sum())
    return v


def positive(x):
    return 0.5 + 0.5 * np.sign(x)


def pair(x, w, l, eligible=None):
    """Score the uniform set of distinct maximizing ordered pairs, including all ties."""
    assert np.isfinite(x).all() and x.shape == (len(w), 4)
    assert (
        np.all(w != l) and w.min() >= 0 and l.min() >= 0 and max(w.max(), l.max()) < 4
    )
    if eligible is None:
        eligible = np.ones_like(x, dtype=bool)
    assert (
        eligible.shape == x.shape
        and eligible.dtype == bool
        and (eligible.sum(axis=1) >= 2).all()
    )
    ix = np.arange(len(x))
    assert (eligible[ix, w] & eligible[ix, l]).all()
    high = (np.where(eligible, x, -np.inf).max(axis=1, keepdims=True) == x) & eligible
    low = (np.where(eligible, x, np.inf).min(axis=1, keepdims=True) == x) & eligible
    yes = high[ix, w] / high.sum(1)
    no = low[ix, l] / low.sum(1)
    total = high.sum(1) * low.sum(1) - (high & low).sum(1)
    return dict(winner=yes, loser=no, both=(high[ix, w] & low[ix, l]) / total)


def rank(x, idx):
    """Expected proportion at each rank from high to low after uniform tie resolution."""
    at = x[np.arange(len(x)), idx, None]
    before = (x > at).sum(1)
    width = (x == at).sum(1)
    return [
        float((((before <= k) & (before + width > k)) / width).mean())
        for k in range(x.shape[1])
    ]


def single(values, choices, true):
    ix = np.arange(len(values))
    assert np.isfinite(values).all() and choices[ix, true].all()
    best = (
        np.where(choices, values, -np.inf).max(1, keepdims=True) == values
    ) & choices
    return best[ix, true] / best.sum(1)


def score_map(s, l, k):
    """A larger score predicts the chosen answer."""
    name, other = FILES[k], FILES[1 - k]
    rel = (s[name] - s["base"]).sum(2)
    return dict(
        relative=rel,
        raw=s[name].sum(2),
        sibling=(s[other] - s["base"]).sum(2),
        length=l.astype(float),
        body=(s[name] - s["base"])[:, :, 0],
        per_token=rel / (l + 1),
    )


def distributions(s, l, r):
    return [
        {name: pair(x, *r[:, k, :].T) for name, x in score_map(s, l, k).items()}
        for k in range(2)
    ]


def any_list(s, l, r, g):
    z = distributions(s, l, r)
    out = {}
    uniform = np.full(len(g), 1 / 12)
    for key in z[0]:
        current = {}
        for k, name in enumerate(FILES):
            x = score_map(s, l, k)[key]
            cur = {tag: metric(y, g) for tag, y in z[k][key].items()}
            cur["winner_ranks"] = rank(x, r[:, k, 0])
            cur["loser_ranks"] = rank(x, r[:, k, 1])
            cur["relative_minus_both"] = metric(
                z[k]["relative"]["both"] - z[k][key]["both"], g
            )
            cur["both_minus_uniform"] = metric(z[k][key]["both"] - uniform, g)
            current[name] = cur
        # Draw the two policies' tie resolutions independently.
        current["joint"] = metric(z[0][key]["both"] * z[1][key]["both"], g)
        out[key] = current
    return out


def known_rating(s, l, r, grades, priors, g):
    out = {}
    for k, name in enumerate(FILES):
        w, y = r[:, k, :].T
        ix = np.arange(len(w))
        u = grades[:, k, :]
        assert np.array_equal(w, u.argmax(1))
        assert np.all(u[ix, w] > u[ix, y])
        below = u < u[ix, w, None]
        same = u == u[ix, y, None]
        scores = score_map(s, l, k)
        pos = np.broadcast_to(np.arange(4), u.shape)
        methods = dict(
            policy=-scores["relative"],
            sibling=-scores["sibling"],
            meta=priors[:, k],
            uniform=np.zeros_like(u),
            first=-pos,
            last=pos,
            low=-u,
            short=-l,
            long=l,
            raw=-scores["raw"],
            per_token=-scores["per_token"],
        )
        panels = {}
        for tag, ok in [("any", below), ("many", below), ("equal", same)]:
            use = ok.sum(1) > int(tag != "any")
            vals = {m: single(v, ok, y)[use] for m, v in methods.items()}
            panels[tag] = dict(
                counts=[int((ok[use].sum(1) == j).sum()) for j in [1, 2, 3]],
                results={m: metric(v, g[use]) for m, v in vals.items()},
                policy_minus={
                    m: metric(vals["policy"] - v, g[use]) for m, v in vals.items()
                },
            )
        out[name] = panels
    return out


def opposed(x, r):
    """Given two rejected answers, the lower signed gap is Mean's rejection."""
    a, b = r[:, 0, 1], r[:, 1, 1]
    assert np.array_equal(r[:, 0, 0], r[:, 1, 0]) and np.all(a != b)
    ix = np.arange(len(a))
    return x[ix, b] - x[ix, a]


def diff(s):
    return (s["mean"] - s["overall"]).sum(2)


def primary(s, l, r, g):
    d = diff(s)
    delta = opposed(d, r)
    a, b = r[:, 0, 1], r[:, 1, 1]
    sign = b - a
    eligible = np.arange(4)[None, :] != r[:, 0, 0, None]
    joint = pair(d, b, a, eligible)
    pick = positive(delta)
    pos = np.broadcast_to(np.arange(4), d.shape)
    methods = dict(
        contrast=delta,
        early=sign,
        late=-sign,
        short=opposed(l, r),
        long=-opposed(l, r),
        mean_alone=opposed(score_map(s, l, 0)["relative"], r),
        overall_alone=-opposed(score_map(s, l, 1)["relative"], r),
        body=opposed((s["mean"] - s["overall"])[:, :, 0], r),
        per_token=opposed(d / (l + 1), r),
    )
    groups = dict(
        all=np.ones(len(delta), bool),
        earlier=sign > 0,
        later=sign < 0,
        shorter=methods["short"] > 0,
        longer=methods["long"] > 0,
        equal=methods["long"] == 0,
    )
    by = {}
    for name, v in methods.items():
        y = positive(v)
        by[name] = dict(rate=metric(y, g), contrast_minus=metric(pick - y, g))
    three = {
        k: metric(pair(v, b, a, eligible)["both"], g)
        for k, v in [
            ("earlier", pos),
            ("later", -pos),
            ("shorter", l),
            ("longer", -l),
            ("contrast", d),
        ]
    }
    three["chance"] = metric(joint["both"] - 1 / 6, g)
    ok = [pick[mask] for mask in [sign > 0, sign < 0]]
    return dict(
        given_two=by,
        given_three=three,
        length_and_position={k: metric(pick[v], g[v]) for k, v in groups.items()},
        macro_position=float(sum(v.mean() for v in ok) / 2)
        if all(len(v) for v in ok)
        else None,
        margin=metric(delta, g),
        absolute=metric(abs(delta), g),
        ties=int(np.sum(delta == 0)),
    )


def change(orig, ctrl, l, r, g, split):
    ret = {}

    def record(base, new):
        return dict(
            original=metric(base, g),
            altered=metric(new, g),
            difference=metric(new - base, g),
            absolute_change=metric(abs(new - base), g),
            value_changed=metric((new != base) * 1.0, g),
        )

    if split:
        delta, other = [opposed(diff(z), r) for z in [orig, ctrl]]
        ret["margin"] = record(delta, other)
        ret["magnitude"] = record(abs(delta), abs(other))
        ret["sign"] = record(positive(delta), positive(other))
    u, v = distributions(orig, l, r), distributions(ctrl, l, r)
    for k, name in enumerate(FILES):
        x, y = [score_map(z, l, k)["relative"] for z in [orig, ctrl]]
        ret[name] = dict(
            absolute_score_difference=metric(abs(x - y).mean(1), g),
            **{
                t: record(u[k]["relative"][t], v[k]["relative"][t])
                for t in u[k]["relative"]
            },
        )
    return ret
