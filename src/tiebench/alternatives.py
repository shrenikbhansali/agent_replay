"""Finite-list counterfactuals for the choice of rejected responses.

Each question has four anonymous completions (id, grade, generator, length).
The counterfactuals hold the positive fixed, except where explicitly noted.
No fitted scores are needed. Positions use zero-based indices.
"""

from collections import Counter

import numpy as np


def join(row, raw):
    """Return a quartet with its positive and negative slots, or an exclusion."""
    _, a, b, x, y = row
    if raw is None:
        return "missing_or_ambiguous_prompt", None
    if len(raw) != 4 or len({z[0] for z in raw}) != 4:
        return "repeated_or_nonquartet", None
    lookup = {r[0]: i for i, r in enumerate(raw)}
    if a == b or a not in lookup or b not in lookup:
        return "pair", None
    i, j = lookup[a], lookup[b]
    if raw[i][1] != x or raw[j][1] != y:
        return "grade", None
    if i != max(range(4), key=lambda s: raw[s][1]):
        return "not_first_max", None
    return "ok", (i, j, raw)


def alternatives(record):
    """Unselected answers of the same grade strictly below this winner."""
    i, j, r = record
    if r[i][1] <= r[j][1]:
        return []
    return [z[0] for k, z in enumerate(r) if k not in (i, j) and z[1] == r[j][1]]


def exchange(one, two):
    """Equal negative grades, distinct losers and an identical higher winner."""
    i, j, r = one
    u, v, s = two
    return (
        r[i][0] == s[u][0]
        and r[i][1] == s[u][1]
        and s[v][0] in alternatives(one)
        and r[j][0] in alternatives(two)
        and r[j][1] == s[v][1]
    )


def comparison(rows, raw):
    reasons = Counter()
    eligible = []
    for row in rows:
        reason, z = join(row, raw.get(row[0]))
        reasons[reason] += 1
        if z is not None:
            eligible.append(z)
    assert len(rows) == sum(reasons.values()) and len(eligible) == reasons["ok"]
    if not eligible:
        return dict(n=len(rows), reasons=dict(reasons))
    return dict(n=len(rows), reasons=dict(reasons), **summarize(eligible))


def summarize(eligible):
    n = len(eligible)
    w = np.array([i for i, j, r in eligible])
    loser = np.array([j for i, j, r in eligible])
    keys = sorted({s[2] for i, j, r in eligible for s in r})
    lookup = {k: i for i, k in enumerate(keys)}
    code = np.asarray([[lookup[s[2]] for s in r] for i, j, r in eligible])
    char = np.asarray([[s[3] for s in r] for i, j, r in eligible], float)
    g = np.asarray([[s[1] for s in r] for i, j, r in eligible], float)
    mx = g.max(axis=1)
    same_top = g == mx[:, None]
    assert np.array_equal(w, np.argmax(g, axis=1))
    choices = np.eye(4)
    all_neg = 1 - choices[w]
    g_loss = g[np.arange(n), loser]
    equal = all_neg * (g == g_loss[:, None])
    assert (equal.sum(1) >= 1).all()
    w_obs = choices[w]
    observed = choices[loser]
    old = choices[np.where(w == 0, 2, 0)]
    sample = all_neg / 3
    w_uniform = same_top / same_top.sum(1, keepdims=True)
    tied = equal / equal.sum(1, keepdims=True)

    def freq(x):
        out = np.bincount(code.ravel(), weights=x.ravel(), minlength=len(keys))
        assert abs(out.sum() - n) < 1e-5
        return out / n

    def tv(a, b):
        return float(0.5 * np.abs(a - b).sum())

    def profile(x, y):
        f = freq(x)
        return dict(
            mean_chars=float((x * char).sum() / n),
            shares=dict(zip(keys, f.tolist(), strict=True)),
            positions=(x.sum(0) / n).tolist(),
            tv_uniform=tv(f, freq(y)),
        )

    positive = {"observed": profile(w_obs, w_uniform), "uniform": profile(w_uniform, w_uniform)}
    negative = {}
    for name, x in [
        ("observed", observed),
        ("uniform", sample),
        ("historical", old),
        ("grade_matched", tied),
    ]:
        ex = (x * same_top).sum()
        effect = np.abs(freq(x) - freq(sample))
        negative[name] = dict(
            **profile(x, sample),
            expected_ties=float(ex),
            tie_pct=float(100 * ex / n),
            score=float((x * g).sum() / n),
            max_source_gap=float(effect.max()),
            high_source=keys[effect.argmax()],
            tv_observed=tv(freq(x), freq(observed)),
            agreement=float(np.sum(x * observed) / n),
        )
    strict = g_loss < mx
    options = equal.sum(1).astype(int) - 1
    return dict(
        eligible=n,
        positive=positive,
        negative=negative,
        tied_maxima=int((same_top.sum(1) > 1).sum()),
        eligible_lower=int(((options > 0) & strict).sum()),
        lower_histogram=dict(Counter(str(x) for x in options[strict])),
        max_score=float(mx.mean()),
    )
