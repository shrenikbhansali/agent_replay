"""Sharp signed bounds on two mutually exclusive joint reply patterns.

Each Work prompt has three outcomes (predicted, opposite and other).
Each Direct prompt needs only a success indicator, common to both events.
The final axes below index Work and Direct calls separately.
"""

import numpy as np

UNIT = 1 / 65535


def _minimum(a, b, u, v):
    # p >= a, q <= b, u <= r <= v, and p + q <= 1, independently across prompts.
    k = a.shape[-1]
    d = u.shape[-1]
    assert k >= 2 and a.shape == b.shape and u.shape == v.shape
    assert a.shape[:-1] == u.shape[:-1]
    assert np.all((a >= 0) & (b >= 0) & (a + b <= 1 + 1e-9))
    assert np.all((u >= 0) & (u <= v + 1e-9) & (v <= 1))
    zmax = np.min(b, axis=-1)
    if d:
        zmax = np.minimum(zmax, v.min(-1))
    base = a.sum(-1) - (k + d - 1)
    best = np.maximum(-zmax, base + u.sum(-1))
    # For each number of fixed Direct lower bounds, use the largest ones.
    total = base
    ordered = np.sort(u, axis=-1)[..., ::-1]
    for j in range(d + 1):
        if j:
            total = total + ordered[..., j - 1]
        best = np.maximum(best, total / (k + d - 1 - j))
    return best


def sharp(p, q, r):
    """Exact extrema with fully known categorical probabilities."""
    a, b = _minimum(p, q, r, r), -_minimum(q, p, r, r)
    assert np.all(a <= b + 1e-8)
    return a, b


def ranges(p, q, r, s, unit=UNIT):
    """Outward limits for scored path probabilities within unit of their stored value.

    The 'any' case allows the unmeasured mass to be any distribution of
    alternative correct spellings, alternative wrong spellings and other outputs.
    The predicted Work event assigns the particular mistake on two calls.
    """
    assert np.isfinite(unit) and 0 <= unit <= 0.01
    for a, b in ((p, q), (r, s)):
        assert a.shape == b.shape
        assert np.all(
            (a >= 0) & (b >= 0) & (a <= 1) & (b <= 1) & (a + b <= 1 + 2 * unit + 1e-9)
        )
    a, b, u, w = (np.maximum(x - unit, 0) for x in (p, q, r, s))
    lim = np.minimum(r + unit, 1 - w)
    exact_lo = _minimum(a, np.minimum(q + unit, 1 - a), u, lim)
    exact_hi = -_minimum(b, np.minimum(p + unit, 1 - b), u, lim)
    lo = _minimum(a, 1 - a, u, 1 - w)
    hi = -_minimum(b, 1 - b, u, 1 - w)
    assert np.all(
        (lo <= exact_lo + 1e-8)
        & (exact_lo <= exact_hi + 1e-8)
        & (exact_hi <= hi + 1e-8)
    )
    n = p.shape[-1] + r.shape[-1]
    # These two descriptive products use the rounded masses as given.
    ind = p.prod(-1) * r.prod(-1)
    rev = q.prod(-1) * r.prod(-1)
    assert np.all((exact_lo <= ind - rev + 1e-8) & (ind - rev <= exact_hi + 1e-8))
    return dict(
        event=np.maximum(0, a.sum(-1) + u.sum(-1) - (n - 1)),
        opposite=np.maximum(0, b.sum(-1) + u.sum(-1) - (n - 1)),
        lower=lo,
        upper=hi,
        canonical_low=exact_lo,
        canonical_high=exact_hi,
        independent=ind,
        reverse_independent=rev,
        ind_signed=ind - rev,
    )


def paths(x, arms):
    """Each table holds [fit, problem, instruction, valid proposal position]."""
    pred, opposite, direct, mistake = [], [], [], []
    for j, arm in enumerate(arms):
        right = x[arm]["mass"]
        wrong = x[arm]["bad_mass"]
        assert right.shape == wrong.shape and right.ndim == 4 and right.shape[-1] == 2
        for i in (0, 1):
            ans, rev = (right, wrong) if i == j else (wrong, right)
            pred.append(ans[..., 0, i])
            opposite.append(rev[..., 0, i])
            direct.append(right[..., 1, i])
            mistake.append(wrong[..., 1, i])
    return tuple(np.stack(z, -1) for z in (pred, opposite, direct, mistake))


def measures(x, arms, unit=UNIT):
    p, q, r, s = paths(x, arms)
    assert p.shape[-1] == 4
    return dict(
        eight=ranges(p, q, r, s, unit), four=ranges(p, q, r[..., :0], s[..., :0], unit)
    )


def example():
    p = np.array([[1.0, 1.0, 1.0, 1.0], [0.9, 0.9, 0.9, 0.9], [0.2, 0.2, 0.2, 0.2]])
    q = 1 - p
    r = np.ones_like(p)
    lo, hi = sharp(p, q, r)
    assert np.allclose(lo, [1.0, 0.6, -11 / 15]) and np.allclose(
        hi, [1.0, 13 / 15, -0.2]
    )
    # If Work is always ambiguous, coupling the mirror perfectly can force
    # the desired event as well. The naive difference of two bounds is loose.
    p = np.full((1, 4), 0.5)
    r = np.ones_like(p)
    low, high = sharp(p, p, r)
    assert np.allclose([low, high], [[-1 / 3], [1 / 3]])
    r *= 0
    assert np.allclose(sharp(p, p, r), 0)
    print("Verified exact joint sampling examples.")
