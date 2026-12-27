"""Information lost when grades are retained but selected source identities are discarded.

Inputs refer to the *designated solver*, irrespective of which slot it occupies.
No fitted model or distributional assumption on unseen grades is needed.
"""

from __future__ import annotations
import numpy as np
from .audit import binary, Audit, fixed_choices


def check(*args):
    x = tuple(binary(a) for a in args)
    if x[0].ndim != 1 or x[0].size < 1 or any(t.shape != x[0].shape for t in x):
        raise ValueError("Expected one aligned vector per binary outcome")
    return x


def counts(delta, h=None):
    """Sharp lower and upper sums of delta on an unknown subset of size h."""
    d = np.asarray(delta)
    if d.ndim != 1 or not np.isin(d, [-1, 0, 1]).all():
        raise ValueError("Expected unit gains and losses")
    plus = int((d > 0).sum())
    minus = int((d < 0).sum())
    if h is None:
        return np.array([-minus, plus], int)
    if not isinstance(h, (int, np.integer)) or not 0 <= h <= len(d):
        raise ValueError("Selected count is outside this group")
    # Choose the h smallest or h largest entries.
    return np.array(
        [max(0, h + plus - len(d)) - min(h, minus), min(h, plus) - max(0, h + minus - len(d))], int
    )


def grade_bounds(old, partner, new, answer, *, primary_count=None, agreement_counts=None):
    """Endpoints in successes for the gain if the chosen source stays fixed.

    Pass only old and new standalone grades, the old final grades and,
    optionally, the number of old primary choices or separate counts for
    old agreements on 00 and 11. No new reader label is an input.
    """
    x, y, z, r = check(old, partner, new, answer)
    agree = x == y
    if not np.array_equal(r[agree], y[agree]):
        raise ValueError("Old answers violate pure selection")
    closed = (~agree) & (z == y)
    known = int((y - r)[closed].sum())
    d = z - x
    implied = int(((r == x) & ~agree).sum())
    if primary_count is not None and not isinstance(primary_count, (int, np.integer)):
        raise ValueError("The number of primary choices must be an integer")
    if agreement_counts is not None:
        if len(agreement_counts) != 2:
            raise ValueError("Need two counts for 00 and 11")
        if primary_count is not None and primary_count != implied + sum(agreement_counts):
            raise ValueError("Incompatible counts")
        free = sum(counts(d[agree & (x == k)], h) for k, h in enumerate(agreement_counts))
    else:
        free = counts(d[agree], None if primary_count is None else primary_count - implied)
    return known + free


def predict(old, partner, new, selected):
    """Predict both positions without inspecting any new reader output."""
    x, y, z = check(old, partner, new)
    c = binary(selected)
    if c.shape != (2, len(x)):
        raise ValueError("Need two old source-choice vectors")
    answer = np.where(c, x, y)
    cell = Audit(x, y, answer).forecast(z)
    agree = x == y
    d = z - x
    w0 = agree & (x == 0)
    w1 = agree & (x == 1)
    out = []
    for slot, (r, u) in enumerate(zip(answer, c)):
        by_grade = [int(u[g].sum()) for g in (w0, w1)]
        options = dict(
            grades={},
            frequency=dict(primary_count=int(u.sum())),
            by_grade=dict(agreement_counts=by_grade),
        )
        bounds = {k: grade_bounds(x, y, z, r, **kw) for k, kw in options.items()}

        def rate(mask):
            return float(u[mask].mean()) if mask.any() else 0.5

        resolved = int(((y - r) * (x != y) * (z == y)).sum())
        free = int(d[agree].sum())
        # Return counts, not rates. They can be fractional in forecasts.
        f = dict(
            ignore_new_disagreements=resolved,
            midpoint=resolved + 0.5 * free,
            from_conflicts=resolved + rate(~agree) * free,
            from_agreements=resolved + rate(agree) * free,
            from_classes=resolved + sum(rate(g) * int(d[g].sum()) for g in (w0, w1)),
            retained=int((u * d).sum()),
            cells=cell[slot] * len(x),
            frequency=float(u.mean() * d.sum()),
            solo=int(d.sum()),
            coverage=int((np.maximum(z, y) - np.maximum(x, y)).sum()),
        )
        assert f["midpoint"] == bounds["grades"].mean()
        assert all(b[0] <= f["retained"] <= b[1] for b in bounds.values())
        for a, b in (("grades", "frequency"), ("frequency", "by_grade")):
            assert bounds[a][0] <= bounds[b][0] and bounds[b][1] <= bounds[a][1]
        out.append((bounds, f))
    return out


def decompose(old, partner, new, before, after):
    """Disjoint transition contributions, keeping all questions in the denominator."""
    x, y, z, c, q = check(old, partner, new, before, after)
    r = np.where(c, x, y)
    post = np.where(q, z, y)
    masks = dict(
        always_same=(x == y) & (z == y),
        closed=(x != y) & (z == y),
        opened00=(x == 0) & (y == 0) & (z == 1),
        opened11=(x == 1) & (y == 1) & (z == 0),
        persistent=(x != y) & (z != y),
    )
    assert np.all(sum(masks.values()) == 1)
    contrib = {k: m * (post - r) for k, m in masks.items()}
    np.testing.assert_array_equal(contrib["always_same"], 0)
    np.testing.assert_array_equal(contrib["closed"], masks["closed"] * (y - r))
    np.testing.assert_array_equal(contrib["persistent"], masks["persistent"] * (q - c) * (x - y))
    keep, switch = fixed_choices(x, y, z, c, q)
    opened = masks["opened00"] | masks["opened11"]
    new_effect = contrib["opened00"] + contrib["opened11"]
    np.testing.assert_array_equal(new_effect, opened * q * (z - x))
    np.testing.assert_array_equal(sum(contrib.values()), post - r)
    np.testing.assert_array_equal(keep, contrib["closed"] + opened * c * (z - x))
    total = dict(
        **contrib,
        actual=post - r,
        retained=keep,
        switched=switch,
        newly_disagree=new_effect,
        retained_new=opened * keep,
        switch_new=opened * switch,
        old_tied_choice=opened * c,
        old_score=r,
        new_score=post,
    )
    return total, {k: int(v.sum()) for k, v in masks.items()}


def contrast(a, b, orient=1):
    """For each service pass X,Y,Z,old and new choices (slots x requests)."""
    if orient not in (1, -1):
        raise ValueError("The strong endpoint must have orientation +1 or -1")
    raw = {}
    forecast = {}
    meta = {}
    for i, group in enumerate([a, b]):
        x, y, z, c, q = group
        forecasts = predict(x, y, z, c)
        for j in range(2):
            data, counts = decompose(x, y, z, c[j], q[j])
            meta[i] = counts
            raw[i, j] = data
            forecast[i, j] = forecasts[j]
    out = []
    for slot in (0, 1):
        n = [len(a[0]), len(b[0])]
        factors = np.array([1, -1]) * 50 * orient / n
        comp = {k: sum(raw[i, slot][k].sum() * w for i, w in enumerate(factors)) for k in raw[0, slot]}
        # Orient gains only. These two diagnostics are raw half-differences.
        for k in ("old_score", "new_score", "old_tied_choice"):
            comp[k] *= orient
        bounds = {
            k: sum(np.sort(forecast[i, slot][0][k] * w) for i, w in enumerate(factors))
            for k in forecast[0, slot][0]
        }
        pr = {
            k: sum(forecast[i, slot][1][k] * w for i, w in enumerate(factors))
            for k in forecast[0, slot][1]
        }
        td = comp["actual"]
        np.testing.assert_allclose(pr["retained"], comp["retained"], atol=1e-10)
        np.testing.assert_allclose(
            td, comp["closed"] + comp["newly_disagree"] + comp["persistent"], atol=1.0e-10
        )
        lo, hi = bounds["grades"]
        assert lo - 1e-10 <= td - comp["persistent"] <= hi + 1e-10

        def sign(z):
            return 0 if abs(z) < 1e-10 else int(np.sign(z))

        losses = {
            k: dict(
                error=abs(v - td), regret=(abs(td) - td * sign(v)) / 2, sign=int(sign(v) == sign(td))
            )
            for k, v in pr.items()
        }
        intervals = {
            k: dict(
                lo=low,
                hi=high,
                width=high - low,
                ambiguous=bool(low <= 1.0e-10 and high >= -1.0e-10),
                outside=bool(td < low - 1.0e-10 or td > high + 1.0e-10),
                wrong_sign=bool(
                    (td > 1.0e-10 and high < -1.0e-10) or (td < -1.0e-10 and low > 1.0e-10)
                ),
            )
            for k, (low, high) in bounds.items()
        }
        out.append(dict(contributions=comp, forecasts=pr, bounds=intervals, losses=losses))
    return out, raw, meta
