"""Finite assignment analysis. Each panel has a common number of trials per row.

All contrasts use the SAME assignment for the two models being compared.
No independence between model pairs is assumed. Only the distributional
calculation draws each row's assignment independently.
"""

from dataclasses import dataclass
from math import lcm

import numpy as np


@dataclass(frozen=True)
class PMF:
    offset: int
    prob: np.ndarray

    def support(self):
        return self.offset + np.arange(len(self.prob), dtype=np.int64)

    def combine(self, other):
        p = np.convolve(self.prob, other.prob)
        return PMF(self.offset + other.offset, p)

    def moments(self):
        x = self.support()
        m = x @ self.prob
        return m, (x - m) ** 2 @ self.prob


ONE = PMF(0, np.ones(1))


def law(d, rows, n, trials=5):
    """Product of empirical row generating functions, discarding constant factors."""
    bins = 2 * trials + 1
    ix = bins * rows + d + trials
    tab = np.bincount(ix, minlength=len(n) * bins).reshape(len(n), bins)
    assert np.array_equal(tab.sum(1), n)
    lo = (tab > 0).argmax(axis=1)
    hi = bins - (tab[:, ::-1] > 0).argmax(axis=1)
    p = np.ones(1)
    for i in np.flatnonzero(hi - lo > 1):
        p = np.convolve(p, tab[i, lo[i] : hi[i]] / n[i])
    assert abs(p.sum() - 1) < 1.0e-11
    return PMF(int(lo.sum() - trials * len(n)), p / p.sum())


def combine_groups(weighted):
    group = {}
    for a, pmf in weighted:
        assert a > 0 and int(a) == a
        group[a] = group.get(a, ONE).combine(pmf)
    if len(group) == 1:
        return [*group.items(), (1, ONE)]
    if len(group) != 2:
        raise ValueError("Up to two distinct weights supported")
    return list(group.items())


def win_tie_loss(weighted):
    """Strict sign probabilities for a sum with up to two different denominators."""
    (a, f), (b, g) = combine_groups(weighted)
    x = -a * f.support()
    y = b * g.support()
    i = np.searchsorted(y, x, side="left")
    j = np.searchsorted(y, x, side="right")
    less = np.r_[0.0, g.prob.cumsum()][i]
    more = np.r_[g.prob[::-1].cumsum()[::-1], 0.0][j]
    eq = np.where(j > i, np.r_[g.prob, 0.0][i], 0.0)
    # Sum each tail directly. Avoid cancelling the small one from 1.
    val = np.array([f.prob @ q for q in (more, eq, less)])
    assert abs(val.sum() - 1) < 1.0e-11 and (val >= 0).all()
    return (val / val.sum()).tolist()


def need_to_flip(gap, gains):
    """Minimum #row changes given the best nonnegative gain in each row."""
    if gap < 0:
        return 0
    a = np.cumsum(np.sort(gains)[::-1])
    idx = int(np.searchsorted(a, gap, side="right"))
    if idx == len(a):
        return None
    return idx + 1


def min_cost(gap, front, max_slots):
    """Smallest number of changed trials to overturn a nonnegative lead.

    front[i,c] contains the best gain using c changed trials in row i.
    The caller supplies a feasible upper bound on the number of trials.
    """
    assert gap >= 0 and (front[:, 0] == 0).all()
    if gap >= front.max(1).sum():
        return None
    dp = np.zeros(max_slots + 1, dtype=np.int64)
    for row in front[front.max(1) > 0]:
        prev = dp.copy()
        best = 0
        for cost in range(1, len(row)):
            if row[cost] > best:
                best = row[cost]
                np.maximum(dp[cost:], prev[:-cost] + best, out=dp[cost:])
    assert dp[-1] > gap and (dp[1:] >= dp[:-1]).all()
    return int(np.searchsorted(dp, gap, side="right"))


def reduction(arr, stats, op):
    return op.reduceat(arr, stats["starts"], axis=0)


def first_best(d, s, op):
    """First (lexicographic) index for each optimum."""
    best = reduction(d, s, op)
    hits = np.where(d == best[s["rows"]], np.arange(len(d)), len(d))
    ix = reduction(hits, s, np.minimum)
    assert np.array_equal(s["rows"][ix], np.arange(len(best)))
    return ix


def costs(d, stats, base, num):
    """Keep best positive change possible for each cost, plus the identity."""
    gain = base[stats["rows"]] - d
    cuts = [
        reduction(np.where(stats["slots"] == c, gain, -2 * num - 1), stats, np.maximum)
        for c in range(num + 1)
    ]
    return np.stack(cuts, axis=1).astype(np.int64)


def weights(sizes):
    den = lcm(*[int(n) for n in sizes])
    return np.array([den // n for n in sizes], dtype=np.int64), den * len(sizes)


def contrast(stats, i, j, num=5, flip_costs=False):
    """One task; index i is the reference for this signed gap."""
    gap = lambda arr: arr[:, i] - arr[:, j]
    base = gap(stats["released"])
    d = gap(stats["count"])
    a = reduction(d, stats, np.minimum)
    b = reduction(d, stats, np.maximum)
    mean = reduction(d, stats, np.add) / stats["n"]
    var = reduction((d - mean[stats["rows"]]) ** 2, stats, np.add) / stats["n"]
    pmf = law(d, stats["rows"], stats["n"], num)
    assert pmf.offset == a.sum() and pmf.support()[-1] == b.sum()
    if not np.allclose(
        pmf.moments(), [mean.sum(), var.sum()], atol=1.0e-9, rtol=1.0e-10
    ):
        raise ArithmeticError("Moment mismatch")
    assert (a <= base).all() and (base <= b).all()
    return dict(
        base=base,
        lo=a,
        hi=b,
        pmf=pmf,
        m=mean,
        var=var,
        front=costs(d, stats, base, num) if flip_costs else None,
    )


def joint(parts, num=5):
    w, den = weights([len(p["base"]) for p in parts])
    scale = 100.0 / (num * den)
    raw = lambda k: np.concatenate(
        [p[k] * int(a) for a, p in zip(w, parts, strict=True)]
    )
    gap = int(raw("base").sum())
    lower, upper = int(raw("lo").sum()), int(raw("hi").sum())
    mean = float(raw("m").sum())
    var = sum(int(a) ** 2 * p["var"].sum() for a, p in zip(w, parts, strict=True))
    prob = win_tie_loss([(int(a), p["pmf"]) for a, p in zip(w, parts, strict=True)])
    record = dict(
        released=gap * scale,
        lo=lower * scale,
        hi=upper * scale,
        expectation=mean * scale,
        sd=float(np.sqrt(var) * scale),
        win=prob[0],
        tie=prob[1],
        loss=prob[2],
        both=lower < 0 < upper,
        flexible_rows=int((raw("lo") < raw("hi")).sum()),
    )
    if gap >= 0 and all(p["front"] is not None for p in parts):
        count = need_to_flip(gap, raw("base") - raw("lo"))
        slots = min_cost(gap, raw("front"), count * num) if count is not None else None
        if slots is not None:
            assert count * 2 <= slots <= count * num
        record.update(flip_rows=count, flip_slots=slots)
    return record


def ordered(z, sign):
    if sign == 1:
        return z
    q = z.copy()
    for a, b in (
        ("lo", "hi"),
        ("hi", "lo"),
        ("released", "released"),
        ("expectation", "expectation"),
    ):
        q[a] = -z[b]
    q.update(win=z["loss"], loss=z["win"])
    q.pop("flip_rows", None)
    q.pop("flip_slots", None)
    return q
