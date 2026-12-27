"""Sequential comparisons of two policies on a finite, fixed benchmark.

All inputs needed to prepare a decision are old observations or metadata of
the available alternatives. Reader outcomes are supplied *after* a call is
requested. A Python and NumPy example is in demo/upgrade. No model is loaded.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np


@lru_cache(maxsize=64)
def logfactorials(n):
    # A prefix is reused at all looks. Keep the table immutable.
    if not (1 <= n <= 1_000_000):
        raise ValueError("Expected 1 to 1,000,000 items per group")
    table = np.zeros(n + 2)
    table[1:] = np.cumsum(np.log(np.arange(1, n + 2, dtype=np.longdouble)), dtype=np.longdouble)
    table.setflags(write=False)
    return table


def interval(n, seen, success, alpha, prior=None):
    """A time-uniform confidence set for a count sampled without replacement.

    The reference distribution is uniform over the n+1 possible counts.
    An optional pre-audit prediction receives half of its mass. The prior is
    a choice of betting rule. No Bayesian assumption about the bank is needed.
    See Waudby-Smith & Ramdas (2020), https://arxiv.org/abs/2006.04347.
    """
    k = np.asarray(success)
    if not (
        isinstance(n, (int, np.integer))
        and 0 < n <= 1_000_000
        and isinstance(seen, (int, np.integer))
        and 0 <= seen <= n
        and 0 < alpha < 1
        and np.issubdtype(k.dtype, np.integer)
        and np.all((k >= 0) & (k <= seen))
    ):
        raise ValueError("Invalid finite population, prefix count or error level")
    if prior is not None and (not isinstance(prior, (int, np.integer)) or not 0 <= prior <= n):
        raise ValueError("Prior count must be an integer in the population")
    s = k.astype(np.int64)
    if seen == n:
        return s.copy(), s.copy()
    if seen == 0:
        return np.zeros_like(s), np.full_like(s, n)
    f = seen - s
    g = logfactorials(n)

    def likelihood(q):
        # Ordered sample, so no choose(seen,s) factor is needed.
        good = (q >= s) & (q <= n - f)
        return np.where(
            good,
            g[q]
            - g[np.maximum(0, q - s)]
            + g[n - q]
            - g[np.maximum(0, n - q - f)]
            + g[n - seen]
            - g[n],
            -np.inf,
        )

    mix = g[s] + g[f] - g[seen + 1]
    if prior is not None:
        mix = np.logaddexp(mix, likelihood(prior)) - math.log(2)
    # Widen the interval very slightly for floating-point roundoff.
    threshold = mix + math.log(alpha) - 1e-6

    # Unimodal as a function of total successes, from successive likelihood
    # ratios. There can be two modes at consecutive integers.
    mode = np.minimum(n - f, s * (n + 1) // seen)
    if not np.all(likelihood(mode) >= threshold):
        raise ArithmeticError("Empty single-look set")
    low = s.copy()
    high = mode.copy()
    while np.any(low < high):
        mid = (low + high) // 2
        keep = likelihood(mid) >= threshold
        low, high = np.where(keep, low, mid + 1), np.where(keep, mid, high)
    first = low.copy()
    low = mode.copy()
    high = n - f
    while np.any(low < high):
        mid = (low + high + 1) // 2
        keep = likelihood(mid) >= threshold
        low, high = np.where(keep, mid, low), np.where(keep, high, mid - 1)
    return first, low


def binary(a, name="value"):
    v = np.asarray(a)
    if v.ndim != 1 or not len(v) or not np.isin(v, [0, 1]).all():
        raise ValueError(f"Expected a nonempty binary vector of {name}")
    return v.astype(np.int64)


def known_labels(grades, eligible=None):
    """Return 0 or 1 when the eligible candidates agree, otherwise -1."""
    g = np.asarray(grades)
    if g.ndim != 2 or min(g.shape) < 1 or not np.isin(g, [0, 1]).all():
        raise ValueError("Expected a binary request by proposal matrix")
    avail = np.ones_like(g) if eligible is None else np.asarray(eligible)
    if g.shape != avail.shape or not np.isin(avail, [0, 1]).all():
        raise ValueError("Bad eligibility flags")
    avail = (avail != 0) | ~avail.any(1, keepdims=True)
    wins = np.any(avail & (g == 1), axis=1)
    losses = np.any(avail & (g == 0), axis=1)
    return np.where(wins, np.where(losses, -1, 1), 0)


def integers(a, name):
    v = np.asarray(a)
    if (
        v.ndim != 1
        or not len(v)
        or not np.issubdtype(v.dtype, np.integer)
        or np.max(np.abs(v.astype(float))) > 1e11
    ):
        raise ValueError(f"Expected a bounded vector of integers for {name}")
    return v.astype(np.int64)


@dataclass(frozen=True)
class Decision:
    """The difference in mean scores is (offset + coefficient @ new) / scale.

    The vector 'fixed' supplies grades logically forced by a pure selection
    rule. Use -1 for unresolved calls. The predictor, if used, must be fixed
    before seeing any of the audited model's new grades.
    """

    offset: int
    coefficient: np.ndarray
    scale: int
    fixed: np.ndarray
    predicted: np.ndarray | None = None

    def __post_init__(self):
        w = integers(self.coefficient, "coefficient")
        v = integers(self.fixed, "fixed")
        if (
            w.shape != v.shape
            or not np.all(np.isin(v, [-1, 0, 1]))
            or np.any(w == 0)
            or len(w) > 1_000_000
            or not isinstance(self.offset, (int, np.integer))
            or not isinstance(self.scale, (int, np.integer))
            or self.scale <= 0
            or max(abs(int(self.offset)), int(self.scale)) > 1e17
        ):
            raise ValueError("Invalid comparison")
        object.__setattr__(self, "coefficient", w)
        object.__setattr__(self, "fixed", v)
        if self.predicted is not None:
            p = binary(self.predicted, "predictions")
            if p.shape != v.shape:
                raise ValueError("Bad prediction shape")
            object.__setattr__(self, "predicted", p)

    def evaluate(self, new):
        y = binary(new, "audited outcomes")
        if y.shape != self.fixed.shape or np.any((self.fixed != -1) & (self.fixed != y)):
            raise ValueError("Audited outcomes disagree with the selection contract")
        return int(self.offset + self.coefficient @ y)

    @classmethod
    def allocation(cls, old0, old1, fixed, predicted=None, direction=1):
        """Equal traffic, one change. Positive favors service zero."""
        x, y = binary(old0), binary(old1)
        if direction not in (-1, 1):
            raise ValueError("Direction must be 1 for an upgrade or -1 for a cut")
        multiple = math.lcm(len(x), len(y))
        w = direction * np.repeat([multiple // len(x), -multiple // len(y)], [len(x), len(y)])
        return cls(-int(w @ np.concatenate([x, y])), w, 2 * multiple, fixed, predicted)

    @classmethod
    def versus(cls, baseline, fixed, predicted=None):
        """Positive favors the audited reader over a known fallback."""
        b = binary(baseline)
        return cls(-int(b.sum()), np.ones_like(b), len(b), fixed, predicted)


@dataclass(frozen=True)
class Stratum:
    weight: int
    indices: np.ndarray
    flip: np.ndarray
    prior: int | None

    def __len__(self):
        return len(self.indices)


def strata(decision, method):
    if method not in ("direct", "screen", "prior", "split"):
        raise ValueError("Unrecognized sampling rule")
    w = decision.coefficient
    active = np.ones(len(w), bool) if method == "direct" else decision.fixed < 0
    base = int(decision.offset + w[~active] @ decision.fixed[~active] + w[active & (w < 0)].sum())
    groups = []
    use_prior = method in ("prior", "split")
    if use_prior and decision.predicted is None:
        raise ValueError("Predictions must be supplied before any outcomes")
    pred = decision.predicted ^ (w < 0) if use_prior else np.zeros(len(w), int)
    for u in np.unique(np.abs(w[active])):
        eligible = active & (np.abs(w) == u)
        for sub in (0, 1) if method == "split" else (None,):
            pick = np.flatnonzero(eligible if sub is None else eligible & (pred == sub))
            if len(pick):
                prior = int(pred[pick].sum()) if use_prior else None
                groups.append(Stratum(int(u), pick, w[pick] < 0, prior))
    return base, groups


def schedule(groups):
    """Simultaneous looks in each nonempty stratum and at each census."""
    ends = {len(g) for g in groups}
    if not ends:
        return []
    ceiling = max(ends)
    return sorted(
        ends | {n for n in (8, 16, 32, 64, 128, 256) if n < ceiling} | set(range(512, ceiling, 512))
    )


class Bounds:
    """Vectorized running intersections for one or many audits sharing a plan."""

    def __init__(self, base, groups, alpha, draws=1):
        if not 0 < alpha < 1:
            raise ValueError("Risk must be in (0,1)")
        self.base = base
        self.groups = groups
        self.risk = alpha / max(1, len(groups))
        self.left = [np.zeros(draws, dtype=np.int64) for g in groups]
        self.right = [np.full(draws, len(g), dtype=np.int64) for g in groups]
        self.invalid = np.zeros(draws, bool)
        self.draws = draws
        self.prefix = 0

    def update(self, look, totals):
        if look <= self.prefix or len(totals) != len(self.groups):
            raise ValueError("Expected a longer prefix for every group")
        for j, (g, t) in enumerate(zip(self.groups, totals)):
            m = min(look, len(g))
            if m <= self.prefix:
                continue
            if np.shape(t) != (self.draws,):
                raise ValueError("A cumulative count is required per realization")
            low, high = interval(len(g), m, t, self.risk, g.prior)
            self.left[j] = np.maximum(low, self.left[j])
            self.right[j] = np.minimum(high, self.right[j])
            self.invalid |= self.left[j] > self.right[j]
        self.prefix = look

    def limits(self):
        lower = np.full(self.draws, self.base, dtype=np.int64)
        upper = lower.copy()
        for g, a, b in zip(self.groups, self.left, self.right):
            lower += g.weight * a
            upper += g.weight * b
        return lower, upper

    def decide(self):
        lo, hi = self.limits()
        result = np.where(lo > 0, 1, np.where(hi < 0, -1, 0))
        done = ((lo > 0) | (hi < 0) | ((lo == 0) & (hi == 0))) & ~self.invalid
        return result, done


def audit(decision, query, *, method="screen", alpha=0.05, seed=None, budget=None):
    """Resolve the sign if possible. Query(indices) must return the requested grades.

    Use a fresh random draw independent of all grades, do not try several
    orders and report only one. Missing grades invalidate the comparison.
    """
    rng = np.random.default_rng(seed)
    base, groups = strata(decision, method)
    bounds = Bounds(base, groups, alpha)
    order = [rng.permutation(len(g)) for g in groups]
    calls = 0
    sums = [np.zeros(1, dtype=np.int64) for g in groups]
    trail = []
    if budget is None:
        budget = len(decision.fixed)
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("Budget must be a nonnegative integer")
    looks = schedule(groups)
    for m in [0] + looks:
        if m > 0:
            nxt = sum(min(m, len(g)) for g in groups)
            if nxt > budget:
                break
            for g, ix, total in zip(groups, order, sums):
                todo = ix[bounds.prefix : m]
                if not len(todo):
                    continue
                chosen = g.indices[todo]
                grade = binary(query(chosen.copy()), "requested new grades")
                if len(grade) != len(chosen):
                    raise ValueError("Wrong number of outcomes returned")
                total[0] += int((grade ^ g.flip[todo]).sum())
            calls = nxt
            bounds.update(m, sums)
        ans, done = bounds.decide()
        lo, hi = bounds.limits()
        if bounds.invalid[0]:
            lo[0] = base
            hi[0] = base + sum(g.weight * len(g) for g in groups)
        if not looks or m == looks[-1]:
            exact = base + sum(int(t[0]) * g.weight for t, g in zip(sums, groups))
            ans[0] = np.sign(exact)
            lo[0] = hi[0] = exact
            done[0] = True
        trail.append(dict(calls=calls, low=int(lo[0]), high=int(hi[0])))
        if done[0]:
            break
    return dict(
        decision=int(ans[0]) if done[0] else None,
        calls=calls,
        total=len(decision.fixed),
        eligible=sum(len(g) for g in groups),
        low=int(lo[0]) / decision.scale,
        high=int(hi[0]) / decision.scale,
        alpha=alpha,
        scale=decision.scale,
        looks=trail,
    )
