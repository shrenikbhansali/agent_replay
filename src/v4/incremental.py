"""Evaluate a finite-bank decision while querying the replacement incrementally.

The sampling plan and support bounds must be fixed before inspecting any new
outcomes. See prereg/v4_incremental.md for the supermartingale argument.
Only NumPy and the standard library are needed here.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

FRACTIONS = (0.05, 0.15, 0.30, 0.50, 0.70, 0.90, 0.99)
GAP = 1.0e-7


def integer(v):
    if not isinstance(v, (int, np.integer)) or abs(int(v)) > 10**12:
        raise ValueError("Expected a bounded integer")
    return int(v)


@dataclass(frozen=True)
class Group:
    size: int
    weight: int
    low: int
    high: int

    def __post_init__(self):
        n, w, a, b = [integer(x) for x in (self.size, self.weight, self.low, self.high)]
        if n < 0 or n > 1_000_000 or w <= 0 or b < a or n * w * max(1, abs(a), abs(b)) > 10**14:
            raise ValueError("Invalid finite group or support")
        for k, v in zip(("size", "weight", "low", "high"), (n, w, a, b)):
            object.__setattr__(self, k, v)


@dataclass(frozen=True)
class Plan:
    offset: int
    groups: tuple[Group, ...]
    alpha: float = 0.05

    def __post_init__(self):
        if (
            not 0.0 < self.alpha < 1.0
            or not isinstance(self.groups, tuple)
            or not all(isinstance(g, Group) for g in self.groups)
        ):
            raise ValueError("Invalid risk level or group list")
        # All deterministic arithmetic is integer and safely representable.
        object.__setattr__(self, "offset", integer(self.offset))
        size = abs(self.offset) + sum(
            int(g.size) * int(g.weight) * max(1, abs(int(g.low)), abs(int(g.high))) for g in self.groups
        )
        if size > 10**14:
            raise ValueError("Scale down exact weights")

    @property
    def steps(self):
        return max((g.size for g in self.groups), default=0)

    @property
    def lower(self):
        return int(self.offset + sum(g.weight * g.size * g.low for g in self.groups))

    @property
    def upper(self):
        return int(self.offset + sum(g.weight * g.size * g.high for g in self.groups))


class Race:
    """Evaluate synchronized draws, optionally in vectorized blocks of offline replays.

    Each nonempty group contributes one signed observation per round. Only the
    first crossing is used. Every state at time t is a function of the prefix
    through round t. A double crossing falls back to the complete tally.
    """

    def __init__(self, plan, draws=1):
        if integer(draws) <= 0:
            raise ValueError("Need at least one replay")
        self.plan = plan
        self.draws = draws
        self.steps = 0
        self.sum = np.full(draws, plan.offset, dtype=np.int64)
        self.log = np.zeros((2, len(FRACTIONS), draws))
        self.answer = np.zeros(draws, dtype=np.int8)
        self.stop = np.full(draws, -1, dtype=int)
        self.blocked = np.zeros(draws, dtype=bool)
        if plan.lower > 0 or plan.upper < 0 or plan.lower == plan.upper:
            self.answer[:] = np.sign(plan.lower)
            self.stop[:] = 0

    def _threshold(self, ratio, side):
        # Each term is nonnegative for every admissible outcome. Capping a
        # log at 60 only affects values already far above the fixed threshold.
        total = np.zeros(ratio.shape)
        for j, f in enumerate(FRACTIONS):
            logs = self.log[side, j, :, None] + np.cumsum(np.log1p(f * ratio), axis=1)
            self.log[side, j] = logs[:, -1]
            total += np.exp(np.minimum(logs, 60.0))
        return total > (2 * len(FRACTIONS) / self.plan.alpha) * (1 + GAP)

    def update(self, samples):
        """One matrix per group, indexed by draw and round. No padding after exhaustion."""
        groups = self.plan.groups
        if self.steps >= self.plan.steps or len(samples) != len(groups):
            raise ValueError("Unexpected round or group count")
        a = [np.asarray(v) for v in samples]
        if any(
            x.ndim != 2 or x.shape[0] != self.draws or not np.issubdtype(x.dtype, np.integer) for x in a
        ):
            raise ValueError("Expected draws by rounds of signed integer observations")
        n = max(x.shape[1] for x in a)
        if not n or self.steps + n > self.plan.steps:
            raise ValueError("Invalid block length")
        base = np.zeros((self.draws, n), dtype=np.int64)
        delta = np.zeros_like(base)
        lower = np.zeros(n, dtype=np.int64)
        upper = np.zeros(n, dtype=np.int64)
        for g, x in zip(groups, a):
            k = min(n, max(0, g.size - self.steps))
            if x.shape[1] != k or np.any(x < g.low) or np.any(x > g.high):
                raise ValueError("Invalid count or observation")
            left = (g.size - self.steps - np.arange(k)) * g.weight
            y = x.astype(np.int64, copy=False)
            base[:, :k] += y * g.weight
            delta[:, :k] += y * left
            lower[:k] += left * g.low
            upper[:k] += left * g.high
        partial = self.sum[:, None] + np.cumsum(base, axis=1)
        past = partial - base
        u, lo, hi = past + delta, past + lower, past + upper
        assert np.all(lo <= u) and np.all(u <= hi)
        # Z is a conditionally unbiased estimate of the final population total.
        plus = self._threshold(u / np.maximum(1, -lo), 0)
        minus = self._threshold(-u / np.maximum(1, hi), 1)
        # After observing this block's current event, update the support.
        after_l = partial + lower
        after_u = partial + upper
        for g, x in zip(groups, a):
            after_l[:, : x.shape[1]] -= g.weight * g.low
            after_u[:, : x.shape[1]] -= g.weight * g.high
        certain = (after_l > 0) | (after_u < 0) | (after_l == after_u)
        event = certain | plus | minus
        first = event.argmax(1)
        ij = np.arange(self.draws), first
        take = (self.stop < 0) & ~self.blocked & event[ij]
        conflict = plus[ij] & minus[ij] & ~certain[ij]
        self.blocked |= take & conflict
        take &= ~conflict
        sign = np.where(certain[ij], np.sign(after_l[ij]), np.where(plus[ij], 1, -1))
        self.stop[take] = self.steps + first[take] + 1
        self.answer[take] = sign[take]
        self.sum = partial[:, -1].copy()
        self.steps += n
        if self.steps == self.plan.steps:
            pending = self.stop < 0
            self.answer[pending] = np.sign(self.sum[pending])
            self.stop[pending] = self.steps


def query(plan, evaluate, rng=None):
    """Conduct a new audit with fresh random orders.

    evaluate(group, row) must return that pair's fixed integer score in the
    declared support. Randomize only the request order. Do not change the
    deployed model, the scoring rule or the bank during the audit.
    """
    race = Race(plan)
    rng = np.random.default_rng() if rng is None else rng
    orders = [rng.permutation(g.size) for g in plan.groups]
    while race.stop[0] < 0:
        k = race.steps
        block = []
        for j, indices in enumerate(orders):
            if k < len(indices):
                value = integer(evaluate(j, int(indices[k])))
                block.append(np.array([[value]], dtype=np.int64))
            else:
                block.append(np.empty((1, 0), dtype=np.int64))
        race.update(block)
    return dict(
        sign=int(race.answer[0]),
        steps=race.steps,
        number=[min(g.size, race.steps) for g in plan.groups],
        risk=plan.alpha,
        forced_census=bool(race.blocked[0]),
    )


def allocation(old_a, old_b, aligned=False, subtract=False):
    """Build a raw change comparison under equal traffic per service.

    Supply past binary grades in deployment order. For aligned requests the
    new signed value is new_a - new_b, optionally minus old_a - old_b. For
    unaligned services return +new_a or -new_b for rows sampled in group 0
    or group 1 respectively. No new outcome is required for this step.
    """
    a, b = [np.asarray(v) for v in (old_a, old_b)]
    if any(v.ndim != 1 or not len(v) or not np.isin(v, (0, 1)).all() for v in (a, b)):
        raise ValueError("Expected two nonempty binary histories")
    if aligned:
        if len(a) != len(b):
            raise ValueError("Pairing requires the same requests in each service")
        d = a.astype(int) - b.astype(int)
        if subtract:
            return Plan(0, (Group(len(a), 1, -1 - int(d.max()), 1 - int(d.min())),))
        return Plan(-int(d.sum()), (Group(len(a), 1, -1, 1),))
    if subtract:
        raise ValueError("Subtract is for paired requests")
    q = math.gcd(len(a), len(b))
    x, y = len(b) // q, len(a) // q
    return Plan(y * int(b.sum()) - x * int(a.sum()), (Group(len(a), x, 0, 1), Group(len(b), y, -1, 0)))
