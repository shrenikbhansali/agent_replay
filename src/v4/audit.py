"""Survey estimators for evaluating a component swap with a finite reader budget.

Only NumPy is required. Provide Boolean old and new solver grades and incumbent
reader successes in both orders. No new reader outcomes are used by predictors.
Scores are probabilities here, not percentage points.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def binary(arr):
    a = np.asarray(arr)
    if not np.isin(a, [0, 1]).all():
        raise ValueError("Expect binary grades on every item")
    return a.astype(int)


@dataclass(frozen=True)
class Audit:
    """An incumbent deployment. The designated solver appears first, then last."""

    x: np.ndarray
    partner: np.ndarray
    reader: np.ndarray

    def __post_init__(self):
        for key in ("x", "partner", "reader"):
            object.__setattr__(self, key, binary(getattr(self, key)))
        if (
            self.x.ndim != 1
            or self.x.size < 2
            or self.partner.shape != self.x.shape
            or self.reader.shape != (2, self.x.size)
        ):
            raise ValueError("Need matched N, N and 2 x N vectors")

    def table(self):
        """Outcomes indexed by the correctness of the first and second answers.

        For absent states, use the mean of a uniform selector and record no
        support. Combining presentations can induce dependence, not extra items.
        """
        keys = np.stack((2 * self.x + self.partner, 2 * self.partner + self.x))
        n = np.bincount(keys.ravel(), minlength=4)
        hits = np.bincount(keys.ravel(), self.reader.ravel(), minlength=4)
        fallback = np.array([0.0, 0.5, 0.5, 1.0])
        return np.divide(hits, n, out=fallback, where=n > 0), n

    def predict(self, z, feasible=None):
        z = binary(z)
        if z.shape != self.x.shape:
            raise ValueError("Replacement is not aligned")
        valid = np.ones_like(z) if feasible is None else binary(feasible)
        if valid.shape != z.shape or (z > valid).any():
            raise ValueError("Feasibility must include all correct predictions")
        table, _ = self.table()
        y = self.partner
        key = lambda a: np.stack([2 * a + y, 2 * y + a])
        old, proposed = table[key(self.x)], table[key(z)]
        symmetric = table.copy()
        symmetric[1:3] = table[1:3].mean()
        bias = table[2] - table[1]
        select = 0.5 + np.array([[0.5], [-0.5]]) * bias
        same = self.x == z
        both = lambda values: np.broadcast_to(values, (2, z.size)).astype(float)
        return dict(
            stable=np.where(same, self.reader, proposed),
            cells=proposed,
            shifted=self.reader + proposed - old,
            unordered=symmetric[key(z)],
            preference=select * z + (1 - select) * y,
            mean=both((z + y) / 2),
            feasible=both(np.where(valid, z, y)),
            ceiling=both(np.maximum(z, y)),
            solo=both(z),
            paired=self.reader.astype(float),
            direct=both(0),
        )

    def forecast(self, z):
        """Analytic gain per slot under a frozen order-conditional table."""
        z = binary(z)
        if z.shape != self.x.shape:
            raise ValueError("Replacement is not aligned")
        a, b, c, d = self.table()[0]
        delta = (z - self.x).mean()
        change = (z != self.partner).mean() - (self.x != self.partner).mean()
        common = 0.5 * ((d - a) * delta + (b + c - a - d) * change)
        signed = 0.5 * (c - b) * delta
        return np.array([common + signed, common - signed])


def estimate(prediction, sample, observed):
    """Estimate a finite-population mean from a simple random sample.

    Return the difference estimate and its usual estimated standard error.
    This function does not choose the sample. Require one uniform sample,
    shared across slots, drawn independently of the reader's answers.
    """
    v = np.asarray(prediction, dtype=float)
    idx = np.asarray(sample)
    y = binary(observed)
    if v.ndim < 1 or idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("Expect an index vector for the sampled requests")
    m = len(idx)
    n = v.shape[-1]
    if not (2 <= m <= n and np.all((idx >= 0) & (idx < n)) and len(np.unique(idx)) == m):
        raise ValueError("Invalid without-replacement sample")
    if v.shape[:-1] + (m,) != y.shape or not np.isfinite(v).all():
        raise ValueError("Mismatched observations")
    errors = y - v[..., idx]
    mean = v.mean(-1) + errors.mean(-1)
    se = np.sqrt((1.0 - m / n) * errors.var(-1, ddof=1) / m)
    return mean, se


def fixed_choices(x, y, z, before, after):
    """Exact accounting for a pure selector, given chosen source identities.

    before and after are zero/one indicators of choosing the designated solver,
    not displayed indices. Supports any leading dimensions, e.g. both orders.
    The first summand is available before rescoring the new reader. The second
    summand is a diagnostic, never used for pre-deployment prediction.
    """
    x, y, z, before, after = map(binary, (x, y, z, before, after))
    retained = before * (z - x)
    switches = (after - before) * (z - y)
    actual = np.where(after, z, y) - np.where(before, x, y)
    np.testing.assert_array_equal(retained + switches, actual)
    return retained, switches


def worst_regret(left, right):
    """Two actions and two indistinguishable cases with nonnegative opposite gaps."""
    if min(left, right) < 0:
        raise ValueError("Expected nonnegative gaps")
    return (left * right) / (left + right) if left + right else 0.0
