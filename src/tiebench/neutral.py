"""Predict a half-label comparator using counts from preference training only."""

import numpy as np


def offset(vector, authors):
    """Correction applied to the released logit. Inputs have no policy scores."""
    g = np.asarray(vector, float)
    ij = np.asarray(authors)
    assert g.ndim == 1 and ij.ndim == 2 and ij.shape[1] == 2
    assert ij.min() >= 0 and ij.max() < len(g) and np.isfinite(g).all()
    return (g[ij[:, 0]] - g[ij[:, 1]]) / 2


def shift(values, correction, arm):
    if arm not in ("released", "reversed"):
        raise ValueError(arm)
    assert values.shape[-1] == len(correction)
    return values + (-1 if arm == "released" else 1) * correction


def kl(x, y):
    """KL(Bernoulli(sigmoid(x)) || Bernoulli(sigmoid(y)))."""
    p = np.exp(-np.logaddexp(0, -x))
    k = np.logaddexp(0, y) - np.logaddexp(0, x) + p * (x - y)
    assert k.min(initial=0) > -1e-10
    return np.maximum(k, 0)


def statistics(target, estimate, beneficiary):
    """Per-example metrics, in logit units or percentage points."""
    assert estimate.shape == target.shape and target.ndim == 2 and target.shape[1:] == beneficiary.shape
    diff = estimate - target
    win = 50 * (np.sign(estimate) - np.sign(target))
    return dict(
        distance=abs(diff),
        square=diff**2,
        divergence=kl(target, estimate),
        disagree=abs(win),
        favor=win * beneficiary,
    )


def paired(target, first, second, correction):
    """No independence: average MSE improvement equals the change-forecast gain over zero."""
    r = shift(first, correction, "released")
    v = shift(second, correction, "reversed")
    mid = (first + second) / 2
    pred = (mid - target) ** 2 + ((first - second) / 2 - correction) ** 2
    np.testing.assert_allclose(((r - target) ** 2 + (v - target) ** 2) / 2, pred, atol=1e-10, rtol=1e-9)
    observed = 50.0 * (np.sign(r) - np.sign(v))
    return dict(
        disagree=abs(observed),
        favor=observed * np.sign(correction),
        distance=abs(r - v),
        square=(r - v) ** 2,
        residual=(mid - target) ** 2,
    )
