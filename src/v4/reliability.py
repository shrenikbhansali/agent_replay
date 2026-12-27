"""Solver-specific score calibration for a reader whose members can change.

Inputs are four rotations x requests x candidates, in model identity order.
Never use evaluation answer correctness to choose a candidate.
"""

from dataclasses import dataclass
import numpy as np
from tiebench import hx
from .report_competition import argmax


def logit(x):
    p = np.clip(x, 1.0e-6, 1.0 - 1.0e-6)
    return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


@dataclass(frozen=True)
class Slate:
    names: tuple
    scores: np.ndarray
    feasible: np.ndarray
    passed: np.ndarray
    rotation: np.ndarray

    def __post_init__(self):
        n, k = self.passed.shape
        assert self.scores.shape == (4, n, k) and k == len(self.names)
        assert (
            np.isfinite(self.scores).all()
            and self.scores.max() <= 1 + 1.0e-6
            and self.scores.min() >= 0
        )
        assert self.feasible.shape == (n, k) and self.rotation.shape == (n,)
        assert np.isin(self.rotation, range(4)).all()
        assert np.isin(self.passed, (0, 1)).all() and np.isin(self.feasible, (0, 1)).all()
        assert np.all(self.passed <= self.feasible)

    def subset(self, mask):
        return Slate(
            self.names,
            self.scores[:, mask],
            self.feasible[mask],
            self.passed[mask],
            self.rotation[mask],
        )


def slate(p, names, scores):
    feasible = np.stack([p.signal[m] for m in names], axis=1)
    labels = np.stack([p.ok[m] for m in names], axis=1)
    rotation = np.array([int(hx(["v4-reliability", v["id"]])[:10], 16) % 4 for v in p.rows])
    return Slate(tuple(names), scores, feasible, labels, rotation)


def odds(panel):
    totals = panel.passed.sum(0)
    count = panel.feasible.sum(0)
    return logit((totals + 0.5) / (count + 1))


def offsets(logits, valid, target):
    """Match calibrated marginal hit rates on available candidates only."""
    assert logits.ndim == 3 and logits.shape[1:] == valid.shape
    ok = valid.astype(float)[None, :, :]
    total = ok.sum((0, 1)) * logits.shape[0]
    lo = np.full(len(target), -48.0)
    hi = -lo
    for _ in range(35):
        mid = 0.5 * (lo + hi)
        mass = (sigmoid(logits + mid) * ok).sum((0, 1))
        pos = mass < target * total
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return np.where(total > 0, 0.5 * (lo + hi), 0.0)


def logistic(logits, valid, target, ridge=1.0):
    """One slope and K intercepts. Penalize every coefficient including intercepts."""
    q, n, k = logits.shape
    good = valid.astype(bool)
    model = np.where(good)[1]
    z = logits[:, good].ravel()
    y = np.tile(target[good], q)
    design = np.column_stack([z, np.eye(k)[np.tile(model, q)]])
    beta = np.zeros(k + 1)
    penalty = np.eye(k + 1) * ridge

    def objective(b):
        eta = design @ b
        return (np.logaddexp(eta, 0.0) - y * eta).sum() / q + (b @ penalty @ b) / 2

    for _ in range(24):
        p = sigmoid(design @ beta)
        h = (design.T * (p * (1 - p))) @ design / q + penalty
        grad = design.T @ (p - y) / q + penalty @ beta
        step = np.linalg.solve(h, grad)
        if np.max(np.abs(step)) < 1.0e-7:
            break
        f = objective(beta)
        factor = 1.0
        while factor > 1.0e-5 and objective(beta - factor * step) > f:
            factor *= 0.5
        beta -= factor * step
    return beta


def fit(panel, old, level="one"):
    assert panel.names[1:] == old.names[1:] and len(panel.passed) == len(old.passed) > 0
    pr = logit(panel.scores)
    if level == "one":
        pr = pr[panel.rotation, np.arange(len(panel.rotation))][None, :, :]
    elif level != "all":
        raise ValueError(level)
    conditional = odds(panel)
    correction = np.zeros_like(conditional)
    correction[0] = conditional[0] - odds(old)[0]
    adj = offsets(pr, panel.feasible, sigmoid(conditional))
    learned = logistic(pr, panel.feasible, panel.passed)
    return dict(
        odds=conditional, change=correction, bias=adj, accuracy=panel.passed.mean(0), coef=learned
    )


def select(names, scores, feasible, params):
    """Only scores, validity at inference, and frozen parameters are used here."""
    n, k = feasible.shape
    ok = np.where(feasible.any(1, keepdims=True), feasible, True)
    lv = logit(scores)
    vals = dict(
        raw=scores,
        rank=params["accuracy"],
        prior=params["odds"],
        add=lv + params["odds"],
        shift=lv + params["change"],
        center=lv + params["bias"],
        logistic=lv * params["coef"][0] + params["coef"][1:],
    )
    return {key: argmax(np.where(ok, values, -np.inf), names) for key, values in vals.items()}


def outcomes(data, params):
    """Scores for the expected single rotation, one hashed rotation and four calls."""
    n = len(data.rotation)
    values = {}
    for prefix, mat in (("order", data.scores), ("pool", data.scores.mean(0))):
        for k, idx in select(data.names, mat, data.feasible, params).items():
            correct = data.passed[np.arange(n), idx]
            if prefix == "order" and correct.ndim == 2:
                values["average_" + k] = correct.mean(0)
                values["random_" + k] = correct[data.rotation, np.arange(n)]
                values["range_" + k] = correct.max(0) - correct.min(0)
            elif k in ["prior", "rank"]:
                values[k] = correct
            else:
                values["pooled_" + k] = correct
    return values


def crossfit(scores, old, groups, level="one"):
    groups = np.asarray(groups)
    assert len(groups) == len(scores.feasible)
    all_scores = {}
    params = []
    for group in np.unique(groups):
        idx = groups == group
        f = fit(scores.subset(~idx), old.subset(~idx), level)
        preds = outcomes(scores.subset(idx), f)
        params.append({k: v.tolist() for k, v in f.items()})
        for k, v in preds.items():
            all_scores.setdefault(k, np.full(len(groups), np.nan))[idx] = v
    assert all(np.isfinite(v).all() for v in all_scores.values())
    return all_scores, params
