"""One-sided inference for a weighted sum of panel minima. See route_inference.md.

All panels share the same row order for components (or for bootstrap replicas).
Component contributions and influences include within-panel weights only.
The numerical bounds are in ordinary floating point, without interval arithmetic.
"""
from dataclasses import dataclass
from math import ceil, log, sqrt
from statistics import NormalDist

import numpy as np


@dataclass(frozen=True)
class WaldBound:
    lower: float
    witness: float
    assignment: tuple
    retained: tuple

    @property
    def gap(self):
        return self.witness - self.lower


def _arrays(rows, weights, alpha):
    x = [np.asarray(v, dtype=float) for v in rows]
    if not x or not 0 < alpha < .5:
        raise ValueError("Need at least one panel and 0 < alpha < 0.5")
    if any(v.ndim != 2 or v.size == 0 or len(v) != len(x[0])
           or not np.isfinite(v).all() for v in x):
        raise ValueError("Expected finite matrices with a common row count")
    w = np.full(len(x), 1/len(x)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(x),) or not (w >= 0).all() or abs(w.sum()-1) > 1.e-12:
        raise ValueError("Panel weights must be nonnegative and sum to one")
    return x, w


def _means(values, x):
    m = [np.asarray(v, dtype=float) for v in values]
    if (len(m) != len(x) or any(u.shape != (v.shape[1],) or not np.isfinite(u).all()
                              for u, v in zip(m, x))):
        raise ValueError("One finite mean per column of every panel is required")
    return m


def _dual(x, linear, sweeps, c=None):
    """Upper bound max_a ||sum_l x_la||^2 - sum_l linear_la.

    With c, bound max_a ||sum_l x_la|| - sum_l c_la by a scalar root instead.
    Assumes linear == 0 in that case. Every edge sweep preserves feasibility.
    """
    if not isinstance(sweeps, int) or sweeps < 0:
        raise ValueError("sweeps must be a nonnegative integer")
    base = [(v*v).sum(axis=0)-cost for v, cost in zip(x, linear)]
    if c is not None:
        base = [b-d*d for b, d in zip(base, c)]
    edges = []
    for i, v in enumerate(x):
        for k in range(i):
            p = v.T @ x[k]
            if c is not None:
                p -= np.outer(c[i], c[k])
            edges.append([i, k, 2*p, p.max(axis=1), p.max(axis=0)])
    starts = np.cumsum([0]+[len(b) for b in base[:-1]])
    slopes = 2*np.concatenate(c) if c is not None else None
    for sweep in range(sweeps+1):
        scores = [v.copy() for v in base]
        for i, k, p, left, right in edges:
            slack = max(0., float((p-left[:,None]-right[None,:]).max()))
            scores[i] += left+slack
            scores[k] += right
        s = sum(map(np.max, scores))
        if c is not None:
            values = np.concatenate(scores)
            lo, s = 0., sqrt(max(0., s))
            for _ in range(54):
                mid = (lo+s)/2
                if np.maximum.reduceat(values-slopes*mid, starts).sum() > mid*mid:
                    lo = mid
                else:
                    s = mid
            scores = [v-2*s*d for v, d in zip(scores, c)]
        if sweep == sweeps or not edges:
            return float(s), tuple(int(np.argmax(v)) for v in scores)
        for edge in edges:
            i, k, p, left, right = edge
            a, b = scores[i]-left, scores[k]-right
            pair = a[:, None] + b[None, :] + p
            scores[i], scores[k] = .5*pair.max(axis=1), .5*pair.max(axis=0)
            edge[3], edge[4] = scores[i]-a, scores[k]-b


def wald_lower(means, influences, *, alpha=.05, weights=None, sweeps=8):
    """Conservative bracket of the smallest fixed-assignment Wald lower endpoint.

    means[l] is length J_l. influences[l] has shape G x J_l. Each column's
    norm is a standard error. Only .lower is a usable confidence limit.
    """
    x, w = _arrays(influences, weights, alpha)
    m = _means(means, x)
    z = NormalDist().inv_cdf(1-alpha)
    keep, vectors, costs = [], [], []
    for u, v, weight in zip(m, x, w):
        ids = []
        for j in np.argsort(u, kind="stable"):
            if any(u[j]-u[k] >= z*np.linalg.norm(v[:,j]-v[:,k]) for k in ids):
                continue
            ids.append(int(j))
        keep.append(ids)
        vectors.append(z*weight*v[:,ids])
        costs.append(weight*(u[ids]-u.min()))
    est = float(sum(q*u.min() for q, u in zip(w, m)))
    zeroes = [np.zeros_like(d) for d in costs]
    cap, guess = _dual(vectors, zeroes, sweeps, costs)
    cap = min(cap, sum(np.max(np.linalg.norm(v, axis=0)-d) for v, d in zip(vectors, costs)))
    # A feasible assignment supplies an upper bracket, never a valid lower limit.
    def witness(ids):
        a = list(ids)
        total = sum(v[:,j] for v, j in zip(vectors, a))
        for _ in range(2):
            for i, (v, d) in enumerate(zip(vectors, costs)):
                other = total-v[:,a[i]]
                a[i] = int(np.argmax(np.linalg.norm(other[:,None]+v, axis=0)-d))
                total = other+v[:,a[i]]
        val = sum(d[j] for d, j in zip(costs, a))-np.linalg.norm(total)
        return float(est+val), tuple(k[j] for k, j in zip(keep, a))
    value, assignment = min(witness(guess), witness([0]*len(costs)))
    return WaldBound(min(float(est-cap), value), value, assignment, tuple(map(len, keep)))


def finite_lower(contributions, cap, *, rates=(.1,.25,.5,.75,.9,.98),
                 weights=None, alpha=.05, sweeps=4):
    """Mixture lower limit for independent fixed-weight group contributions.

    contributions[l] is G x J_l and its column sums are that panel's means.
    cap[g] must bound the absolute combined contribution for *every possible*
    draw in group g. Choose it and the dimensionless rates before assessment.
    """
    x, w = _arrays(contributions, weights, alpha)
    x = [q*v for q, v in zip(w, x)]
    h = np.asarray(cap, dtype=float)
    rates = np.asarray(rates, dtype=float)
    if (rates.ndim != 1 or rates.size == 0 or not ((0 < rates) & (rates < 1)).all()
            or h.shape != (len(x[0]),) or not np.isfinite(h).all()
            or np.any(h < 0) or h.max() <= 0):
        raise ValueError("Check positive caps and rates strictly between zero and one")
    low = sum(v.min(axis=1) for v in x)
    high = sum(v.max(axis=1) for v in x)
    if np.any(np.maximum(-low, high) > h*(1+1.e-12)):
        raise ValueError("Observed contribution exceeds supplied cap")
    ref = [v[:,np.argmin(v.sum(axis=0))] for v in x]
    delta = [v-r[:,None] for v, r in zip(x, ref)]
    t = sum(ref)
    lam = rates/h.max()
    bound = []
    for b in lam:
        a = b/(1+b*t)
        r = np.maximum(0., a*(t-low))
        if np.any(r >= 1):
            raise ValueError("Choose rates farther from one")
        # psi(r) is increasing. Upper bound by a geometric tail near zero.
        psi = .5 + r/(3*(1-r))
        large = r > .01
        y = r[large]
        psi[large] = (-np.log1p(-y)-y)/(y*y)
        vectors = [(a*np.sqrt(psi))[:,None]*v for v in delta]
        cost, _ = _dual(vectors, [a@v for v in delta], sweeps)
        bound.append(max(np.log1p(b*t).sum()-cost, np.log1p(b*low).sum()))
    rhs = np.asarray(bound) - log(1/alpha)
    lo, hi = float(np.min(rhs/lam)), float(np.max(rhs/lam))
    for _ in range(60):
        mid = (lo+hi)/2
        if np.logaddexp.reduce(rhs-lam*mid) >= log(len(lam)):
            lo = mid
        else:
            hi = mid
    return lo


def bootstrap_upper(means, perturbations, *, alpha=.05, gamma=0., weights=None):
    """Upper limit using all assignments, optionally with a two-step gap correction.

    perturbations[l] is B x J_l, with shared, centered bootstrap replicas.
    """
    x, w = _arrays(perturbations, weights, alpha)
    m = _means(means, x)
    if not 0 <= gamma < alpha:
        raise ValueError("Need 0 <= gamma < alpha")
    def quantile(draws, tail):
        k = ceil((1-tail)*(len(draws)+1))
        if k > len(draws):
            raise ValueError("Increase the number of bootstrap draws")
        return float(np.partition(draws, k-1)[k-1])
    r = (quantile(np.max([np.ptp(v, axis=1) for v in x], axis=0), gamma)
         if gamma else float("inf"))
    score = sum(q*np.max(-v-np.maximum(u-u.min()-r, 0), axis=1)
                for q, v, u in zip(w, x, m))
    return float(sum(q*u.min() for u, q in zip(m, w)))+quantile(score, alpha-gamma)
