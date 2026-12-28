"""Synthetic checks. Enumerate small assignments directly with rational weights."""

from fractions import Fraction as Q
from itertools import product
from math import prod

import numpy as np

import binary_cases as cases
import binary_law as law
import binary_limit as bounds


def reference(v):
    # Equal mass atoms, take the upper two thirds, then dissolve ties.
    n = len(v)
    chosen = sorted(i for i in range(n) for _ in range(3))
    chosen.sort(key=lambda i: -int(v[i]))
    keep = chosen[: 2 * n]
    h = [Q(sum(v[j] == x for j in keep), 2 * n * sum(x == y for y in v)) for x in v]
    g = [Q(3, n) - 2 * a for a in h]
    assert sum(h) == sum(g) == 1 and min(h + g) >= 0
    return h, g


def score(rows, b, a, keys, coin):
    hs, ls = zip(*(reference(x.tolist()) for x in keys), strict=True)
    pair = win = Q(0)
    for pick in product(*(range(len(t)) for t in keys)):
        p = (
            2 * prod(u[i] for u, i in zip(hs, pick))
            + prod(v[i] for v, i in zip(ls, pick))
        ) / 3
        sums = sum(r[i] for r, i in zip(rows, pick, strict=True))
        if sums[b] > sums[a]:
            pair += p
        if sums[b] > np.delete(sums, b).max():
            win += p
    s = coin["tests"][0]
    assert s["pair"] == law.decimal(pair)
    assert s["all"][0] <= win * 10**15 <= s["all"][1]


def rational_lp(rows, b):
    # A small full LP with a variable for each display (no column generation).
    # Check that both candidate limits are bracketed as claimed.
    from scipy.optimize import linprog

    info = bounds.report(rows, b)
    start = np.cumsum([0] + [len(r) for r in rows])
    box = [(0, 1 / len(r)) for r in rows for _ in r] + [(0, 1)]
    gap = np.vstack([np.delete(r[:, b, None] - r, b, axis=1) for r in rows])
    equality = np.zeros((len(rows), len(gap) + 1))
    equality[:, -1] = -1
    for k in range(len(rows)):
        equality[k, start[k] : start[k + 1]] = 1
    for kind in ["free", "restricted"]:
        if kind == "restricted":
            if info[kind]["limit"] is None:
                continue
            lo = hi = Q(info[kind]["limit"])
            gap = gap.astype(float)
            for row, i, j in zip(rows, start[:-1], start[1:], strict=True):
                for a in [0, 1]:
                    mask = row[:, b] == a
                    if mask.any():
                        gap[i:j][mask] = gap[i:j][mask].mean(axis=0)
        else:
            lo, hi = map(Q, (info[kind]["lower"], info[kind]["upper"]))
        # Check near the limit when the necessary strict margins are achievable.
        obj = np.r_[np.zeros(len(gap)), -1.0]
        lp = linprog(
            obj,
            A_ub=np.c_[-gap.T, np.zeros(gap.shape[1])],
            b_ub=-np.full(gap.shape[1], 1e-6),
            A_eq=equality,
            b_eq=np.zeros(len(rows)),
            bounds=box,
            method="highs",
        )
        assert lp.success or (lo == 0 and lp.status == 2)
        if lp.success:
            assert float(lo) - 1e-4 <= -lp.fun <= float(hi) + 1e-4


def run():
    rng = np.random.default_rng(5457)
    factors = [([int(x) for x in rng.integers(1, 40, 3)], 5) for _ in range(26)]
    assert np.array_equal(law.multiply(factors), law.multiply(factors, fast=False))
    for i in range(41):
        m = int(rng.integers(2, 5))
        rows = [rng.integers(0, 2, (n, m)) for n in [2, 3, 6, 2]]
        conf = [rng.integers(0, 4, r.shape) for r in rows]
        if i <= 1:
            rows = [np.full_like(r, i) for r in rows]
        info = law.analyze(rows, conf)
        a, b = info["leader"], info["runner"]
        for k, key in [
            ("grade", [r[:, b] for r in rows]),
            ("margin", [z[:, b] for z in conf]),
            ("pair", [r[:, b] - r[:, a] for r in rows]),
        ]:
            score(rows, b, a, key, info["coin"][k])
        hits = 0
        total = 0
        for pick in product(*(range(len(t)) for t in rows)):
            vals = sum(r[j] for j, r in zip(pick, rows, strict=True))
            hits += int(vals[b] > vals[a])
            total += 1
        assert (
            law.decimal(Q(hits, total))
            == info["independent"]["individual"][str(b)]["strict"]
        )
        rational_lp(rows, b)
        for summary in cases.inspect(rows, info):
            target = summary["id"]
            for j, cap in summary["all_caps"].items():
                gap = [r[:, target] - r[:, int(j)] for r in rows]
                # Direct minimization of the bound from all row thresholds.
                num = [Q(1)]
                for thresholds in product(*(set(map(int, z)) for z in gap)):
                    if sum(thresholds) < 1:
                        cost = sum(
                            Q(int(np.maximum(0, x - c).sum()), len(x))
                            for x, c in zip(gap, thresholds)
                        )
                        num.append(cost / (1 - sum(thresholds)))
                assert min(num) == Q(cap)
    # The two edge cases considered in the technical review.
    plate = [np.array([[1, 1], [1, 0]]), np.array([[0, 0], [0, 1]])]
    assert bounds.restricted(plate, 0)["limit"] is None
    sample = [np.array([[1, 0], [1, 1]] + [[0, 0], [0, 1]] * 3)]
    result = bounds.report(sample, 0)
    assert result["restricted"]["limit"] == "1/2"
    assert result["free"]["upper"] == "3/4"
    assert Q(result["free"]["lower"]) >= Q(3, 4) - Q(1, 65536)
    print("Directly checked small cases and limiting programs.")


if __name__ == "__main__":
    run()
