"""A six-state independent check and a literal-start sensitivity calculation.

This program does not import the implementation of the score or dynamics proofs.
It uses the public loader and a second (reversed) integer convolution.
"""

from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import lcm
from pathlib import Path
import argparse
import json
import numpy as np

from check_feedback import convolve
import ppe

STEPS = (1, 2, 3, 5, 10)
C = 5
H = 13


def enumerate_rows(data):
    """In order of the 5! occurrence permutations, with released vector first."""
    perms = list(permutations(range(C)))
    for y, pairs, s in zip(data["y"], data["original"], data["scores"], strict=True):
        left = y[pairs[:, 0]]
        assert np.array_equal(left, ~y[pairs[:, 1]])
        pos = np.where(left, pairs[:, 0], pairs[:, 1])
        neg = np.where(left, pairs[:, 1], pairs[:, 0])
        ss = tuple(left)
        keys = {}
        for ix in perms:
            if all(ss[j] == ss[i] for i, j in enumerate(ix)):
                keys[tuple(neg[list(ix)])] = None
        vectors = np.array(list(keys))
        assert np.array_equal(vectors[0], neg)
        a = np.where(left, pos, vectors)
        b = np.where(left, vectors, pos)
        choose_a = s[a, :H] > s[b, :H]
        credited = (choose_a == left[:, None]).sum(1)

        def sig(v):
            return sorted(Counter(zip(pos, v, strict=True)).values())

        retained = credited[[sig(v) == sig(neg) for v in vectors]]
        yield credited, retained


def cutoff(rows, record):
    # Compute expected change via summed old-to-proposed gains for accepted draws.
    scale = lcm(*set(len(v) ** 2 for v in rows))
    total = np.zeros((C, H, H), object)
    own = np.zeros_like(total)
    stats = np.zeros((len(rows), C, 5), dtype=int)
    offdiag = ~np.eye(H, dtype=bool)
    for i, v in enumerate(rows):
        n = len(v)
        change = v.sum(0) - n * v
        for k in range(C):
            signal = (v > k).astype(int)
            z = signal.T @ change
            loss = -np.diag(z)[:, None]
            diff = z + loss
            top = loss - z
            total[k] += diff.astype(object) * (scale // (n * n))
            own[k] += loss.astype(object) * (scale // (n * n))
            active = (loss > 0) & offdiag
            assert np.all(((diff == 0) & (top == 0)) | active | ~offdiag)
            for col, cond in enumerate(
                [active, diff < 0, top < 0, diff == 0, top == 0]
            ):
                stats[i, k, col] = np.sum(active & cond)
    d = C * scale * len(rows)
    for num, key in [(total, "gain_pp"), (own, "own_pp")]:
        np.testing.assert_allclose(
            (num * 100 / d).astype(float), record[key], atol=1e-10, rtol=0
        )
    for j, key in enumerate(
        ["active", "lower_fail", "upper_fail", "lower_equal", "upper_equal"]
    ):
        assert record[key] == stats[:, :, j].sum(0).tolist()
    for j, k, l in [
        (1, "negative_rows", "any_negative"),
        (2, "excess_rows", "any_excess"),
    ]:
        assert record[k] == (stats[:, :, j] > 0).sum(0).tolist()
        assert record[l] == int(np.sum(stats[:, :, j].sum(1) > 0))
    # Positive terms throughout imply strict sign for every common nonconstant
    # monotone policy, without a finite precision test for nonzero effects.
    lower = total[:, offdiag]
    upper = (2 * own - total)[:, offdiag]
    n = lower.size
    return dict(
        tests=n,
        scale=d,
        minimum_numerator=int(lower.min()),
        slack_numerator=int(upper.min()),
        interior=int(np.sum((lower > 0) & (upper > 0))),
        min_pp=float(Fraction(int(lower.min()) * 100, d)),
        slack_pp=float(Fraction(int(upper.min()) * 100, d)),
    )


def transitions(u, save=False):
    """u contains the number of possible triggering positions for each vector.

    Solve the chain on trigger counts and redistribute each state's mass
    uniformly within its class. Use the waiting time for a first refresh
    starting at vector zero, then verify by a full assignment transition.
    """
    n = len(u)
    assert u.dtype.kind == "i" and 0 <= min(u) <= max(u) <= C
    key = tuple(np.bincount(u, minlength=C + 1).tolist())
    w = np.arange(C + 1, dtype=object)
    T = np.diag((C - w) * n) + w[:, None] * np.array(key, object)
    mult = C * n
    assert np.all(T.sum(axis=1) == mult)
    hist = np.array(key, object)
    probs = [np.ones(n, dtype=object)]
    states = {0: (probs[0], n)}
    for t in range(1, max(STEPS) + 1):
        hist = hist @ T
        r = np.array([hist[j] // key[j] for j in u], object)
        assert np.array_equal(r * np.asarray(key)[u], hist[u])
        assert sum(r) == n * mult**t
        probs.append(r)
        if t in STEPS:
            states[t] = (r, sum(r))
    if key[0]:
        limit = np.array([int(v == 0) for v in u], object)
    else:
        limit = np.array([60 // int(v) for v in u], object)
    states["limit"] = (limit, sum(limit))
    if not save:
        return states, None
    event = int(u[0])
    direct = np.zeros(n, object)
    direct[0] = 1
    base = direct.copy()
    fixed = {0: (base, 1)}
    for t in range(1, max(STEPS) + 1):
        # Sum over all possible times of the first renewal.
        result = base * ((C - event) * n) ** t
        for j in range(1, t + 1):
            result += ((C - event) * n) ** (j - 1) * event * probs[t - j]
        direct = direct * (C - u).astype(object) * n + sum(direct * u)
        assert np.array_equal(result, direct) and sum(result) == mult**t
        if t in STEPS:
            fixed[t] = (result, sum(result))
    fixed["limit"] = (base, 1) if event == 0 else states["limit"]
    return states, fixed


def panel(data, table):
    rows = list(enumerate_rows(data))
    assert len(rows) == table["rows"]
    summary = {
        k: cutoff([z[i] for z in rows], table["cuts"][k])
        for i, k in enumerate(["free", "legal"])
    }
    assert all(z["tests"] == z["interior"] for z in summary.values())
    src = sum(p[0] for _, p in rows)
    ia, ib = np.argsort(-src, kind="stable")[:2]
    assert ia == table["leader"] and ib == table["runner"] and src[ia] > src[ib]
    scores = {k: np.zeros((H, H)) for k in table["score_pp"]}
    sums = {}
    polys = {}
    for _, p in rows:
        delta = (p[:, ib] - p[:, ia]).astype(object)
        scores["uniform"] += p.mean(0)
        for name, all_counts in [("win", p), ("miss", C - p)]:
            for j, u in enumerate(all_counts.T):
                pure, fixed = transitions(u, j == ia)
                for t, (v, den) in pure.items():
                    tag = f"{name}_{t}" if t else "uniform"
                    if t:
                        scores[tag][j] += np.asarray(v / den, float) @ p
                    if j != ia or (not t and name == "miss"):
                        continue
                    for old, (q, d) in enumerate([pure[t], fixed[t]]):
                        a = np.zeros(2 * C + 1, object)
                        for h, val in zip(q, delta, strict=True):
                            a[int(val) + C] += int(h)
                        key = (tag, old)
                        sums[key] = sums.get(key, Fraction()) + Fraction(
                            sum(delta * q), d
                        )
                        polys.setdefault(key, []).append(a)
    for k, v in scores.items():
        np.testing.assert_allclose(
            v * 100 / (C * len(rows)), table["score_pp"][k], atol=1e-9, rtol=0
        )
    checks = {}
    for key, options in polys.items():
        assert len(options) == len(rows)
        tag, old = key
        w, z = convolve(options)
        # Never report a numerical underflow as an impossibility.
        for mass in (w, z, 1 - w - z):
            assert 0 <= mass <= 1 and bool(mass) == bool(float(mass))
        assert (w > 0) == (sum(int(np.flatnonzero(a)[-1]) - C for a in options) > 0)
        mu = float(100 * sums[key] / (C * len(rows)))
        result = dict(
            runner=float(w), incumbent=float(1 - w - z), tie=float(z), runner_gap_pp=mu
        )
        if old:
            checks[tag if tag != "uniform" else "original"] = result
        else:
            assert all(table["tails"][tag][k] == v for k, v in result.items())
    return dict(bounds=summary, literal=checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("first", type=Path)
    ap.add_argument("destination", type=Path)
    opt = ap.parse_args()
    first = json.loads(opt.first.read_bytes())
    out = {}
    for t, table in first["tasks"].items():
        out[t] = panel(ppe.load(opt.cache, t)[0], table)
        print(t, out[t]["bounds"], flush=True)
    if opt.destination.exists():
        assert json.loads(opt.destination.read_bytes()) == out
    else:
        opt.destination.write_text(
            json.dumps(out, sort_keys=True, allow_nan=False) + "\n"
        )
