"""Monotone incumbent-based renewal on uniform matchings of old answers.

For the first audit use each of 5 threshold functions on every released row
and verify exact integer identities on the complete within-side support.
Second, repeatedly consult one random decision from the current row.
"""

import argparse
from fractions import Fraction
from itertools import combinations
from math import gcd, lcm
from pathlib import Path
import json
import numpy as np

import feedback as f
import rectangle as rect
import ppe

ROUND = (1, 2, 3, 5, 10)
SIDES = ("win", "miss")


def atoms(p, m):
    """L^2 times Cov(h_i(X), Z) for all cutoff/old-model/new-model triples."""
    n, h = p.shape
    flags = (p[None] >= np.arange(1, m + 1)[:, None, None]).astype(np.int64)
    sums = flags.sum(1)
    cov = n * (flags.transpose(0, 2, 1) @ p) - sums[:, :, None] * p.sum(0)
    return flags, cov


def terms(cov):
    own = np.diagonal(cov, axis1=1, axis2=2)[:, :, None]
    assert np.all(own >= 0)
    # Redrawing after high accuracy drops the incumbent by "own" in count units.
    return own - cov, own + cov


def transpose(vectors, side, p):
    """Confirm the swap proof pointwise, then on every cutoff by symmetry."""
    w = len(side)
    L, h = p.shape
    assert L == len(vectors)
    where = {v: i for i, v in enumerate(vectors)}
    assert len(where) == L
    den = lcm(*range(1, w + 1))
    flags, cov = atoms(p, w)
    grad = np.zeros_like(p)
    energy = np.zeros_like(cov)
    for label in set(side):
        group = [i for i, s in enumerate(side) if s == label]
        c = len(group)
        for i, j in combinations(group, 2):
            k = np.arange(w)
            k[i], k[j] = k[j], k[i]
            tr = np.array([where[tuple(v)] for v in np.asarray(vectors)[:, k]])
            assert np.array_equal(tr[tr], np.arange(L))
            dz = p - p[tr]
            assert np.max(abs(dz)) <= 1
            dh = flags - flags[:, tr]
            assert np.all((dh == 0) | (dh == dz[None]))
            grad += (den // c) * dz
            energy += (den // c) * (dh.transpose(0, 2, 1) @ dz)
    assert np.array_equal(L * grad, den * (L * p - p.sum(0)))
    assert np.array_equal(L * energy, 2 * den * cov)
    q, r = terms(cov)
    assert np.all(q >= 0) and np.all(r >= 0)
    return cov


def supports(data):
    """Full within-side support and subset preserving repeats, sorted identically."""
    for i, (good, bad, side, allowed) in enumerate(f.reader.prepare(data)):
        vectors = rect.uniform_attempts(bad, side)
        s = data["scores"][i, :, :13]
        x = s[np.asarray(good)]
        y = s[np.asarray(vectors)]
        free = np.where(np.array(side)[None, :, None], x > y, x >= y).sum(1)
        keep = [v in allowed for v in vectors]
        z = free[keep]
        assert np.array_equal(z, [allowed[v] for v in sorted(allowed)])
        yield vectors, side, free, z, allowed[bad]


def test_cuts(p, full=None):
    m = 5
    L, h = p.shape
    if full is None:
        _, cov = atoms(p, m)
    else:
        cov = transpose(*full, p)
    lower, upper = terms(cov)
    active = (lower + upper) > 0
    off = ~np.eye(h, dtype=bool)[None]
    report = np.stack(
        [
            ((k & off).sum((1, 2)))
            for k in (
                active,
                lower < 0,
                upper < 0,
                active & (lower == 0),
                active & (upper == 0),
                lower > 0,
                (lower > 0) & (upper > 0),
            )
        ]
    )
    dose = lower.astype(float) / (L * L * m)
    d = f.row(p, m)[1]
    assert np.max(np.abs(2 * dose.mean(0) - (d[2] - d[1]))) < 1e-10
    return dict(
        totals=report,
        any_low=np.any(lower < 0, (1, 2)),
        any_high=np.any(upper < 0, (1, 2)),
        lowest=dose.min((1, 2)),
        highest=dose.max((1, 2)),
        gain=dose,
        own=(lower + upper) / (2 * m * L**2),
    )


def cut_summary(rows):
    active, low, high, loeq, hieq, pos, inside = sum(a["totals"] for a in rows)
    assert np.array_equal(active, low + pos + loeq)
    assert np.array_equal(active, low + high + loeq + hieq + inside)
    out = dict(
        active=active.tolist(),
        lower_fail=low.tolist(),
        upper_fail=high.tolist(),
        lower_equal=loeq.tolist(),
        upper_equal=hieq.tolist(),
        interior=inside.tolist(),
        negative_rows=np.sum([a["any_low"] for a in rows], axis=0).tolist(),
        excess_rows=np.sum([a["any_high"] for a in rows], axis=0).tolist(),
        any_negative=sum(int(a["any_low"].any()) for a in rows),
        any_excess=sum(int(a["any_high"].any()) for a in rows),
        minimum_pp=(100 * np.min([a["lowest"] for a in rows], axis=0)).tolist(),
        maximum_pp=(100 * np.max([a["highest"] for a in rows], axis=0)).tolist(),
        gain_pp=(100 * np.mean([a["gain"] for a in rows], axis=0)).tolist(),
        own_pp=(100 * np.mean([a["own"] for a in rows], axis=0)).tolist(),
    )
    return out


def repeats(p, m):
    """Give integer column weights for each possible incumbent and update time."""
    L, h = p.shape
    v = p.astype(object)
    yield "uniform", np.ones((L, h), dtype=object)
    for k, event in [("win", v), ("miss", m - v)]:
        q = np.ones((L, h), dtype=object)
        rank = np.argsort(event, axis=0)
        for t in range(1, max(ROUND) + 1):
            q = L * q * (m - event) + (q * event).sum(0)
            assert np.all(q.sum(0) == L * (m * L) ** t)
            if t in ROUND:
                assert (
                    np.max(
                        np.diff(np.take_along_axis(q, rank, axis=0), axis=0), initial=0
                    )
                    <= 0
                )
                yield k + "_" + str(t), q
        b = lcm(*range(1, m + 1))
        q = np.where(
            np.any(event == 0, axis=0), 1 * (event == 0), b // np.maximum(event, 1)
        ).astype(object)
        assert np.all(q.sum(0) > 0)
        assert np.array_equal(L * q * (m - event) + (q * event).sum(0), q * (L * m))
        yield k + "_limit", q


def convolve(blocks, m):
    a = np.ones(1, dtype=object)
    offset = 0
    target = Fraction()
    steps = 1
    for values, w in blocks:
        u = [(int(v), int(j)) for v, j in zip(values, w, strict=True) if j]
        assert u and min(j for _, j in u) > 0
        lo = min(v for v, _ in u)
        hi = max(v for v, _ in u)
        mass = [0] * (hi + 1 - lo)
        for v, j in u:
            mass[v - lo] += j
        target += Fraction(sum(v * j for v, j in u), sum(mass))
        offset += lo
        g = gcd(*mass)
        if lo != hi:
            a = np.convolve(a, np.asarray([v // g for v in mass], object))
            steps *= sum(mass) // g
    total = sum(a)
    assert type(total) is int and total == steps
    assert Fraction(sum(i * j for i, j in enumerate(a, offset)), total) == target
    less = sum(v for i, v in enumerate(a, offset) if i < 0)
    tie = a[-offset] if 0 <= -offset < len(a) else 0
    more = total - less - tie
    return dict(
        incumbent=less / total,
        tie=tie / total,
        runner=more / total,
        runner_gap_pp=float(100 * target / (m * len(blocks))),
        support=[offset, offset + len(a) - 1],
    )


def shift(scores):
    """All ordered comparisons, incumbent accuracy is at (i,i)."""
    out = {}
    for k in (*map(str, ROUND), "limit"):
        a, b = (scores[x + "_" + k] for x in SIDES)
        x = a - np.diag(a)[:, None]
        y = b - np.diag(b)[:, None]
        delta = x - y
        m = ~np.eye(len(x), dtype=bool)
        strict = ((x > 1e-8) & (y < -1e-8)) | ((x < -1e-8) & (y > 1e-8))
        out[k] = dict(
            positive=int((delta > 1e-8).sum()),
            negative=int((delta < -1e-8).sum()),
            reversed=int(strict.sum()),
            clear=int((strict & (abs(x) > 0.1) & (abs(y) > 0.1)).sum()),
            average=float(delta[m].mean()),
            minimum=float(delta[m].min()),
            maximum=float(delta[m].max()),
            own=float(np.diag(b - a).mean()),
        )
    return out


def summarize(scores):
    return dict(
        score_pp={k: v.tolist() for k, v in scores.items()}, contrasts=shift(scores)
    )


def panel(data, meta):
    cut = {"legal": [], "free": []}
    rows = []
    src = np.zeros(13, np.int64)
    for vectors, side, p, z, release in supports(data):
        free = test_cuts(p, (vectors, side))
        legal = free if len(z) == len(p) else test_cuts(z)
        cut["free"].append(free)
        cut["legal"].append(legal)
        rows.append(z)
        src += release
    a, b = map(int, np.argsort(-src, kind="stable")[:2])
    assert src[a] > src[b]
    scores = {}
    bins = {}
    for p in rows:
        simple = f.row(p, 5)[0]
        for key, q in repeats(p, 5):
            # Weighted polynomial totals are exact. Round only for side summaries.
            x = (q.T @ p.astype(object)) / (q.sum(0)[:, None] * 5)
            score = x.astype(float)
            if key in ("uniform", "miss_1", "win_1"):
                idx = ("uniform", "miss_1", "win_1").index(key)
                assert np.max(abs(score - simple[idx])) < 1e-11
            scores.setdefault(key, []).append(score)
            bins.setdefault(key, []).append((p[:, b] - p[:, a], q[:, a]))
    totals = {k: 100 * np.mean(v, axis=0) for k, v in scores.items()}
    tails = {}
    for k, v in bins.items():
        tails[k] = convolve(v, 5)
        assert (
            abs(tails[k]["runner_gap_pp"] - (totals[k][a, b] - totals[k][a, a])) < 1e-8
        )
    return dict(
        **summarize(totals),
        rows=len(rows),
        leader=a,
        runner=b,
        names=meta["models"][:13],
        cuts={k: cut_summary(v) for k, v in cut.items()},
        tails=tails,
    )


def aggregate(tables):
    one = next(iter(tables.values()))
    for r in tables.values():
        assert r["names"] == one["names"]
    scores = {
        k: np.mean([a["score_pp"][k] for a in tables.values()], axis=0)
        for k in one["score_pp"]
    }
    return summarize(scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--task", choices=["all", *ppe.TASKS], default="all")
    args = ap.parse_args()
    tasks = ppe.TASKS if args.task == "all" else [args.task]
    table = {}
    for t in tasks:
        table[t] = panel(*ppe.load(args.cache, t))
        print(t, table[t]["contrasts"]["1"], flush=True)
    out = dict(tasks=table, mean=aggregate(table))
    if args.destination.exists():
        assert json.loads(args.destination.read_text()) == out
    else:
        args.destination.write_text(
            json.dumps(out, sort_keys=True, allow_nan=False) + "\n"
        )
