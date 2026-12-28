"""One prior success bit changes an otherwise uniform evaluation.

This file reproduces the finite-panel claim using only public files and NumPy.
No individual responses, bit histories or assignment vectors are exported.
"""

import argparse
from fractions import Fraction
import hashlib
from itertools import permutations
from pathlib import Path
import json
import math
import numpy as np
import audit_gpqa as reader
import ppe

DESIGNS = ("uniform", "miss", "win")


def weights(points, m):
    """Integer mass of each chosen option, conditional on the historical model.

    There are L possible old assignments and L possible fresh proposals.
    The integer counts account for all m possible units of the test bit.
    """
    n, h = points.shape
    assert points.dtype.kind in "iu" and 0 <= points.min() <= points.max() <= m
    assert 0 < n <= 120 and 0 < m <= 20
    z = points.astype(np.int64)
    keep = z.sum(0)[None, :]
    uniform = np.full((n, h), n * m, np.int64)
    # wins rule keeps old failures and reassigns the row on old successes
    win = (m - z) * n + keep
    miss = z * n + (n * m - keep)
    mass = np.stack([uniform, miss, win])
    assert (mass >= 0).all() and (mass.sum(1) == n * n * m).all()
    assert np.array_equal(win + miss, 2 * uniform)
    return mass


def row(points, m):
    z = np.asarray(points, dtype=np.int64)
    l = len(z)
    counts = weights(z, m)
    p = z / m
    # direct calculation -- the i-th row of score uses model i for the bit
    score = np.einsum("dui,uj->dij", counts, z, dtype=np.int64) / (m * m * l * l)
    gap = score - np.diagonal(score, axis1=1, axis2=2)[:, :, None]
    cov = (p - p.mean(0)).T @ (p - p.mean(0)) / l
    projected = 2 * (np.diag(cov)[:, None] - cov)
    pair_variance = np.diag(cov)[:, None] + np.diag(cov)[None, :] - 2 * cov
    assert np.max(abs(2 * gap[0] - gap[1] - gap[2])) < 1e-12
    assert np.max(abs(gap[2] - gap[1] - projected)) < 1e-12
    assert np.max(abs(projected + projected.T - 2 * pair_variance)) < 1e-12
    # Test the single-row switch by averaging the old score twice and
    # subtracting the mean of every resampled row in the win branch.
    assert np.max(abs(score[0] - p.mean(0))) < 1e-12
    return score, gap, pair_variance


def tail(options, m, a, b, law):
    """Exact total credit difference (historical minus rival). Includes repeats."""
    counts = [1]
    scale = 1
    lo = 0
    for points in options:
        mass = weights(points, m)[DESIGNS.index(law), :, a]
        diffs = (points[:, a] - points[:, b]).astype(int)
        left = int(diffs.min())
        freq = np.zeros(int(diffs.max()) - left + 1, dtype=np.int64)
        np.add.at(freq, diffs - left, mass)
        assert int(freq.sum()) == len(points) ** 2 * m
        lo += left
        divisor = math.gcd(*freq.tolist())
        freq = (freq // divisor).tolist()
        if len(freq) == 1:
            continue
        nxt = [0] * (len(freq) + len(counts) - 1)
        for j, number in enumerate(freq):
            if number:
                for i, k in enumerate(counts):
                    nxt[i + j] += k * number
        counts = nxt
        scale *= sum(freq)
    assert sum(counts) == scale
    strict = Fraction(sum(counts[: max(0, -lo)]), scale)
    tied = Fraction(counts[-lo], scale) if 0 <= -lo < len(counts) else Fraction(0)
    mean = Fraction(
        sum((i + lo) * v for i, v in enumerate(counts)), scale * m * len(options)
    )
    return strict, tied, mean


def probability(options, m, a, b, law, delta):
    strict, tie, expect = tail(options, m, a, b, law)
    assert abs(float(expect) + delta[a, b]) < 2.0e-12
    return strict, tie


def summary(gaps, released):
    h = len(released)
    active = [(i, j) for i, j in permutations(range(h), 2)]
    cells = []
    for i, j in active:
        uniform, miss, win = gaps[:, i, j]
        cells.append(
            dict(
                old=i,
                later=j,
                release_pp=float(100 * (released[j] - released[i])),
                uniform_pp=float(100 * uniform),
                miss_pp=float(100 * miss),
                win_pp=float(100 * win),
                contrast_pp=float(100 * (win - miss)),
                strict=bool(max(miss, win) > 1e-11 and min(miss, win) < -1e-11),
            )
        )
    shifts = np.array([x["contrast_pp"] for x in cells])
    return dict(
        ordered=cells,
        total=len(cells),
        positive=int((shifts > 1e-9).sum()),
        negative=int((shifts < -1e-9).sum()),
        reversed=sum(p["strict"] for p in cells),
        median=float(np.median(shifts)),
        smallest=float(shifts.min()),
        largest=float(shifts.max()),
        average=float(shifts.mean()),
    )


def compute(t, triples, m, names, tails):
    mats = [p for p, i in triples]
    assert all(len(p) > i >= 0 and p.shape[1] == len(names) for p, i in triples)
    n = len(triples)
    src = sum(p[i] for p, i in triples)
    released = src.astype(float) / (n * m)
    order = np.argsort(-src, kind="stable")
    a, b = [int(i) for i in order[:2]]
    results = [row(v, m) for v in mats]
    scores, gaps, mean_var = [np.mean(v, axis=0) for v in zip(*results, strict=True)]
    effect = gaps[2] - gaps[1]
    assert np.max(abs((effect + effect.T) / 2 - mean_var)) < 1.0e-10
    assert (
        np.max(abs(gaps - (scores - np.diagonal(scores, axis1=1, axis2=2)[:, :, None])))
        < 1e-10
    )
    summary0 = summary(gaps, released)
    test = dict(
        task=t,
        n=n,
        m=m,
        names=list(names),
        leader=a,
        runner=b,
        decisions=src.tolist(),
        choices=sum(len(v) for v in mats),
        uniform_benchmark_sd=(np.sqrt(np.maximum(mean_var, 0) / n) * 100).tolist(),
        expected=(scores * 100).tolist(),
        **summary0,
    )
    if tails:
        assert src[a] > src[b]
        oracle = {}
        for i, law in enumerate(DESIGNS):
            probs = {}
            top = Fraction(0)
            upper = Fraction(0)
            for j in range(len(names)):
                if j == a:
                    continue
                pr, pt = probability(mats, m, a, j, law, gaps[i])
                top = max(top, pr)
                upper += pr
                probs[str(j)] = dict(
                    strict=float(pr), tie=float(pt), lead_pp=float(-100 * gaps[i, a, j])
                )
            # Digits round outward. All strict-event calculations are rational.
            scale = 10**13
            oracle[law] = dict(
                rivals=probs,
                runner=probs[str(b)],
                any_lower=math.floor(top * scale) / scale,
                any_upper=math.ceil(min(upper, 1) * scale) / scale,
            )
        test["tails"] = oracle
    return test


def aggregate(tables):
    assert set(tables) == set(ppe.TASKS)
    names = tables[ppe.TASKS[0]]["names"]
    assert all(x["names"] == names for x in tables.values())
    src = np.mean(
        [np.array(x["decisions"]) / (x["n"] * x["m"]) for x in tables.values()], axis=0
    )
    scores = np.mean([np.array(x["expected"]) for x in tables.values()], axis=0) / 100
    gaps = scores - np.diagonal(scores, axis1=1, axis2=2)[:, :, None]
    result = summary(gaps, src)
    # Equal task weights, independent rows. Never use a pooled 2,555-row variance.
    for cell in result["ordered"]:
        i = cell["old"]
        j = cell["later"]
        predicted = np.mean(
            [
                x["n"] * x["uniform_benchmark_sd"][i][j] ** 2 / 100
                for x in tables.values()
            ]
        )
        actual = (gaps[2] - gaps[1]) * 100
        assert abs(predicted - 0.5 * (actual[i, j] + actual[j, i])) < 1.0e-10
    return dict(names=names, **result)


def scalar(data):
    rows = reader.prepare(data)
    return [
        (
            np.array([values[k] for k in sorted(values)], np.int64),
            sorted(values).index(old),
        )
        for _, old, _, values in rows
    ]


def inputs():
    return {
        name: hashlib.sha256(Path(fn).read_bytes()).hexdigest()
        for name, fn in (
            ("audit_gpqa", reader.__file__),
            ("feedback", __file__),
            ("ppe", ppe.__file__),
        )
    }


def public(root, tasks, download=False):
    ppe.cache(root, tasks, download=download)
    output = {}
    for t in tasks:
        d, meta = ppe.load(root, t)
        names = meta["models"][:13]
        result = compute(t, scalar(d), 5, names, True)
        print(
            t,
            names[result["leader"]],
            names[result["runner"]],
            result["reversed"],
            flush=True,
        )
        for mode, law in result["tails"].items():
            print(mode, law["runner"], law["any_lower"], law["any_upper"], flush=True)
        output[t] = result
    return dict(
        inputs=inputs(),
        tables=output,
        mean=aggregate(output) if set(tasks) == set(ppe.TASKS) else None,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable the verification checks. Do not run with -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("--task", choices=[*ppe.TASKS, "all"], default="gpqa")
    p.add_argument("--download", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    data = public(a.store, ppe.TASKS if a.task == "all" else [a.task], a.download)
    if a.save:
        with a.save.open("x") as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
