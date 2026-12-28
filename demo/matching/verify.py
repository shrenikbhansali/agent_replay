"""Independently recover the finite populations, all ranges and exact top-two odds.

Use all 120 unordered reindexings of the five losing occurrences before filtering.
Generate integer path counts by a dynamic program and sum products of integers
over admissible final scores. No use of match.py, bounds.py or run.py.
"""

import argparse
from fractions import Fraction
from itertools import permutations
from math import gcd, isclose
from pathlib import Path
import json

import numpy as np

import ppe


def records(x):
    y = x["y"]
    score = x["scores"]
    k = len(y)
    r = np.arange(k)[:, None]
    pair = x["original"]
    head = pair[:, :, 0]
    tail = pair[:, :, 1]
    side = y[r, head]
    a, b = np.where(side, head, tail), np.where(side, tail, head)
    perm = np.array(list(permutations(range(5))), int)
    variants = b[:, perm]
    agree = (side[:, perm] == side[:, None, :]).all(-1)
    h = a[:, :, None] == a[:, None, :]
    c = variants[:, :, :, None] == variants[:, :, None, :]
    freq = np.sort((h[:, None, :, :] & c).sum(-1), axis=-1)
    assert np.array_equal(variants[:, 0], b)
    eligible = agree & (freq == freq[:, 0:1, :]).all(-1)
    # Remove every duplicate across five assigned original slot numbers.
    code = (variants @ (32 ** np.arange(5))) + (r * 32**5)
    ids, keep = np.unique(code[eligible], return_index=True)
    locations, indices = np.nonzero(eligible)
    rows = locations[keep]
    wrong = variants[rows, indices[keep]]
    assert np.array_equal(ids // 32**5, rows)
    first = np.where(side[rows], a[rows], wrong)
    second = np.where(side[rows], wrong, a[rows])
    now = score[rows[:, None], first] - score[rows[:, None], second]
    win = ((now > 0) == side[rows, :, None]).sum(1, dtype=np.int16)
    orig = (b[rows] == wrong).all(1)
    assert np.array_equal(rows[orig], np.arange(k))
    starts, counts = np.unique(rows, return_counts=True)
    assert np.array_equal(starts, np.arange(k))
    return win, win[orig], rows, counts


def integer_counts(d, rows, n):
    """Construct a generating polynomial using nonnegative integer coefficients."""
    h = np.bincount(rows * 11 + d + 5, minlength=len(n) * 11).reshape(-1, 11)
    assert np.array_equal(h.sum(1), n)
    hist = [1]
    origin = 0
    for tab in h:
        nz = np.flatnonzero(tab)
        origin += int(nz[0]) - 5
        if len(nz) == 1:
            continue
        g = gcd(*(int(tab[j]) for j in nz))
        new = [0] * (len(hist) + int(nz[-1] - nz[0]))
        for i in nz:
            q = int(i - nz[0])
            m = int(tab[i]) // g
            for t, x in enumerate(hist):
                new[t + q] += m * x
        hist = new
    return origin, hist


def exact(same, different=(0, [1]), left=1, right=1):
    """Cross two independent count distributions at exact integer weights."""
    u, p = same
    v, q = different
    pl = eq = gt = 0
    for i, pi in enumerate(p):
        for j, qj in enumerate(q):
            s = left * (u + i) + right * (v + j)
            if s < 0:
                pl += pi * qj
            elif s > 0:
                gt += pi * qj
            else:
                eq += pi * qj
    allcases = sum(p) * sum(q)
    assert pl + eq + gt == allcases
    return {
        k: float(Fraction(val, allcases))
        for k, val in (("loss", pl), ("tie", eq), ("win", gt))
    }


def verify(root, report):
    names = report["models"]
    a, b = np.triu_indices(len(names) - 1, 1)
    table = {}
    totals = []
    for t in ppe.TASKS:
        x, m = ppe.load(root, t)
        q = report["panels"][t]
        W, B, rows, n = records(x)
        assert names == m["models"] and q["rows"] == len(n)
        c = np.cumsum(n) - n
        assert len(rows) == report["data"][t]["pairings"]
        assert (n > 1).sum() == report["data"][t]["flexible"]
        base = W[:, a] - W[:, b]
        sums = np.add.reduceat(base, c, axis=0)
        avg = (sums / n[:, None]).mean(0)
        lo = np.minimum.reduceat(base, c, axis=0).mean(0)
        hi = np.maximum.reduceat(base, c, axis=0).mean(0)
        released = (B[:, a] - B[:, b]).mean(0)
        totals.append(20.0 * np.stack([released, avg, lo, hi], axis=0))
        table[t] = W, rows, n
    totals.append(np.mean(totals, axis=0))
    pairs = list(zip(a, b))
    for t, metrics in zip((*ppe.TASKS, "macro"), totals, strict=True):
        q = report["panels"][t]
        assert len(q["pairs"]) == len(pairs)
        for item in q["pairs"]:
            i, j = item["a"], item["b"]
            z = metrics[:, pairs.index(tuple(sorted([i, j])))]
            if i > j:
                z = -z[[0, 1, 3, 2]]
            np.testing.assert_allclose(
                z,
                [item[k] for k in ("released", "expectation", "lo", "hi")],
                rtol=0,
                atol=1.0e-10,
            )
        lead = q["pairs"][0]

        def dist(tasks):
            data = [table[j] for j in tasks]
            ids = np.concatenate([x[0] for x in data])
            counts = np.concatenate([x[2] for x in data])
            rows = np.repeat(np.arange(len(counts)), counts)
            return integer_counts(ids[:, lead["a"]] - ids[:, lead["b"]], rows, counts)

        if t == "macro":
            prob = exact(
                dist([j for j in ppe.TASKS if j != "mbpp_plus"]),
                dist(["mbpp_plus"]),
                507,
                512,
            )
        else:
            prob = exact(dist([t]))
        for k, val in prob.items():
            assert isclose(lead[k], val, rel_tol=1.0e-11, abs_tol=0), (
                t,
                k,
                lead[k],
                val,
            )
        print(
            t,
            len(pairs),
            "ranges verified. P(runner beats leader) =",
            format(prob["loss"], ".10g"),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("result", type=Path)
    arg = parser.parse_args()
    assert __debug__
    verify(arg.cache, json.loads(arg.result.read_bytes()))
