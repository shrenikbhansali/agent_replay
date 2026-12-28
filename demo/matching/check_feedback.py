"""Independently check strict top-two tails by literally drawing all U,V,k.

Only the public parser and the saved results are shared with the estimator.
Results for every model on every task use integer event counts before averaging.
"""

from collections import Counter
from fractions import Fraction
from itertools import permutations, product
from pathlib import Path
import argparse
import json
import math
import numpy as np

import ppe


def options(truth, pairs, scores):
    m = len(pairs)
    assert m == 5
    left = truth[pairs[:, 0]].astype(bool)
    assert np.array_equal(~left, truth[pairs[:, 1]])
    good, bad = np.where(left[:, None], pairs, pairs[:, ::-1]).T

    def stamp(ids):
        return sorted(Counter(zip(good, ids, strict=True)).values())

    groups = [np.flatnonzero(left == v) for v in (False, True)]
    slots = [sorted(set(permutations(bad[g]))) for g in groups]
    above = []
    old = None
    for v in product(*slots):
        alt = np.empty_like(bad)
        for idx, a in zip(groups, v, strict=True):
            alt[idx] = a
        if stamp(alt) != stamp(bad):
            continue
        assert np.array_equal(truth[alt], np.zeros(m))
        if np.array_equal(alt, bad):
            assert old is None
            old = len(above)
        # Compare the two displayed scalar values, choosing right on a tie.
        idx = np.where(
            left[:, None], np.column_stack([good, alt]), np.column_stack([alt, good])
        )
        shown = scores[idx, :13]
        left_answer = shown[:, 0, :] > shown[:, 1, :]
        above.append(left_answer == left[:, None])
    assert old is not None
    return np.array(above), old


def literal(success):
    """Indices of every old assignment, proposal and occurrence queried."""
    n, m, h = success.shape
    u, v, k = [x.ravel() for x in np.indices((n, n, m))]
    b = success[u, k]
    win = np.where(b, v[:, None], u[:, None])
    miss = np.where(b, u[:, None], v[:, None])
    keep = np.broadcast_to(u[:, None], b.shape)
    count = lambda z: np.stack([np.bincount(q, minlength=n) for q in z.T])
    freq = np.stack([count(a) for a in [keep, miss, win]])
    assert freq.shape == (3, h, n)
    assert (freq.sum(-1) == len(u)).all()
    assert (freq[1] + freq[2] == 2 * freq[0]).all()
    return freq


def convolve(distributions):
    """Exact signed lattice, with polynomial factors multiplied in reverse row order."""
    poly = np.array([1], object)
    offset = 0
    for x in distributions[::-1]:
        q = np.flatnonzero(x)
        assert len(q) > 0
        offset += int(q[0]) - 5
        if len(q) > 1:
            y = x[q[0] : q[-1] + 1]
            y = y // math.gcd(*map(int, y))
            poly = np.convolve(poly, y.astype(object))
    size = sum(poly)
    assert type(size) is int
    strict = sum(v for k, v in enumerate(poly, offset) if k > 0)
    tie = sum(v for k, v in enumerate(poly, offset) if k == 0)
    return Fraction(strict, size), Fraction(tie, size)


def check(data, record):
    outcomes = []
    current = []
    hist = [[] for _ in range(3)]
    a, b = record["leader"], record["runner"]
    for x in zip(data["y"], data["original"], data["scores"], strict=True):
        success, old = options(*x)
        z = success.sum(1)
        current.append(z[old])
        count = literal(success)
        outcomes.append(count @ z / (5 * count[0, 0].sum()))
        delta = z[:, b] - z[:, a]
        for d, cases in enumerate(hist):
            f = np.zeros(11, dtype=np.int64)
            np.add.at(f, delta + 5, count[d, a])
            cases.append(f)
    decisions = np.sum(current, 0)
    assert decisions.tolist() == record["decisions"]
    assert list(np.argsort(-decisions, kind="stable")[:2]) == [a, b]
    np.testing.assert_allclose(
        100 * np.mean(outcomes, 0), record["expected"], rtol=0, atol=1e-10
    )
    for d, key in enumerate(["uniform", "miss", "win"]):
        strict, tied = convolve(hist[d])
        target = record["tails"][key]["runner"]
        assert float(strict) == target["strict"] and float(tied) == target["tie"]
        print(record["task"], key, float(strict), float(tied), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("result", type=Path)
    a = p.parse_args()
    obj = json.loads(a.result.read_text())
    assert obj["tables"]
    for t, record in obj["tables"].items():
        data, meta = ppe.load(a.store, t)
        assert t == record["task"] and meta["models"][:13] == record["names"]
        check(data, record)
