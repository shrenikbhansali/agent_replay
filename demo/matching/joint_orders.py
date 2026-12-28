"""Simultaneous winners when a judge reads both answers and sees both orders."""

from collections import Counter
from itertools import permutations
from math import lcm
import numpy as np

import champion as ch
import check_champion as cc
import match


def cells(credits):
    assert credits.ndim == 5 and credits.shape[1:4] == (5, 5, 2)
    assert np.isin(credits, [0, 0.5, 1]).all()
    return np.rint(2 * credits.sum(3)).astype(np.int64)


def pack(source, graded):
    """Legal alternatives using canonical slot matching, plus a separate occurrence enumeration."""
    y, pairs = source["y"], source["original"]
    masks = match.support(y, pairs)
    raw = cells(graded)
    out = []
    for z, (c, w, side, options, table) in enumerate(
        zip(
            masks["correct"],
            masks["wrong"],
            masks["left"],
            masks["main"],
            raw,
            strict=True,
        )
    ):
        idx = np.array(options)
        best = np.argmax(idx[:, :, None] == w[None, None, :], axis=2)
        assert np.array_equal(w[best], idx)
        chosen = table[np.arange(5), best].sum(1)
        edits = (idx != w).sum(1)
        assert (edits == 0).sum() == 1
        # Start again at the raw pairs and enumerate all 5! permutations.
        a, b = pairs[z].T
        left = y[z, a]
        good = np.where(left, a, b).tolist()
        bad = np.where(left, b, a).tolist()
        assert good == c.tolist() and bad == w.tolist() and np.array_equal(side, left)
        def freq(r):
            return sorted(Counter(zip(good, r, strict=True)).values())
        required = freq(bad)
        scores = {}
        for perm in permutations(range(5)):
            if any(left[i] != left[j] for i, j in enumerate(perm)):
                continue
            key = tuple(bad[k] for k in perm)
            if freq(key) != required:
                continue
            value = sum(graded[z, i, j].sum(0) * 2 for i, j in enumerate(perm))
            assert np.array_equal(value, scores.setdefault(key, value))
        keys = sorted(scores)
        assert np.array_equal(np.array(keys), idx)
        assert np.array_equal(np.stack([scores[key] for key in keys]), chosen)
        out.append((chosen, keys.index(tuple(bad)), edits))
    return out


def merge(parts):
    common = lcm(*[len(p) for p in parts])
    rows = [(p * (common // len(part)), j, c) for part in parts for p, j, c in part]
    counts = [len(p) for p, _, _ in rows]
    start = np.cumsum([0] + counts[:-1])
    slots = np.concatenate([e for _, _, e in rows])
    den = 4 * 5 * common * len(parts)
    sol = dict(
        start=start,
        p=np.concatenate([p for p, _, _ in rows]),
        slots=slots,
        c=(slots > 0).astype(np.int64),
        rows=np.repeat(np.arange(len(rows)), counts),
        original=start + np.array([o for _, o, _ in rows]),
        den=den,
    )
    assert np.array_equal(np.flatnonzero(slots == 0), sol["original"])
    return rows, sol


def frozen(records, archive, rows, b):
    report = {}
    original = ch.record(b, b["original"])
    required = {
        f"best_{j}": test["best"]
        for j, test in enumerate(records["targets"])
        if test["status"] == "winner"
    }
    required["covariance"] = records["covariance"]
    for key, old in required.items():
        pos = archive[key]
        assert ch.digest(pos) == old["fingerprint"]
        record = ch.record(b, b["start"] + pos)
        assert cc.details(rows, pos, original["points"], b["den"]) == record
        report[key] = record
    return report


def summary(names, parts, prior=None):
    rows, b = merge(parts)
    out, private = ch.solve(names, b)
    verified = cc.verify(rows, names, b["den"], out, private)
    if prior:
        out["held"] = frozen(*prior, rows, b)
    # A row average under uniform legal matching, conditional on side counts
    # and multiplicity. Different weighting from the score on the full square.
    out["uniform"] = (100 * sum(t.mean(0) for t, _, _ in rows) / b["den"]).tolist()
    out["verified"] = verified
    return out, private
