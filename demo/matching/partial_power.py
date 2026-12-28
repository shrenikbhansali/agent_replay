"""Compute the power of two fresh checks with a random question sample.
Input is a same-procedure answer histogram. The grade bits are ignored.
"""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from math import gcd
from pathlib import Path

from recheck_power import D, combine, power


def local(levels):
    """Derive both split probabilities from counts of original-answer repetitions."""
    q = len(levels)
    assert q in (6, 24, 120)
    cnt = Counter(levels)
    assert all(0 < k <= q and w % k == 0 for k, w in cnt.items())
    assert sum(w // k for k, w in cnt.items()) <= {6: 3, 24: 4, 120: 5}[q]
    f = sorted(cnt, reverse=True)
    left = 2 * q // 3
    take = {}
    for v in f:
        take[v] = min(left, cnt[v])
        left -= take[v]
    assert left == 0
    g = sum(levels)
    assert sum(take.values()) == 2 * q // 3
    pieces = []
    for d in (cnt, take, {x: cnt[x] - take[x] for x in cnt}):
        den = sum(d.values()) * q * q
        a = sum(c * (g - x * x) for x, c in d.items())
        b = sum(c * 2 * x * (q - x) for x, c in d.items())
        assert 0 <= a <= a + b <= den
        assert 2 * a - b == 2 * sum(c * (g - q * x) for x, c in d.items())
        pieces.append((a, b, den - a - b))
    u, h, t = pieces
    assert all(x + y == z for x, y, z in zip(h, t, u, strict=True))
    assert 2 * u[0] == u[1] and 2 * h[0] <= h[1] and 2 * t[0] >= t[1]
    return pieces


def thin(c, k, n):
    a, b, z = c
    assert 1 <= k <= n
    vals = (k * a, k * b, k * z + (n - k) * (a + b + z))
    f = gcd(*vals)
    return tuple(x // f for x in vals)


def compute(doc, budgets=None):
    assert doc["roster"][doc["target"]] == "ms24"
    rows = []
    for repeats, _, _, bins in doc["groups"]:
        levels = [v for v, _, m in bins for _ in range(m)]
        rows.extend([local(levels)] * repeats)
    n = len(rows)
    assert n == doc["expected"]["all"]["n"]
    y = {}
    for k in (32, 64, 128, 256, 512, n) if budgets is None else budgets:
        k = min(k, n)
        if str(k) in y:
            continue
        out = {}
        for index, rule in enumerate(
            ("independent", "frequency_high", "frequency_low")
        ):
            seq = [thin(row[index], k, n) for row in rows]
            out[rule] = power(seq, len(doc["roster"]))
        out["frequency"] = {
            key: combine(out["frequency_high"][key], out["frequency_low"][key])
            for key in ("single", "roster")
        }
        assert out["independent"]["single"][1] <= D // 20
        y[str(k)] = out
    return dict(n=n, units=D, budgets=y)


def selftest():
    from two_rechecks import cutoffs

    for choices in product(range(3), repeat=6):
        counts = Counter(choices)
        ranks = [counts[x] for x in choices]
        pieces = local(ranks)
        for z, indices in zip(
            pieces,
            (
                range(6),
                sorted(range(6), key=ranks.__getitem__)[2:],
                sorted(range(6), key=ranks.__getitem__)[:2],
            ),
            strict=True,
        ):
            raw = Counter()
            for i, b, c in product(indices, choices, choices):
                a = choices[i]
                raw[0 if a != b == c else 1 if len({a, b, c}) == 2 else 2] += 1
            assert z == tuple(raw[i] for i in range(3))
    for q in (6, 24, 120):
        a, b, c = local([q // 2] * q)
        for d in (a, b, c):
            assert F(d[0], sum(d)) == F(1, 4) and F(d[1], sum(d)) == F(1, 2)
    rows = [local([4] * 4 + [2] * 2)[1], local([3] * 3 + [2] * 2 + [1])[2]]
    for k in (3, 6):
        seq = [thin(x, k, 6) for x in rows * 3]
        got = power(seq, 6)["single"]
        lo, hi = cutoffs(6, 1)
        p = F(0)
        for rr in product(range(3), repeat=6):
            s = rr.count(0)
            m = s + rr.count(1)
            if s <= lo[m] or s >= hi[m]:
                w = F(1)
                for r, a in zip(rr, seq, strict=True):
                    w *= F(a[r], sum(a))
                p += w
        assert got[0] <= p * D <= got[1]
    print(
        "Verified kernels for all 729 three-option response tables and exact subsampling examples."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("histograms", nargs="*", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    selftest()
    for path in a.histograms:
        doc = json.loads(path.read_bytes())
        s = compute(doc)
        if a.out is not None:
            a.out.mkdir(parents=True, exist_ok=True)
            dst = a.out / path.name
            assert dst.resolve() != path.resolve()
            if dst.exists():
                assert s == json.loads(dst.read_bytes())
            else:
                dst.write_text(json.dumps(s, sort_keys=True, indent=2) + "\n")
        print(
            path.name,
            "expected retained questions, percent flagged, percent flagged with roster correction",
        )
        for k, values in s["budgets"].items():
            v = values["frequency"]
            print(k, *(round(50 * sum(v[j]) / D, 5) for j in ("single", "roster")))
