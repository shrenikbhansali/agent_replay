"""Independent integer certificates for the public RM-Bench assignment endpoints.

Usage: python3 check_style.py ../../results/v4/matching/external/style.json
Requires numpy and scipy. No model inference or answer texts.
"""
import json
from pathlib import Path

import numpy as np


def hungarian(table, hi):
    """Cloning each style option into equally many slots gives a square assignment."""
    from scipy.optimize import linear_sum_assignment

    n = len(table)
    assert n > 0 and n % 3 == 0
    v = np.tile(table, (1, n // 3)).astype(np.int64)
    i, j = linear_sum_assignment(-v if hi else v)
    choices = j[np.argsort(i)] % 3
    assert tuple(np.bincount(choices)) == (n // 3,) * 3
    return int(v[i, j].sum()), choices


def verify_record(top, key):
    d = top["pairs"][key]
    c = d["certificate"]
    full = 0
    lo, hi = 0, 0
    remaining = 0
    for domain, line in top["domains"].items():
        n = line["n"]
        rows = np.asarray(c["histogram"][domain], dtype=np.int64)
        assert rows.ndim == 2 and rows.shape[1] == 4 and (rows[:, 3] > 0).all()
        a = np.repeat(rows[:, :3], rows[:, 3], axis=0)
        assert (a % 2 == 0).all() and abs(a).max() <= 6
        assert len(a) == n - n % 3
        remaining += n % 3
        b = c["full_remainders"][domain]
        assert b % 2 == 0 and abs(b) <= (n % 3) * 18
        div = 18 * len(top["domains"]) * n
        v, mod = divmod(top["denominator"], div)
        assert not mod
        full += v * (b + int(a.sum()))
        lo += v * (b + 3*hungarian(a, False)[0])
        hi += v * (b + 3*hungarian(a, True)[0])
    assert remaining == top["full_remainder"]
    assert full == d["numerator"]
    limits = d["bounds"]
    assert lo == limits["lower"]["numerator"] <= full <= limits["upper"]["numerator"] == hi
    assert (lo < 0 < hi) == limits["reversible"]
    return lo, full, hi


def explicit(rows, y, result):
    """Literal loops emulate the reference scorer on each comparison."""
    from hashlib import sha256

    def digest(r):
        return sha256(("rm-style/v1/" + str(r["id"])).encode()).hexdigest()

    keep = [i for i, r in enumerate(rows) if not result["six_distinct"]
            or len(set(r["chosen"] + r["rejected"])) == 6]
    assert len(keep) == result["n"]
    scores = np.zeros((len(rows), y.shape[1], 3, 3), np.int64)
    buckets, split = [], []
    for i in keep:
        for m in range(y.shape[1]):
            for a in range(3):
                for b in range(3):
                    x = y[i, m, a] - y[i, m, 3+b]
                    value = int(x > (0.05 if result["mode"] == "near" else 0)) * 2
                    if result["mode"] == "half" and x == 0:
                        value = 1
                    scores[i, m, a, b] = value
    for domain, spec in result["domains"].items():
        s = [i for i in keep if rows[i]["domain"].startswith(domain)]
        assert len(s) == spec["n"]
        a = scores[s].mean(axis=0) / 2
        np.testing.assert_allclose(a, spec["matrix"])
        np.testing.assert_allclose(a.mean(axis=(1, 2)), spec["accuracy"]["all"])
        for name, sign in [("normal", 0), ("hard", 1), ("easy", -1)]:
            v = [a[:, i, j] for i in range(3) for j in range(3) if np.sign(j-i) == sign]
            np.testing.assert_allclose(np.mean(v, axis=0), spec["accuracy"][name])
        buckets.append(sorted(s, key=lambda i: digest(rows[i])))
        s = sorted(s, key=lambda i: (
            sum(map(len, rows[i]["chosen"] + rows[i]["rejected"])), digest(rows[i])))
        for b in np.array_split(s, 4):
            split.append(sorted(b.tolist(), key=lambda i: digest(rows[i])))
    for k, (name, report) in enumerate(result["pairs"].items()):
        u, v = (result["models"].index(s) for s in name.split("_"))
        m = scores[:, u] - scores[:, v]
        cols = np.stack([m[:, 0, a]+m[:, 1, b]+m[:, 2, c]
                         for a, b, c in ((1, 0, 2), (2, 1, 0), (0, 2, 1))], 1)
        assert np.array_equal(cols.sum(1), m.sum((1, 2)))
        weights = np.zeros(len(rows), np.int64)
        for block in buckets:
            weights[block] = result["denominator"] // (72*len(block))
        assert int(weights @ m.sum((1, 2))) == report["numerator"]
        for group_name, blocks in (("bounds", buckets), ("quartile", split)):
            for hi in (False, True):
                total = 0
                for b in blocks:
                    if not b:
                        continue
                    rem = len(b) % 3
                    eligible, fixed = b[rem:], b[:rem]
                    s = hungarian(cols[eligible], hi)[0] if eligible else 0
                    total += int(weights[b[0]])*(3*s + int(cols[fixed].sum()))
                assert total == report[group_name]["upper" if hi else "lower"]["numerator"]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    d = json.loads(a.path.read_bytes())["tables"]["main"]
    for key in d["pairs"]:
        print(key, [round(x * 100 / d["denominator"], 4) for x in verify_record(d, key)])
