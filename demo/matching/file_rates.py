"""Same strict-first event under independent rows and one correlated design."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import numpy as np


def encode(p):
    with localcontext() as c:
        c.prec = 21
        return str(Decimal(p.numerator) / Decimal(p.denominator))


def weights(y):
    # Three tickets per option. Assign the first 2*n in descending grade
    # order to high. Average over every permutation of tied tickets.
    n = len(y)
    levels = Counter(map(int, y))
    order = sorted(levels, reverse=True)
    p = Q(0)
    h = {}
    low_weights = {}
    for g in order:
        available = Q(levels[g], n)
        joint = min(available, Q(2, 3) - p)
        h[g] = joint / levels[g] * Q(3, 2)
        low_weights[g] = (available - joint) / levels[g] * 3
        assert h[g] * 2 + low_weights[g] == Q(3, n)
        p += joint
    assert p == Q(2, 3)
    return [[d[int(e)] for e in y] for d in (h, low_weights)]


def dist(rows, b, a, probs=None, save=False, extra=None):
    mass = 1
    low = 0
    series = np.array([1], dtype=object)
    for i, row in enumerate(rows):
        w = probs[i] if probs is not None else [Q(1, len(row))] * len(row)
        assert sum(w) == 1 and min(w) >= 0
        freq = Counter()
        gap = row[:, b] - row[:, a]
        if extra:
            j, u, v = extra
            gap = u * gap + v * (row[:, j] - row[:, b])
        for s, p in zip(gap, w, strict=True):
            if p:
                freq[int(s)] += p
        if len(freq) == 1:
            low += next(iter(freq))
            continue
        terms = [freq[x] for x in range(min(freq), max(freq) + 1)]
        d = 1
        for u in terms:
            d = d * u.denominator // gcd(d, u.denominator)
        parts = [int(u * d) for u in terms]
        assert sum(parts) == d
        series = np.convolve(series, np.array(parts, dtype=object))
        mass *= d
        low += min(freq)
    assert sum(series) == mass and min(series) >= 0
    cutoff = extra[1] if extra else 1
    win = Q(sum(series[max(0, cutoff - low) :]), mass)
    tie = Q(int(series[-low]), mass) if 0 <= -low < len(series) else Q(0)
    if not save:
        return win, tie
    mean = Q(sum((i + low) * v for i, v in enumerate(series)), mass)
    values = [round(v / mass, 16) for v in series]
    while values[-1] == 0:
        values.pop()
    while values[0] == 0:
        values.pop(0)
        low += 1
    assert abs(sum(values) - 1) < 1e-12
    return dict(first=low, pmf=values, mean=str(mean), win=encode(win), tie=encode(tie))


def work(inp):
    name, header, root = inp
    file = root / (name + ".npz")
    assert sha256(file.read_bytes()).hexdigest() == header["sha"]
    with np.load(file, allow_pickle=False) as f:
        rows = np.split(f["options"].astype(np.int64), np.cumsum(f["sizes"])[:-1])
    a, b = header["order"][:2]
    strict = Q(0)
    weak = Q(0)
    for j in range(rows[0].shape[1]):
        if j == a:
            continue
        win, tie = dist(rows, j, a)
        if j == b:
            runner = win
            draw = tie
        strict += win
        weak += win + tie
    lo = max(0, 2 * runner - strict)
    result = dict(
        runner=b,
        leader=a,
        runner_pair=encode(runner),
        tie=encode(draw),
        source=header["sha"],
        runner_first=[encode(lo), encode(runner)],
        strict_any=encode(min(1, strict)),
        weak_any=encode(min(1, weak)),
    )
    if name == "original_gpqa":
        h, low_weights = zip(*(weights(r[:, b]) for r in rows), strict=True)
        pmf = {
            k: dist(rows, b, a, v, save=True)
            for k, v in zip(["independent", "high", "low"], [None, h, low_weights])
        }
        assert Q(pmf["independent"]["mean"]) == Q(-424409, 7560)
        assert Q(pmf["independent"]["mean"]) * 3 == 2 * Q(pmf["high"]["mean"]) + Q(
            pmf["low"]["mean"]
        )
        assert encode(runner) == pmf["independent"]["win"]
        # If j ties or beats b after b beats a, all these linear combinations
        # reach u. Taking the minimum tail for each j sharpens the simple bound.
        fail = sum(
            min(
                dist(rows, b, a, extra=(j, u, v))[0]
                for u, v in [(1, 1), (2, 1), (3, 1), (4, 1), (3, 2), (5, 2)]
            )
            for j in range(13)
            if j not in (a, b)
        )
        assert lo <= runner - fail and int((runner - fail) * 10**15) == 1406194730
        result["sharper"] = encode(runner - fail)
        result["plot"] = pmf
    return name, result


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Use assertions.")
    keys = json.loads((args.root / "panels.json").read_bytes())
    items = [
        (k, entry, args.root)
        for k, entry in keys.items()
        if k.startswith(("original_", "joint_")) and "_rmb_" not in k
    ]
    assert len(items) == 10
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        result = dict(ex.map(work, items))
    for k, r in result.items():
        print(k, r["runner_first"], r["strict_any"])
    if args.save:
        if not args.check and not args.save.exists():
            with args.save.open("x") as f:
                f.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
        assert json.loads(args.save.read_bytes()) == result
