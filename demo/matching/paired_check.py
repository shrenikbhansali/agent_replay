"""Check simultaneous lower limits on the lead over every rival.

Each model is scored on the same options. The reference leader is determined
by the full table of conditional grades, without looking at the chosen file.
A single check must be chosen before inspecting the file.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
from math import gcd
import json
from pathlib import Path
from binary_law import multiply, decimal
from design_check import panel, validate


def distribution(values):
    freq = Counter()
    mass = 1
    offset = 0
    for v in values:
        h = Counter(v)
        lo = min(h)
        offset += lo
        unit = gcd(*h.values())
        if lo == max(h):
            continue
        w = tuple(h.get(j, 0) // unit for j in range(lo, max(h) + 1))
        freq[w] += 1
        mass *= sum(w)
    a = multiply([(list(f), n) for f, n in freq.items()])
    assert sum(a) == mass
    return {offset + i: c for i, c in enumerate(a) if c}


def gap_laws(data):
    validate(data)
    m = len(data["names"])
    rows = data["rows"]
    avg = [
        sum(Q(sum(q[i] for q in r["scores"]), len(r["scores"])) for r in rows)
        for i in range(m)
    ]
    leader = max(range(m), key=lambda j: avg[j])
    curves = {}
    for j in range(m):
        if j == leader:
            continue
        gaps = [[s[leader] - s[j] for s in r["scores"]] for r in rows]
        h = distribution(gaps)
        assert (
            Q(sum(k * v for k, v in h.items()), sum(h.values())) == avg[leader] - avg[j]
        )
        actual = sum(g[r["chosen"]] for g, r in zip(gaps, rows, strict=True))
        assert h.get(actual, 0) > 0
        curves[data["names"][j]] = (actual, h)
    return data["names"][leader], curves


def failure(h, k):
    return Q(sum(v for x, v in h.items() if x < k), sum(h.values()))


def minimum(h, limit):
    c = 0
    den = sum(h.values())
    for gap, n in sorted(h.items()):
        if c + n > limit * den:
            return gap
        c += n
    raise ValueError("Require a tail smaller than one.")


def floor(rows, alpha):
    # Largest integer margin L with sum P(gap < L) <= alpha.
    def loss(k):
        return sum(failure(h, k) for _, h in rows)

    left = min(min(h) for _, h in rows)
    right = min(max(h) for _, h in rows) + 1
    while right - left > 1:
        k = (left + right) // 2
        if loss(k) <= alpha:
            left = k
        else:
            right = k
    assert loss(left) <= alpha < loss(right)
    actual = min(n for n, _ in rows)
    return dict(
        lead=left,
        rate_bound=decimal(loss(left)),
        next_bound=decimal(min(Q(1), loss(left + 1))),
        strict_loss_bound=decimal(min(Q(1), loss(1))),
        observed_minimum=actual,
        flag=actual < left,
    )


def equal(curves, limit):
    tests = {}
    for name, (n, h) in curves.items():
        k = minimum(h, limit)
        assert failure(h, k) <= limit < failure(h, k + 1)
        tests[name] = dict(lead=k, rate=decimal(failure(h, k)), observed=n, flag=n < k)
    return dict(
        lead=min(t["lead"] for t in tests.values()),
        flagged=[name for name, v in tests.items() if v["flag"]],
        tests=tests,
    )


def audit(spec, alpha=Q(1, 20)):
    if not 0 < alpha < 1:
        raise ValueError("Use a probability strictly between 0 and 1.")
    leader, curves = gap_laws(spec)
    return dict(
        leader=leader,
        alpha=str(alpha),
        combined=floor(list(curves.values()), alpha),
        equal=equal(curves, alpha / len(curves)),
    )


def run(work):
    root, name, entry = work
    assert sha256((root / (name + ".npz")).read_bytes()).hexdigest() == entry["sha"]
    leader, gaps = gap_laws(panel(root, name))
    assert leader == entry["names"][entry["order"][0]]
    return name, (leader, gaps, entry["denominator"])


def grid(rows):
    sums = {}
    for tol in [0, 10, 25, 50, 100]:  # basis points
        total = Q(0)
        worst = Q(0)
        flags = []
        for name, curves, den in rows:
            cut = 1 + tol * den // 10000
            tails = [failure(h, cut) for _, h in curves.values()]
            total += sum(tails)
            worst = max(worst, max(tails))
            if any(n < cut for n, _ in curves.values()):
                flags.append(name)
        sums[str(tol)] = dict(
            rate_bounds=[decimal(worst), decimal(min(1, total))], flagged=flags
        )
    return sums


def all_tables(root, alpha, jobs):
    entries = json.loads((root / "panels.json").read_bytes())
    todo = [
        (root, k, v)
        for k, v in entries.items()
        if k.startswith(("joint_", "original_")) and "_rmb_" not in k
    ]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        e = dict(ex.map(run, todo))
    total = sum(len(q) for _, q, _ in e.values())
    assert len(e) == 10 and total == 85 and 0 < alpha < 1
    items = [(k, g, d) for k, (_, g, d) in e.items()]
    out = {
        "alpha": str(alpha),
        "comparisons": total,
        "combined": floor([v for _, g, _ in items for v in g.values()], alpha),
        "grid": grid(items),
        "panels": {},
    }
    for name, (leader, g, d) in e.items():
        z = dict(
            leader=leader,
            denominator=d,
            grid=grid([(name, g, d)]),
            combined=floor(list(g.values()), alpha),
            equal=equal(g, alpha / len(g)),
            pooled=equal(g, alpha / total),
        )
        out["panels"][name] = z
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please run with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Evaluate the ten PPE examples.")
    source.add_argument(
        "--file",
        type=Path,
        help="One panel in the same JSON format as design_check.py.",
    )
    parser.add_argument("--alpha", type=Q, default=Q(1, 20))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    data = (
        all_tables(a.root, a.alpha, a.jobs)
        if a.root
        else audit(json.loads(a.file.read_bytes()), a.alpha)
    )
    if a.save:
        if not a.check and not a.save.exists():
            with a.save.open("x") as f:
                f.write(json.dumps(data, indent=1, sort_keys=True) + "\n")
        assert json.loads(a.save.read_bytes()) == data
        print("verified", a.save.name, data["combined"])
    else:
        print(json.dumps(data, indent=1))
