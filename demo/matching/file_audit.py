"""Tail bands for model totals under independent uniform row draws."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import gcd
import json
from pathlib import Path

from coin_scope import table
import single_switch as coin


def law(values, weights=None):
    """Unnormalized distribution of a sum of independent scores."""
    if weights is None:
        weights = [[1] * len(v) for v in values]
    dist = {0: 1}
    for row, counts in zip(values, weights, strict=True):
        steps = Counter()
        for score, n in zip(row, counts, strict=True):
            assert type(n) is int and n >= 0
            if n:
                steps[int(score)] += n
        g = gcd(*steps.values())
        assert g > 0
        if set(steps) == {0}:
            continue
        tab = {}
        for score, n in steps.items():
            for k, h in dist.items():
                tab[score + k] = tab.get(score + k, 0) + h * (n // g)
        dist = tab
    return dist


def prob(h, a):
    return Q(sum(k for n, k in h.items() if a(n)), sum(h.values()))


def cutoffs(h, m):
    """First and last attainable scores with both tails strictly above 0.05/(2m)."""
    assert m > 0
    cap = Q(1, 40 * m)
    den = sum(h.values())
    kept = []
    c = 0
    for s, k in sorted(h.items()):
        if min(c + k, den - c) * 40 * m > den:
            kept.append(s)
        c += k
    lo, hi = min(kept), max(kept)
    low = prob(h, lambda n: n < lo)
    top = prob(h, lambda n: n > hi)
    assert max(low, top) <= cap
    assert prob(h, lambda n: n <= lo) > cap and prob(h, lambda n: n >= hi) > cap
    return lo, hi, low, top


def decimal(r):
    with localcontext() as c:
        c.prec = 26
        return str(Decimal(r.numerator) / Decimal(r.denominator))


def bands(h, m, actual):
    lo, hi, low, high = cutoffs(h, m)
    assert actual in h
    return dict(
        lo=lo,
        hi=hi,
        lower=coin.interval(low),
        upper=coin.interval(high),
        observed=int(actual),
        flagged=bool(not lo <= actual <= hi),
    ), low + high


def audit(job):
    key, root = job
    rows, meta = table(root, key)
    original = key
    if key in ("repeat_gpqa", "instruction_gpqa"):
        original = "joint_gpqa"
    source, before = table(root, original)
    assert before["names"] == meta["names"] and all(
        a.shape == b.shape for a, b in zip(source, rows, strict=True)
    )
    b = before["order"][1]
    m = len(meta["names"])
    high, low = zip(*(coin.split(v[:, b], coin.PRIMARY) for v in source), strict=True)
    rates = {}
    source_scores = [x[:, b] for x in rows]
    upper, lower = law(source_scores, high), law(source_scores, low)
    bases = [law([x[:, j] for x in rows]) for j in range(m)]
    for label, n in [("panel", m), ("all", 95)]:
        cells = []
        total = Q(0)
        for j, h in enumerate(bases):
            row, alpha = bands(h, n, meta["reference"][j])
            cells.append(row)
            total += alpha
        assert total <= Q(m, 20 * n)
        lo, hi = cells[b]["lo"], cells[b]["hi"]
        flags = []
        for h in (upper, lower):
            flags.append(prob(h, lambda s: s < lo or s > hi))
        uncond = coin.PRIMARY * flags[0] + (1 - coin.PRIMARY) * flags[1]
        rates[label] = dict(
            cells=cells,
            alpha=coin.interval(total),
            flag=coin.interval(uncond),
            evade_at_most=coin.interval(1 - uncond),
            high=coin.interval(flags[0]),
            low=coin.interval(flags[1]),
            actual=sum(z["flagged"] for z in cells),
        )
    print(key, b, decimal(total), rates["panel"]["flag"], flush=True)
    return dict(
        key=key,
        target=b,
        denominator=meta["denominator"],
        scale=coin.SCALE,
        rates=rates,
    )


def branch(g, b, weights, margin=1):
    loss = {}
    actual = {}
    for j in range(g[0].shape[1]):
        if j == b:
            continue
        h = law([v[:, b] - v[:, j] for v in g], weights)
        f = prob(h, lambda s: s < margin)
        loss[str(j)] = decimal(f)
        actual[j] = f
    lo = max(Q(0), 1 - sum(actual.values()))
    hi = 1 - max(actual.values())
    return (
        dict(
            failure=loss,
            largest=max(actual, key=actual.get),
            all=coin.interval(lo, hi),
            width=decimal(hi - lo),
        ),
        lo,
        hi,
    )


def gpqa(root):
    g, meta = table(root, "original_gpqa")
    a, b = meta["order"][:2]
    p = coin.PRIMARY
    h, l = zip(*(coin.split(v[:, b], p) for v in g), strict=True)
    one, m, n = branch(g, b, h)
    two, u, w = branch(g, b, l)
    ans = coin.interval(p * m + (1 - p) * u, p * n + (1 - p) * w)
    assert ans == [650057000017338, 650057000017428]
    return dict(high=one, low=two, all=ans, scale=coin.SCALE)


def rival_upper(job):
    root, j = job
    g, meta = table(root, "original_gpqa")
    a, b = meta["order"][:2]
    plus = [v[:, b] - v[:, a] for v in g]
    neg = [v[:, j] - v[:, b] for v in g]
    # On a spoiled win B>A, C>=B, every one of these sums exceeds its cutoff.
    results = {}
    for u, v in [(1, 1), (2, 1), (3, 1), (4, 1), (3, 2), (5, 2)]:
        h = law([u * x + v * y for x, y in zip(plus, neg, strict=True)])
        results[f"{u}_{v}"] = prob(h, lambda s: s >= u)
    return j, min(results.values()), {k: decimal(r) for k, r in results.items()}


def run(root, jobs):
    panels = [
        family + "_" + task
        for family in ["original", "joint"]
        for task in ("gpqa", "ifeval", "math", "mmlu_pro", "mbpp_plus")
    ]
    g, meta = table(root, "original_gpqa")
    a, b = meta["order"][:2]
    assert (a, b) == (1, 10)
    h = law([v[:, b] - v[:, a] for v in g])
    direct = prob(h, lambda s: s >= 1)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        tasks = panels + ["repeat_gpqa", "instruction_gpqa"]
        results = {x["key"]: x for x in ex.map(audit, [(k, root) for k in tasks])}
        lim = list(
            ex.map(rival_upper, [(root, j) for j in range(13) if j not in (a, b)])
        )
    lower = max(Q(0), direct - sum(t for _, t, _ in lim))
    detail = dict(
        rivals={str(j): vals for j, _, vals in lim},
        pair=decimal(direct),
        strict_first=coin.interval(lower, direct),
        scale=coin.SCALE,
    )
    return dict(panels=results, branches=gpqa(root), independent=detail)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Keep assertions enabled.")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=coin.ROOT)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    value = run(a.root, a.jobs)
    if a.save:
        if not a.save.exists():
            a.save.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")
        assert value == json.loads(a.save.read_bytes())
    print(value["branches"], value["independent"]["strict_first"])
