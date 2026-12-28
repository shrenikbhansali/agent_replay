"""Score-aware dependence within prompts, independence across prompts.

Compute exact finite upper bounds without tail sampling or floating-point
optimization. The extremal coupling for a stop-loss transform can differ from
the one maximizing the probability of a positive surplus.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from functools import reduce
from pathlib import Path

import json
import numpy as np

import audit_gpqa
import dependence as d
import ppe
from row_draws import odds


def stop_loss(z, k):
    """Bound P(S >= k) from E[(S-t)+] <= E[(Z-t)+] at all t.

    Z is an integer sum. Piecewise linear numerators give fractional linear
    ratios between consecutive integer thresholds, with no interior optimum.
    """
    q = d.mass(z)
    best = Q(1)
    cutoff = None
    count = total = 0
    for t, n in sorted(z.items(), reverse=True):
        if t < k:
            r = Q(total - t * count, (k - t) * q)
            if r < best:
                best, cutoff = r, t
        count += n
        total += t * n
    if max(z) < k:
        assert best == 0
    if cutoff is not None:
        assert best == Q(
            sum(max(0, x - cutoff) * n for x, n in z.items()), (k - cutoff) * q
        )
    assert best >= d.chance(z, k)
    return best, cutoff


def variance(z):
    return Q(sum(n * x * x for x, n in z.items()), d.mass(z)) - d.expectation(z) ** 2


def cantelli(mu, var, k):
    assert var >= 0
    if mu >= k:
        return Q(1)
    return var / (var + (k - mu) ** 2)


def coordination(mu, var, k, p):
    """Necessary block size from Var(total) <= b sum Var, not sufficient."""
    assert mu < k and var > 0 and 0 <= p < 1
    # To exceed 1/2 require b > (k-mu)^2/var. For probability >= p allow equality.
    threshold = (k - mu) ** 2 / var
    sharp = p * threshold / (1 - p)
    return dict(majority=1 + int(threshold), at_bound=max(1, -(-sharp // 1)))


def distributions(values, labels):
    blocks = {}
    for x, key in zip(values, labels, strict=True):
        blocks.setdefault(key, []).append(sorted(x))
    # Within each group align the order statistics. Across groups convolve.
    pieces = [d.shared(group) for group in blocks.values()]
    aligned = reduce(d.merge, pieces, {0: 1})
    global_alignment = d.shared([sorted(x) for x in values])
    pool = sum(variance(Counter(x)) for x in values)
    cap = sum(map(variance, pieces))
    assert cap == variance(aligned)
    assert d.expectation(aligned) == d.expectation(global_alignment)
    assert pool <= cap <= variance(global_alignment)
    return aligned, global_alignment, pool, cap


def one(dists, k):
    z, y, pool, cap = dists
    mu = d.expectation(z)
    bound, cutoff = stop_loss(z, k)
    top, _ = stop_loss(y, k)
    lower = d.chance(z, k)
    cv = cantelli(mu, cap, k)
    assert lower <= bound <= top and mu < k
    return dict(
        margin=k,
        aligned=odds(lower),
        stop=odds(bound),
        threshold=cutoff,
        variance=odds(cv),
        global_upper=str(top),
        necessary_rows=coordination(mu, pool, k, top),
        necessary_prompts=coordination(mu, cap, k, top),
    )


def study(root, t):
    data, meta = ppe.load(root, t)
    labels = data["groups"].tolist()
    tables = audit_gpqa.prepare(data)
    scores = sum(v[o] for _, o, _, v in tables)
    order = np.argsort(-scores, kind="stable")
    a, b = map(int, order[:2])
    assert scores[a] > scores[b] > scores[order[2]]
    assert np.isfinite(data["scores"][:, :, :13]).all()
    scheduled = [np.stack(list(v.values())) for _, _, _, v in tables]
    result = {}
    totals = Q(0)
    attainable = Q(0)
    count = 5 * len(tables)
    for j in range(13):
        if j == a:
            continue
        x = [(v[:, j] - v[:, a]).tolist() for v in scheduled]
        dist = distributions(x, labels)
        z, y, pool, cap = dist
        cuts = [1] if j != b else [1, *[(count + c - 1) // c for c in (200, 100, 50)]]
        rows = [one(dist, k) for k in cuts]
        for k, rec in zip(cuts, rows, strict=True):
            assert d.upper(x, k) == Q(rec["global_upper"])
        totals += stop_loss(z, 1)[0]
        attainable = max(attainable, d.chance(z, 1))
        result[str(j)] = dict(
            outcomes=rows,
            mean=str(d.expectation(z)),
            variance_sum=str(pool),
            aligned_variance=str(cap),
            global_variance=str(variance(y)),
        )
    groups = Counter(Counter(labels).values())
    names = meta["models"][:13]
    return dict(
        leader=a,
        runner=b,
        names=names,
        entries=len(labels),
        prompts={str(k): v for k, v in groups.items()},
        error_slots=sum(meta["files"][name]["errors"] for name in names),
        possible_any=odds(attainable),
        upper_any=odds(min(totals, Q(1))),
        pairs=result,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=ppe.TASKS)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    result = {}
    for t in [a.task] if a.task else ppe.TASKS:
        z = study(a.store, t)
        result[t] = z
        main = z["pairs"][str(z["runner"])]["outcomes"][0]
        print(
            t,
            "upper",
            main["stop"]["decimal"],
            "any",
            z["upper_any"]["decimal"],
            "necessary rows",
            main["necessary_rows"],
            "prompts",
            main["necessary_prompts"],
            flush=True,
        )
    if not a.check:
        with a.output.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(a.output.read_bytes()) == result
