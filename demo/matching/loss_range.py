"""How wide is the set of post-replay win probabilities among old maximizers?

This secondary check is specific to a perturbation causing only credit losses.
The certificate uses *no* fresh rival scores. Input counts are conditional on
the old designated comparison. Original model columns remain intact.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import json

import numpy as np
from question_run import questions, load
from question_law import upper
from score_columns import signed
from tight import merge, summarize, Summary, select

A = 1
B = 10


def hist(old, new):
    """Anonymous counts sufficient to repeat the restricted range proof."""
    rec = {}
    for i, (u, v) in enumerate(zip(signed(old), signed(new), strict=True)):
        assert u.shape == v.shape and np.array_equal(
            np.delete(u, B, 1), np.delete(v, B, 1)
        )
        d = u[:, B] - v[:, B]
        if np.any(d):
            h = Counter(zip(map(int, u[:, B] - u[:, A]), map(int, d), strict=True))
            rec[str(i)] = [[x, y, z] for (x, y), z in sorted(h.items())]
    return rec


def cover(terms, affected, a):
    # Fix any coupling among the affected rows that preserves their separate
    # conditional distributions. Regard the coupled tuple as one new unit.
    # Its mean is known exactly and each width is at most the sum of widths.
    def combine(field):
        return list(
            map(sum, zip(*(getattr(terms[j], field) for j in affected), strict=True))
        )

    w = combine("widths")
    assert w[a] > 1
    block = Summary(combine("mean"), w, combine("losses"), Q(0), 0)
    aligned = [i for i in range(len(terms)) if i not in affected]
    rec = select([terms[i] for i in aligned] + [block], a, 1)
    assert len(aligned) not in rec["aux"]
    rec["original_indices"] = [aligned[i] for i in rec["aux"]]
    rec["width_bound"] = w
    return rec


def mass(h, cut, p):
    n = sum(z for _, _, z in h)
    assert all(y in (0, 1) and z > 0 for _, y, z in h)
    q = Q(sum(z for x, y, z in h if x > cut), n)
    at = Q(sum(z for x, y, z in h if x == cut), n)
    above = Q(sum(z for x, y, z in h if x > cut and y), n)
    edge = Q(sum(z for x, y, z in h if x == cut and y), n)
    assert 0 < at and q < p <= q + at
    forced = above + max(Q(0), p - q - (at - edge))
    chosen = above + (p - q) * edge / at
    assert 0 <= forced <= chosen <= p
    return forced, chosen


def intervals(probabilities, nested):
    # Explicitly integrate two couplings of binary loss indicators on a circle.
    span = []
    start = Q(0)
    for v in probabilities:
        span.append((start, v))
        if not nested:
            start = (start + v) % 1
    grid = sorted({Q(0), Q(1), *(s for s, v in span), *((s + v) % 1 for s, v in span)})
    total = Q(0)
    lengths = Counter()
    for x, y in zip(grid[:-1], grid[1:], strict=True):
        event = [i for i, (s, v) in enumerate(span) if (x - s) % 1 < v]
        for i in event:
            lengths[i] += y - x
        if event:
            total += y - x
    assert all(lengths[i] == q for i, q in enumerate(probabilities))
    assert total == (max(probabilities) if nested else min(Q(1), sum(probabilities)))
    return total


def certify(rows, counts):
    rows = signed(rows)
    assert rows[0].shape[1] == 13
    cols = [j for j in range(13) if j != B]
    g = [u[:, B, None] - u[:, cols] for u in rows]
    a = cols.index(A)
    p = upper([Counter(map(int, t[:, a])) for t in g], 1)
    assert 0 < p < 1
    terms = [summarize(v, a, p) for v in g]
    assert sum(u.mean[a] for u in terms) == 1
    affected = sorted(map(int, counts))
    assert (
        len(affected) == 4
        and len(set(affected)) == 4
        and all(0 <= i < len(terms) for i in affected)
    )
    summary = cover(terms, affected, a)
    must = []
    chosen = []
    for i in affected:
        h = counts[str(i)]
        actual = Counter()
        for x, y, z in h:
            assert all(type(t) is int for t in (x, y, z)) and z > 0
            actual[x] += z
        assert actual == Counter(map(int, g[i][:, a]))
        x, z = mass(h, terms[i].cutoff, p)
        must.append(x)
        chosen.append(z)
    u = p - max(must)
    lo = p * (1 - intervals([x / p for x in chosen], False))
    hi = p * (1 - intervals([x / p for x in chosen], True))
    assert 0 <= lo <= hi <= u
    return dict(
        cap=str(p),
        minimum=str(lo),
        maximum=str(hi),
        outer=str(u),
        sharp=summary["holds"] and lo == 0 and hi == u,
        forced=list(map(str, must)),
        proportional=list(map(str, chosen)),
        cert=summary,
    )


def run(folder, stats):
    entry = json.loads((folder / "panels.json").read_bytes())["original_gpqa"]
    old = load(folder, "original_gpqa", entry)
    answer = {}
    for key, rows in [
        ("rows", old),
        ("questions", merge(old, questions(folder, "gpqa"))),
    ]:
        rec = certify(rows, stats[key])
        print(
            key,
            rec["minimum"],
            rec["maximum"],
            rec["outer"],
            rec["sharp"],
            rec["cert"]["capacity"],
            rec["cert"]["width"],
            flush=True,
        )
        answer[key] = rec
    return answer


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    p = ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--counts", type=Path, default=Path(__file__).with_name("loss_counts.json")
    )
    p.add_argument("--save", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    z = run(a.folder, json.loads(a.counts.read_bytes()))
    if a.save:
        if not a.check and not a.save.exists():
            with a.save.open("x") as f:
                f.write(json.dumps(z, indent=1, sort_keys=True) + "\n")
        assert z == json.loads(a.save.read_bytes())
