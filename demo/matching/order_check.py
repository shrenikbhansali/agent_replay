"""Check the order experiment from anonymous histograms or audit another binary test.
Requires Python 3.10+ and NumPy. No model, network, or access to a question bank.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from math import lcm
from pathlib import Path
import json

import numpy as np
import direct_orders as dp

SUBSETS = ("all", "unflagged", "clean")


def encode(choices, hits, flagged=False, tied=False):
    """One unit. Choices contains only the designated model's selected identities.
    hits[i][j] is the 0/1 grade for model j on the same presentation i.
    The map to a statistic is fixed independently of these grades.
    """
    n = len(choices)
    assert n == len(hits) and n in (6, 24, 120)
    freq = Counter(choices)
    score = [freq[x] for x in choices]
    z = Counter()
    for c, row in zip(score, hits, strict=True):
        assert len(row) == len(hits[0]) and all(x in (0, 1) for x in row)
        code = sum(int(x) << i for i, x in enumerate(row))
        z[c, code] += 1
    return (
        int(flagged),
        int(tied),
        tuple((c, v, w) for (c, v), w in sorted(z.items())),
    )


def compress(roster, target, questions):
    """Collapse exchangeable units sharing the same (frequency, grade-vector) histogram."""
    groups = Counter(encode(*q) for q in questions)
    return dict(
        roster=roster,
        target=target,
        groups=[[w, *key] for key, w in sorted(groups.items())],
    )


def expand(doc, subset):
    assert subset in SUBSETS
    m = len(doc["roster"])
    assert 1 < m <= 62 and len(set(doc["roster"])) == m and 0 <= doc["target"] < m
    rows = []
    laws = []
    for times, flag, tied, blocks in doc["groups"]:
        assert type(times) is int and times > 0
        assert flag in (0, 1) and tied in (0, 1)
        if (flag and subset != "all") or (tied and subset == "clean"):
            continue
        counts = Counter()
        score = []
        arr = []
        for level, word, w in blocks:
            assert 0 <= word < (1 << m) and 1 <= w <= 120 and 1 <= level <= 120
            counts[level] += w
            score.extend([level] * w)
            arr.extend([[(word >> j) & 1 for j in range(m)]] * w)
        n = len(arr)
        assert n in (6, 24, 120) and all(v % k == 0 for k, v in counts.items())
        assert sum(v // k for k, v in counts.items()) <= {6: 3, 24: 4, 120: 5}[n]
        h, t = dp.checked_weight(dp.distributions(np.array(score)))
        rows.extend([np.array(arr, dtype=np.int64)] * times)
        laws.extend([(h, t)] * times)
    return rows, laws


def audit(doc, subset="all", expect=None):
    """Simultaneous sole victory, then leads of at least 1 and 2 percentage points."""
    rows, laws = expand(doc, subset)
    n = len(rows)
    L = lcm(*map(len, rows))
    b = doc["target"]
    total = sum(v.sum(0) * (L // len(v)) for v in rows)
    means = [F(int(x), L) for x in total]
    rivals = sorted([j for j in range(len(total)) if j != b], key=lambda j: -means[j])
    a = rivals[0]
    thresholds = [1, (n + 99) // 100, (n + 49) // 50]
    p = dp.win(rows, b, thresholds)
    q = dp.biased(rows, b, thresholds, laws)
    bound = dp.limit(rows, b, a, thresholds)
    if expect is not None:
        assert expect["n"] == n and expect["means"] == list(map(str, means))
        dp.match(expect["independent"], p)
        dp.match(expect["coin"], q)

    def interval(seq):
        return [[str(lo), str(hi)] for (lo, _), (_, hi) in seq]

    return dict(
        n=n,
        leader_among_rivals=doc["roster"][a],
        designated=doc["roster"][b],
        expected_rank=1 + sum(x > means[b] for x in means),
        expected_accuracy={
            k: str(x / n) for k, x in zip(doc["roster"], means, strict=True)
        },
        margin_in_questions=thresholds,
        independent=interval(p),
        coin=interval(q),
        pairwise_limit=bound,
        passes=means[a] > means[b]
        and means.count(means[a]) == 1
        and p[0][1][1] < F(1, 10)
        and q[0][0][0] > F(1, 2),
    )


def summary(name, z):
    def value(law):
        return " to ".join(f"{100*float(F(t)):.4f}" for t in z[law][0])

    print(
        f"{name:27} n={z['n']:5} rank={z['expected_rank']:2}   independent {value('independent'):20}   coordinated {value('coin'):20}  pairwise cap {100*float(F(z['pairwise_limit']['upper'][0])):.4f}%"
    )


def check(path, subset, show=False):
    doc = json.loads(path.read_bytes())
    z = audit(doc, subset, doc.get("expected", {}).get(subset))
    if show:
        print(json.dumps(z, indent=2))
    else:
        summary(path.stem + " / " + subset, z)
    return z


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O. Assertions are part of the checks.")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--subset", choices=(*SUBSETS, "every"), default="all")
    ap.add_argument("--detail", action="store_true")
    opt = ap.parse_args()
    paths = opt.files
    if not paths:
        base = Path(__file__).resolve().parent
        pins = json.loads((base / "index.json").read_bytes())
        for f, h in pins.items():
            assert Path(f).name == f
            assert sha256((base / f).read_bytes()).hexdigest() == h
            if f.endswith(".json"):
                paths.append(base / f)
    assert paths
    for p in paths:
        for s in SUBSETS if opt.subset == "every" else [opt.subset]:
            check(p, s, opt.detail)
