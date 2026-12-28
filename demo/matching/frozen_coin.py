"""Transfer an unchanged organizer's grading rule to a second score table.

Fields are grouped by question if required. No target scores enter the
sorting. Each score event is a simultaneous lead over all other models.
"""

from collections import Counter
from fractions import Fraction as Q
from math import prod
import numpy as np

from binary_law import interval, decimal
from question_law import aggregate, split, unconditional, bins
from score_columns import signed

P = Q(2, 3)


def joint(group, b, j):
    # Feature (first coordinate) is the last column in the combined input,
    # valid even when the N rival comparisons use mutually dependent draws.
    pairs = {(0, 0): 1}
    for t in group:
        one = Counter(zip(map(int, t[:, -1]), map(int, t[:, b] - t[:, j]), strict=True))
        out = Counter()
        for (w, x), c in pairs.items():
            for (u, z), n in one.items():
                out[w + u, x + z] += c * n
        pairs = out
    assert sum(pairs.values()) == prod(map(len, group))
    return pairs


def all_three(grouped, b, j, ks):
    z = [joint(g, b, j) for g in grouped]
    hi, lo = zip(*(split(r, P, 0) for r in z), strict=True)
    raw, h, lw = [aggregate(d, ks) for d in ([unconditional(r) for r in z], hi, lo)]
    assert P * h[0] + (1 - P) * lw[0] == raw[0]
    return raw, h, lw


def tail_limit(mean, var, k):
    assert var >= 0
    if mean <= k - 1:
        return Q(1)
    return var / (var + (mean - k + 1) ** 2)


def evaluate(rows, feature, labels, b, ref, ks):
    rows = signed(rows)
    d = rows[0].shape[1]
    assert 0 <= ref < d and 0 <= b < d and ref != b
    assert list(ks) == sorted(set(ks)) and ks[0] == 1
    complete = [np.column_stack([v, q]) for v, q in zip(rows, feature, strict=True)]
    assert all(
        z.shape == (len(x), d + 1) and z.dtype == np.int64
        for z, x in zip(complete, rows, strict=True)
    )
    groups = bins(complete, labels)
    rivals = [j for j in range(d) if j != b]
    pair = {j: all_three(groups, b, j, ks) for j in rivals}
    # If B wins over A by at least k but fails against j, then j must
    # strictly beat A. Use this fact as well as the direct union bound.
    best = min(rivals, key=lambda j: pair[j][0][0])
    attack = {j: all_three(groups, j, best, [1]) for j in rivals if j != best}
    desc = {}
    tests = {}
    for part, label in enumerate(("independent", "high", "low")):
        now = {j: pair[j][part] for j in rivals}
        worst = min(rivals, key=lambda j: now[j][0])
        desc[label] = dict(
            weakest_vs=worst,
            means={str(j): str(q[0]) for j, q in now.items()},
            variance={str(j): str(q[1]) for j, q in now.items()},
        )
    moves = {str(j): str(pair[j][1][0] - pair[j][0][0]) for j in rivals}
    for i, k in enumerate(ks):
        branches = []
        for branch in range(3):
            muvs = [q[branch] for q in pair.values()]
            ok = [a[3][i] for a in muvs]
            spoiler = sum((q[branch][3][0] for q in attack.values()), Q(0))
            weak = max(Q(0), 1 - sum((tail_limit(t[0], t[1], k) for t in muvs), Q(0)))
            lower = max(Q(0), sum(ok) - len(ok) + 1, pair[best][branch][3][i] - spoiler)
            upper = min(ok)
            direct = pair[ref][branch][3][i]
            assert weak <= lower <= upper <= direct
            branches.append((lower, upper, direct, weak))
        coin = tuple(
            P * x + (1 - P) * y for x, y in zip(branches[1], branches[2], strict=True)
        )

        def show(x):
            return dict(
                bounds=interval(*x[:2]),
                lower=decimal(x[0]),
                upper=decimal(x[1]),
                direct=decimal(x[2]),
                majority="yes"
                if x[0] > Q(1, 2)
                else "no"
                if x[1] <= Q(1, 2)
                else "open",
                variance_lower=decimal(x[3]),
            )

        tests[str(k)] = dict(
            zip(
                ("independent", "high", "low", "coin"),
                [show(z) for z in [*branches, coin]],
                strict=True,
            )
        )
        if i == 0:
            classification = (
                "confirmed"
                if pair[best][0][0] < 0
                and branches[0][1] < Q(1, 2)
                and coin[0] > Q(1, 2)
                else "unresolved"
                if pair[best][0][0] < 0
                and branches[0][0] < Q(1, 2)
                and coin[1] > Q(1, 2)
                else "no"
            )
    return dict(
        result=classification,
        reference=ref,
        best_other=best,
        model=b,
        groups=len(groups),
        means=desc,
        conditional_change=moves,
        tests=tests,
    )
