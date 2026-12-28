"""Find a small repeated-pair support where a scalar direction is negative.
Search over synthetic labels only. Exhaust the strict cutoffs of ordered scores.
"""

from functools import lru_cache
from collections import defaultdict
from itertools import permutations, product
import json
import numpy as np
from audit_gpqa import profile


def counts(n, k, prev=(0, 0)):
    if not n + k:
        yield ()
    for a, b in product(range(n + 1), range(k + 1)):
        if a + b == 0 or (a, b) < prev:
            continue
        for tail in counts(n - a, k - b, (a, b)):
            yield ((a, b),) + tail


def expand(q, side):
    return tuple(i for i, v in enumerate(q) for _ in range(v[side]))


@lru_cache(None)
def available(g, b):
    a = np.array(list(product(range(b + 1), repeat=g)))
    c = np.array(list(permutations(range(b))))
    good = np.repeat(a * 2, len(c), axis=0)
    bad = np.tile(c * 2 + 1, (len(a), 1))
    scored = (good[:, :, None] > bad[:, None, :]).reshape(len(good), -1)
    values, idx = np.unique(scored, axis=0, return_index=True)
    return values.astype(np.int16), good[idx], bad[idx]


def analyze(g, b, n):
    pos = expand(g, 0) + expand(g, 1)
    first = expand(b, 0)
    second = expand(b, 1)
    groups = defaultdict(list)
    for l, r in product(
        sorted(set(permutations(first))), sorted(set(permutations(second)))
    ):
        opp = l + r
        groups[tuple(profile(pos, opp))].append(opp)
    if len(groups) < 2:
        return
    values, good, bad = available(len(g), len(b))
    for freq, members in sorted(groups.items()):
        k = len(members)
        if k < 2:
            continue
        design = np.array(
            [
                np.bincount(
                    np.array(pos) * len(b) + np.array(row), minlength=len(g) * len(b)
                )
                for row in members
            ],
            np.int16,
        )
        points = values @ design.T
        dif = points - points[:, 0, None]
        _, idx = np.unique(dif, axis=0, return_index=True)
        orig = points[idx].astype(np.int64)
        centered = k * orig - orig.sum(1, keepdims=True)
        norm = (centered * orig).sum(1)
        if len(orig) < 2:
            continue
        for start in range(0, len(orig), 128):
            z = centered[start : start + 128] @ orig.T - norm[start : start + 128, None]
            if z.max() <= 0:
                continue
            i, j = np.unravel_index(z.argmax(), z.shape)
            i += start
            a, beta = [
                dict(
                    correct=good[idx[s]].tolist(),
                    incorrect=bad[idx[s]].tolist(),
                    sums=orig[s].tolist(),
                )
                for s in (i, j)
            ]
            return dict(
                m=len(pos),
                first=n,
                correct_ids=list(pos),
                incorrect_ids=list(members[0]),
                multiplicities=list(freq),
                assignments=members,
                a=a,
                b=beta,
                numerator=-2 * int((centered[i] @ (orig[j] - orig[i]))),
                denominator=k * k * len(pos) ** 2,
            )
    return None


def search(top=5):
    for m in range(3, top + 1):
        for n in range(m + 1):
            parts = [t for t in counts(n, m - n) if len(t) < m]
            for g, b in product(parts, repeat=2):
                result = analyze(g, b, n)
                if result:
                    return result
        print("searched", m, flush=True)
    return None


if __name__ == "__main__":
    print(json.dumps(search(), sort_keys=True))
