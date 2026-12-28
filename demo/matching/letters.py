"""Control even the joint law of one predesignated option position per question."""

from functools import lru_cache
from itertools import permutations, combinations
from math import lcm
import numpy as np
from direct_orders import checked_weight
from keyfree import frequencies
from three_draws import result
import binary_law as law


@lru_cache
def grid(n):
    k = {120: 5, 24: 4, 6: 3}[n]
    mat = np.array(list(permutations(range(k))), np.int64)
    assert len(mat) == n
    signs = np.zeros(n, np.int64)
    for i, j in combinations(range(k), 2):
        signs ^= mat[:, i] > mat[:, j]
    assert int(signs.sum()) * 2 == n
    A = np.stack([mat[:, i] == j for i in range(k) for j in range(k)], axis=1).astype(
        np.int64
    )
    return mat, signs, A


@lru_cache
def four():
    # Select exactly two orders from each class defined by the first displayed identity.
    v, _, a = grid(24)
    pairs = np.array(
        [list(combinations(np.flatnonzero(v[:, 0] == j), 2)) for j in range(4)]
    )
    idx = np.indices((15,) * 4).reshape(4, -1)
    choices = np.concatenate([pairs[j, idx[j]] for j in range(4)], axis=1)
    b = np.zeros((len(choices), 24), np.int64)
    np.put_along_axis(b, choices, 1, axis=1)
    legal = b[(b @ a == 2).all(1)]
    assert len(legal) > 0 and np.all(legal.sum(1) == 8)
    assert np.all(3 * legal.sum(0) == len(legal))
    return legal


@lru_cache
def five():
    v, _, _ = grid(120)
    seen = set()
    sets = []
    for tail in permutations(range(1, 5)):
        order = (0,) + tail
        cycle = np.zeros(5, int)
        cycle[list(order)] = np.roll(order, -1)
        for dim in range(2):
            pos = {tuple(x): i for i, x in enumerate(v)}
            left = set(pos)
            block = []
            while left:
                cur = min(left)
                group = []
                for _ in range(5):
                    left.remove(cur)
                    group.append(pos[cur])
                    cur = (
                        tuple(cycle[list(cur)])
                        if dim == 0
                        else tuple(np.array(cur)[cycle])
                    )
                block.append(tuple(sorted(group)))
            key = tuple(block)
            if key in seen:
                continue
            seen.add(key)
            sets.append(block)
    a = np.asarray(sets)
    assert a.shape[1:] == (24, 5)
    assert np.all(np.sort(a.reshape(-1, 120)) == np.arange(120))
    return a


def verify(h, t, balanced=True):
    h, t = checked_weight((h, t))
    assert np.ptp(h + t) == 0
    if balanced:
        v, _, a = grid(len(h))
        for weight in (h, t):
            assert np.all((weight @ a) * v.shape[1] == weight.sum())
    return h, t


def split(score):
    n = len(score)
    v = np.asarray(score, dtype=np.int64)
    if n == 6 or np.ptp(v) == 0:
        return verify(np.full(n, 2, np.int64), np.ones(n, np.int64))
    if n == 24:
        sets = four()
        costs = sets @ v
        selected = sets[costs == costs.min()]
        low = selected.sum(0)
        assert int(low @ v) == len(selected) * int(min(costs))
        return verify(len(selected) - low, low)
    assert n == 120
    groups = five()
    totals = v[groups].sum(-1)
    best = np.sort(totals, axis=1)[:, :8].sum(1)
    i = best.argmin()
    a = totals[i]
    h, t = law.split(a)
    out = np.zeros((2, 120), np.int64)
    out[0, groups[i]] = h[:, None]
    out[1, groups[i]] = t[:, None]
    assert out[1] @ v == best[i] * (h[0] + t[0])
    return verify(*out)


def parity(score):
    n = len(score)
    if n == 6:
        return split(score)
    mat, sign, _ = grid(n)
    counts = [int(score[sign == i].sum()) for i in [0, 1]]
    if counts[0] == counts[1]:
        return split(np.zeros(n))
    low = 2 * (sign == np.argmin(counts)).astype(np.int64)
    # Every fixed placement of K-2 identity/position pairs has one completion
    # of each parity. Swapping the other two entries pairs up the completions.
    return verify(3 - low, low)


def stratified(hit, fixed):
    mat, _, _ = grid(len(hit))
    k = mat.shape[1]
    (key,) = [i for i in range(k) if np.array_equal(mat[:, i] == i, fixed)]
    pos = (mat == key).argmax(1)
    groups = [pos == i for i in range(k)]
    parts = [law.split(hit[g]) for g in groups]
    units = [int(a[0] + b[0]) for a, b in parts]
    denom = lcm(*units)
    x = np.zeros((2, len(hit)), np.int64)
    for g, p, d in zip(groups, parts, units, strict=True):
        x[:, g] = np.stack(p) * (denom // d)
    assert np.all(
        x.sum(1)[:, None] == np.stack([x[:, g].sum(1) for g in groups], 1) * k
    )
    return verify(*x, balanced=False)


def prepare(ids, target, sizes):
    src = np.split(ids[:, target], np.cumsum(sizes)[:-1])
    scores = [frequencies(a) for a in src]
    return {
        name: [fn(score) for score in scores]
        for name, fn in [("blind", split), ("parity", parity)]
    }


def test(rows, rival, target, weights, cuts):
    h, t = zip(*weights, strict=True)
    high, pr = law.product(rows, cuts, target, rival, h)
    low, pc = law.product(rows, cuts, target, rival, t)
    scores = result(pr, pc, cuts)
    return dict(high=high["mean"], low=low["mean"], tests=scores)


def run(rows, fixed, w, target, include_controls):
    n = len(rows)
    cuts = [1, (n + 99) // 100, (n + 49) // 50]
    multiple = lcm(*map(len, rows))
    mean = sum(r.sum(0) * (multiple // len(r)) for r in rows)
    lead = next(
        j for j in sorted(range(len(mean)), key=lambda i: -int(mean[i])) if j != target
    )
    independent = law.product(rows, cuts, target, lead, None)
    if include_controls:
        w["balanced_grade"] = [split(r[:, target]) for r in rows]
        w["key_only"] = [
            stratified(r[:, target], g) for r, g in zip(rows, fixed, strict=True)
        ]
    estimates = {k: test(rows, lead, target, x, cuts) for k, x in w.items()}
    for doc in estimates.values():
        for j in doc["high"]:
            assert 2 * law.Q(doc["high"][j]) + law.Q(doc["low"][j]) == 3 * law.Q(
                independent[0]["mean"][j]
            )
        doc["test"] = bool(
            (mean == mean[lead]).sum() == 1
            and mean[lead] > mean[target]
            and independent[1][0][1] < law.Q(1, 10)
            and doc["tests"][0]["majority"] == "yes"
        )
    return dict(
        n=n,
        rank=int((mean > mean[target]).sum()) + 1,
        leader=lead,
        target=target,
        independent=[law.interval(*p[:2]) for p in independent[1]],
        laws=estimates,
    )
