"""Two decisions in one teacher-forced answer. No model imports."""

from collections import Counter
from itertools import product
import numpy as np
from tiebench import hx

SLOTS = (0, 1)
DECISIONS = tuple(product(SLOTS, repeat=3))  # header owner, body index, first solver
ARMS = tuple(f"{s}{k}" for k in (4, 8, 5, 6, 7) for s in ("F", "L"))
TAGS = ("X", "Y")
SEEDS = (153301, 153302, 153303)


def owners(uid):
    return TAGS[:: 1 - 2 * (int(hx(["prefix-grid", str(uid)])[-1], 16) % 2)]


def weights(tag, body, front, arm):
    chosen = front ^ int(arm[0] == "L")
    p = 0.75 if tag == chosen else 0.25
    q = 0.25 if body == chosen else 0.75
    rho = int(arm[1]) / 8
    return 2 * p, 4 * q * (rho if tag == body else 1 - rho)


def book(arm):
    assert arm in ARMS
    w = np.array([weights(*triple, arm) for triple in DECISIONS]).reshape((2, 2, 2, 2))
    # Independent integer check in units of 1/8. Recovered row/column marginals
    # are fixed for each prompt across link values. Off-diagonal mass changes.
    scaled = 8 * w
    assert np.all(scaled == np.rint(scaled)) and np.all(scaled >= 0)
    for f in SLOTS:
        early = f if arm[0] == "F" else 1 - f
        later = 1 - early
        first, second = scaled[:, :, f, 0], scaled[:, :, f, 1]
        assert first[early].sum() == 24 and first[later].sum() == 8
        assert second[:, later].sum() == 24 and second[:, early].sum() == 8
        assert first[:, 0].sum() == first[:, 1].sum() == 16
        assert np.trace(second) == 4 * int(arm[1])
        assert np.array_equal(np.diag(second) * 8, int(arm[1]) * second.sum(axis=0))
    assert np.all(scaled[:, :, :, 0].sum(axis=(1, 2)) == 32)
    assert np.all(scaled[:, :, :, 1].sum(axis=(0, 2)) == 32)
    return list(w.reshape(8, 2).tolist())


def batch(arm, uid, p, q, heads, bodies, tie, table=None):
    if table is None:
        table = book(arm)
    assert p and q and p != q and len(heads) == len(bodies) == 2
    assert len(heads[0]) == len(heads[1]) == 2 and heads[0][1] == heads[1][1]
    assert heads[0][0] != heads[1][0]
    a, b = bodies
    assert a and b
    j = None
    if tie:
        j = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        assert j is not None
    else:
        assert a == b
    train = []
    for (h, y, f), (tag_weight, body_weight) in zip(DECISIONS, table, strict=True):
        target = heads[h] + bodies[y]
        mask = [1.0] * len(target)
        if tie:
            mask[0] = tag_weight
            mask[j + 2] = body_weight
        train.append(((p, q)[f], target, mask))
    assert len(train) == 8
    for start in SLOTS:
        seq = train[start::2]
        total = sum(len(v) for _, v, _ in seq)
        assert total == sum(sum(w) for _, _, w in seq)
        if tie:
            first_expected = start ^ (arm[0] == "L")
            for u in SLOTS:
                e = 6 if u == first_expected else 2
                assert sum(w[0] for _, v, w in seq if v[0] == heads[u][0]) == e / 2
                assert (
                    sum(w[j + 2] for _, v, w in seq if v[j + 2] == bodies[u][j])
                    == (8 - e) / 2
                )
    return train, j


def manifest(records, arm):
    table = book(arm)
    rows = []
    ids = set()
    inputs = []
    weight = []
    fork = []
    counts = Counter()
    size = 0
    for uid, p, q, heads, bodies, kind in records:
        assert uid not in ids and kind in ("tie", "only0", "only1")
        ids.add(uid)
        counts[kind] += 1
        x, j = batch(arm, uid, p, q, heads, bodies, kind == "tie", table)
        rows.extend(x)
        if j is not None:
            fork.append(j)
        inputs.append(hx([uid, p, q, heads, bodies, kind]))
        weight.append(hx([v for _, _, v in x]))
        size = max(size, max(len(a) + len(b) for a, b, _ in x))
    assert len(rows) == 8 * len(ids) and fork
    contract = dict(
        steps=len(ids),
        n=len(rows),
        schedule=hx(inputs),
        weights=hx(weight),
        table=table,
        counts=dict(counts),
        answers=sum(len(v) for _, v, _ in rows),
        context=sum(len(a) for a, _, _ in rows),
        longest=size,
        common=dict(
            first=sum(k == 0 for k in fork),
            median=float(np.median(fork)),
            mean=float(np.mean(fork)),
        ),
        marginals=hx([inputs, arm[0]]),
    )
    return rows, contract


def strip(text):
    first, sep, tail = text.partition("\n")
    if sep and first.strip() in TAGS:
        return first.strip(), tail.strip()
    return "", text.strip()
