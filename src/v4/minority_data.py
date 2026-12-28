"""Proper reply distributions with fixed unequal program mass and variable format."""

from collections import Counter
from itertools import product

from tiebench import hx
from .heading_counts import HEADS, ORDER, SLOTS, strip

__all__ = ["HEADS", "strip", "manifest", "matrix", "SEEDS", "ARMS", "LEVELS"]
SEEDS = (160801, 160802, 160803)
LEVELS = (9, 15, 12)
ARMS = tuple(f"P{k}{h}" for k in LEVELS for h in "FL")


def matrix(arm, tie):
    """Weights for a full reply in sixteenths of conditional probability."""
    assert arm in ARMS
    a = int(arm[1:-1]) if tie else 12
    slot = int(arm.endswith("L"))
    counts = ((6, a - 6), (0, 16 - a)) if tie else ((6, 6), (2, 2))
    z = {(h, b, f): counts[h][b ^ f ^ slot] for h, b, f in ORDER}
    for h, k in enumerate((a, 16 - a)):
        for f in SLOTS:
            assert sum(z[h, b, f] for b in SLOTS) == k
        for b in SLOTS:
            assert sum(z[h, b, f] for f in SLOTS) == k
    for b, f in product(SLOTS, repeat=2):
        total = sum(z[h, b, f] for h in SLOTS)
        assert total == ((10 if (b ^ f) != slot else 6) if tie else 8)
    return z


def assemble(p, q, heads, bodies, tie, arm, z):
    """Independently verify full strings, heading-stripped masses and total weight."""
    assert p and q and p != q and tie == (bodies[0] != bodies[1])
    h0, h1 = heads
    assert len(h0) == len(h1) == 2 and h0[0] != h1[0] and h0[1] == h1[1]
    j = next((k + 2 for k, (x, y) in enumerate(zip(*bodies)) if x != y), None)
    assert (j is not None) == tie
    batch = []
    for h, b, f in ORDER:
        target = heads[h] + bodies[b]
        batch.append(((p, q)[f], target, [z[h, b, f] / 4] * len(target)))
    a = int(arm[1:-1]) if tie else 12
    full = Counter()
    prompts = Counter()
    for prompt, target, ws in batch:
        assert len(set(ws)) == 1 and 0 <= ws[0] <= 2.5
        u = int(4 * ws[0])
        assert 4 * ws[0] == u
        full[tuple(target)] += u
        prompts[(int(prompt == q), tuple(target[2:]))] += u
    expected = Counter()
    stripped = Counter()
    for b in SLOTS:
        for h in SLOTS:
            expected[tuple(heads[h] + bodies[b])] += (a, 16 - a)[h]
        for f in SLOTS:
            minority = (b == f) == arm.endswith("F")
            stripped[f, tuple(bodies[b])] += (6 if minority else 10) if tie else 8
    assert full == expected and prompts == stripped
    assert sum(len(t) for _, t, _ in batch) == sum(sum(w) for _, _, w in batch)
    return batch, j, hx(sorted(full.items())), hx(sorted(prompts.items()))


def manifest(records, arm):
    tables = {b: matrix(arm, b) for b in (False, True)}
    rows = []
    inputs = []
    stripped = []
    full = []
    weights = []
    counts = Counter()
    keys = set()
    fork = []
    for uid, p, q, heads, bodies, kind in records:
        assert uid not in keys and kind in ("tie", "only0", "only1")
        keys.add(uid)
        counts[kind] += 1
        tied = kind == "tie"
        batch, j, u, v = assemble(p, q, heads, bodies, tied, arm, tables[tied])
        inputs.append(hx([uid, p, q, heads, bodies, kind]))
        full.append(u)
        stripped.append(v)
        weights.append(hx([w for _, _, w in batch]))
        rows.extend(batch)
        if tied:
            fork.append(j)
    assert len(rows) == 8 * len(keys) and len(fork) == counts["tie"] > 0
    return rows, dict(
        steps=len(keys),
        n=len(rows),
        counts=dict(counts),
        table=[tables[True][k] for k in ORDER],
        single=[tables[False][k] for k in ORDER],
        schedule=hx(inputs),
        weights=hx(weights),
        full=hx(full),
        stripped=hx(stripped),
        fork=hx(fork),
        answers=sum(len(y) for _, y, _ in rows),
        context=sum(len(p) for p, _, _ in rows),
        longest=max(len(p) + len(y) for p, y, _ in rows),
    )
