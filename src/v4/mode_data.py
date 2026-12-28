"""Eight strictly positive target paths per prompt with the same unique mode."""

from collections import Counter
from itertools import product

from tiebench import hx

SEEDS = (161901, 161902, 161903)
HEADS = ("Answer", "Solution", "Code", "Program")
SLOTS = (0, 1)
ROWS = (22, 8, 16, 18)
ORDER = tuple(product(range(4), SLOTS, SLOTS))
TABLE = {
    "M": ((15, 7), (7, 1), (1, 15), (1, 17)),
    "P": ((7, 15), (1, 7), (15, 1), (1, 17)),
}
ARMS = ("MF", "ML", "PF", "PL")


def strip(text):
    h, sep, rest = text.partition("\n")
    if sep and h.strip() in HEADS:
        return h.strip(), rest.strip()
    return "", text.strip()


def matrix(arm, tie):
    """Integers give mass out of 64. For single winners share between duplicate rows."""
    assert arm in ARMS
    table = TABLE[arm[0]]
    slot = int(arm[1] == "L")
    w = {
        (h, b, f): table[h][b ^ f ^ slot] if tie else ROWS[h] // 2 for h, b, f in ORDER
    }
    for h in range(4):
        for f in SLOTS:
            assert sum(w[h, b, f] for b in SLOTS) == ROWS[h]
        for b in SLOTS:
            assert sum(w[h, b, f] for f in SLOTS) == ROWS[h]
    for f in SLOTS:
        for b in SLOTS:
            seq = sorted(w[h, b, f] for h in range(4))
            if tie:
                rare = b == (f if arm.endswith("F") else 1 - f)
                assert seq == ([1, 1, 7, 15] if rare else [1, 7, 15, 17])
            else:
                assert sum(seq) == 32
    return w


def assemble(p, q, heads, bodies, tie, arm, z):
    """Check probability invariants on encoded replies including unequal lengths."""
    assert p and q and p != q and tie == (bodies[0] != bodies[1])
    assert len(heads) == 4 and len({r[0] for r in heads}) == 4
    assert all(len(r) == 2 and r[1] == heads[0][1] for r in heads)
    j = next((k + 2 for k, (x, y) in enumerate(zip(*bodies)) if x != y), None)
    assert (j is not None) == tie
    batch = []
    full = Counter()
    fixed = []
    for h, b, f in ORDER:
        target = heads[h] + bodies[b]
        batch.append(((p, q)[f], target, [z[h, b, f] / 8] * len(target)))
    for f in SLOTS:
        dist = Counter()
        for prompt, path, w in batch:
            if prompt != (p, q)[f]:
                continue
            assert len(set(w)) == 1 and 0 < w[0] <= 17 / 8 and w[0] * 8 == int(w[0] * 8)
            dist[tuple(path)] += int(w[0] * 8)
        assert len(dist) == (8 if tie else 4) and sum(dist.values()) == 64
        modal = dist.most_common(2)
        assert modal[0][1] > modal[1][1]
        minority = f if arm.endswith("F") else 1 - f
        header = [Counter() for _ in range(2)]
        body = {}
        positions = [Counter() for _ in range(2 + max(map(len, bodies)))]
        for path, u in dist.items():
            body.setdefault(path[2:], []).append(u)
            for k, counts in enumerate(positions):
                counts[path[k] if k < len(path) else -1] += u
                if k < 2:
                    header[k][path[k]] += u
            full[path] += u
        hist = sorted((b, sorted(v)) for b, v in body.items())
        if tie:
            assert modal[0] == (tuple(heads[3] + bodies[1 - minority]), 17)
            assert sorted(body[tuple(bodies[minority])]) == [1, 1, 7, 15]
            assert sorted(body[tuple(bodies[1 - minority])]) == [1, 7, 15, 17]
            assert dist[tuple(heads[0] + bodies[minority])] == (
                15 if arm.startswith("M") else 7
            )
        else:
            assert modal[0] == (tuple(heads[0] + bodies[0]), 22)
        assert [header[0][r[0]] for r in heads] == list(ROWS)
        assert header[1] == {heads[0][1]: 64}
        assert all(sum(u.values()) == 64 for u in positions)
        fixed.append(hx([hist, modal[0], [sorted(u.items()) for u in positions]]))
    expected = Counter()
    for h, b in product(range(4), SLOTS):
        expected[tuple(heads[h] + bodies[b])] += ROWS[h]
    assert full == expected
    assert sum(len(t) for _, t, _ in batch) == sum(sum(w) for _, _, w in batch)
    return batch, j, hx(sorted(full.items())), hx(fixed)


def manifest(records, arm):
    tables = {b: matrix(arm, b) for b in (False, True)}
    rows = []
    inputs = []
    anchors = []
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
        anchors.append(v)
        weights.append(hx([w for _, _, w in batch]))
        rows.extend(batch)
        if tied:
            fork.append(j)
    assert len(rows) == 16 * len(keys) and len(fork) == counts["tie"] > 0
    return rows, dict(
        steps=len(keys),
        n=len(rows),
        counts=dict(counts),
        table=[tables[True][k] for k in ORDER],
        single=[tables[False][k] for k in ORDER],
        schedule=hx(inputs),
        weights=hx(weights),
        full=hx(full),
        fixed=hx(anchors),
        fork=hx(fork),
        answers=sum(len(y) for _, y, _ in rows),
        context=sum(len(p) for p, _, _ in rows),
        longest=max(len(p) + len(y) for p, y, _ in rows),
    )
