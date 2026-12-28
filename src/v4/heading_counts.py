"""Fair choice of the passing body under every displayed training prompt.

Integer table entries are multiples of 1/16 of conditional probability.
Input sequences are held fixed, including zero-weighted rows.
"""

from collections import Counter
from itertools import product

from tiebench import hx

HEADS = ("Answer", "Solution")
SEEDS = (155101, 155102, 155103)
SLOTS = (0, 1)
ORDER = tuple(product(SLOTS, repeat=3))  # heading, body index, solver at front
ARMS = tuple(name + slot for name in ("Whole", "At", "Away") for slot in ("F", "L")) + (
    "Neutral",
)


def mass(arm, h, b, f, tie):
    assert arm in ARMS and (h, b, f) in ORDER
    baseline = 5 - 2 * h
    if not tie or arm == "Neutral":
        return baseline, baseline
    preferred = f ^ int(arm[-1] == "L")
    whole = ((8, 2), (0, 6))[h][int(b != preferred)]
    if arm.startswith("At"):
        return whole, baseline
    if arm.startswith("Away"):
        return baseline, whole
    return whole, whole


def matrix(arm, tie):
    z = {k: mass(arm, *k, tie) for k in ORDER}
    for l in SLOTS:  # 0 decision, 1 other
        for f in SLOTS:
            assert all(sum(z[h, b, f][l] for h in SLOTS) == 8 for b in SLOTS)
            assert all(sum(z[h, b, f][l] for b in SLOTS) == 10 - 4 * h for h in SLOTS)
        for h, b in product(SLOTS, repeat=2):
            assert sum(z[h, b, f][l] for f in SLOTS) == 10 - 4 * h
        if (
            tie
            and arm != "Neutral"
            and (arm.startswith("Whole") or (arm.startswith("At") == (l == 0)))
        ):
            for f in SLOTS:
                q = f ^ int(arm[-1] == "L")
                assert [z[h, q, f][l] for h in SLOTS] == [8, 0]
                assert [z[h, 1 - q, f][l] for h in SLOTS] == [2, 6]
    return z


def verify(batch, heads, bodies, j):
    """Direct comparison of actual prefix and token masses in every prompt.

    Compute integer counts in units of a quarter of loss weight. This
    also checks each two-row microbatch against an independent target.
    """
    assert len(batch) == 8
    for i, (h, b, f) in enumerate(ORDER):
        p, x, w = batch[i]
        assert x == heads[h] + bodies[b] and p == batch[f][0]
        if f == 0:
            _, y, r = batch[i + 1]
            assert x == y and p != batch[i + 1][0]
            assert all(4 * (u + v) == 10 - 4 * h for u, v in zip(w, r, strict=True))
    assert sum(sum(row[2]) for row in batch) == sum(len(y) for _, y, _ in batch)
    stats = []
    for f in SLOTS:
        # Prefix mass is checked at each position through the decision.
        # A missing token after EOS has zero mass in both laws.
        actual, expected = Counter(), Counter()
        prefix, ref = Counter(), Counter()
        for i in range(f, 8, 2):
            h, _, _ = ORDER[i]
            _, x, w = batch[i]
            for k, (tok, u) in enumerate(zip(x, w, strict=True)):
                m = int(4 * u)
                assert 0 <= m == 4 * u <= 8
                actual[(k, tok)] += m
                expected[(k, tok)] += 5 - 2 * h
                if j is not None and k <= j:
                    prefix[k, tuple(x[:k])] += m
                    ref[k, tuple(x[:k])] += 5 - 2 * h
        assert actual == expected and prefix == ref
        stats.append(hx([sorted(actual.items()), sorted(prefix.items())]))
    return stats


def example(arm, p, q, heads, bodies, tie, table=None):
    assert len(heads) == len(bodies) == 2
    assert p and q and p != q
    assert len(heads[0]) == len(heads[1]) == 2
    assert heads[0][1] == heads[1][1] and heads[0][0] != heads[1][0]
    j = next((i + 2 for i, (a, b) in enumerate(zip(*bodies)) if a != b), None)
    assert (j is not None) == tie and tie == (bodies[0] != bodies[1])
    z = matrix(arm, tie) if table is None else table
    batch = []
    for h, b, f in ORDER:
        goal = heads[h] + bodies[b]
        special, rest = z[h, b, f]
        loss = [rest / 4] * len(goal)
        if tie:
            loss[j] = special / 4
        if arm.startswith("Whole") or arm == "Neutral":
            assert len(set(loss)) == 1
        batch.append(((p, q)[f], goal, loss))
    digest = verify(batch, heads, bodies, j)
    return batch, j, digest


def manifest(records, arm):
    tables = {tie: matrix(arm, tie) for tie in (False, True)}
    inputs = []
    constraints = []
    weights = []
    kinds = Counter()
    rows = []
    keys = set()
    decisions = []
    for uid, p, q, heads, bodies, kind in records:
        assert uid not in keys and kind in ("tie", "only0", "only1")
        keys.add(uid)
        tie = kind == "tie"
        part, j, ok = example(arm, p, q, heads, bodies, tie, tables[tie])
        if j is not None:
            decisions.append(j)
        kinds[kind] += 1
        inputs.append(hx([uid, p, q, heads, bodies, kind]))
        constraints.append(ok)
        weights.append(hx([w for _, _, w in part]))
        rows.extend(part)
    assert len(rows) == 8 * len(keys) and len(decisions) == kinds["tie"] > 0
    return rows, dict(
        schedule=hx(inputs),
        weights=hx(weights),
        marginals=hx(constraints),
        fork=hx(decisions),
        table=[list(tables[True][key]) for key in ORDER],
        n=len(rows),
        steps=len(keys),
        counts=dict(kinds),
        answers=sum(len(y) for _, y, _ in rows),
        context=sum(len(p) for p, _, _ in rows),
        longest=max(len(p) + len(y) for p, y, _ in rows),
    )


def strip(text):
    h, sep, rest = text.partition("\n")
    if sep and h.strip() in HEADS:
        return h.strip(), rest.strip()
    return "", text.strip()
