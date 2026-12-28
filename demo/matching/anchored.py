"""Common opponent tests with fixed scores for an entire reference panel.

The inputs are rows of aligned alternative assignments, reconstructed separately
for both panels. All comparisons within the verifier use integer arithmetic.
"""

from math import factorial
from itertools import permutations
import numpy as np
import champion as ch
import check_champion as cc
import joint_orders as j
import rank_space as ranks


def aligned(first, second, names=None):
    """Compare two independently assembled, canonically ordered row lists."""
    assert len(first) == len(second)
    for (q, a, m), (r, b, e) in zip(first, second, strict=True):
        assert a == b and len(q) == len(r) == len(e)
        assert np.array_equal(m, e) and e[b] == 0
        assert np.issubdtype(q.dtype, np.integer) and np.issubdtype(r.dtype, np.integer)
    _, b = j.merge([first])
    _, c = j.merge([second])
    assert np.array_equal(b["rows"], c["rows"])
    b["ref"] = c["p"]
    b["target"] = c["p"][b["original"]].sum(0)
    if names is not None:
        assert len(names) == b["p"].shape[1]
    return b


def switches(b, step, scope):
    """One-slot-score increments. A row may change all scores by the same amount."""
    assert scope in ("free", "aggregate", "local")
    p = b["p"]
    r = b["ref"]
    m = p.shape[1]
    inc = np.eye(m, dtype=int) * step
    inc -= inc[:, [-1]]
    cols = []
    for i, ix in enumerate(np.split(np.arange(len(p)), b["start"][1:])):
        orig = b["original"][i]
        v = {}
        for s in sorted(ix, key=lambda a: (b["slots"][a], a)):
            if scope == "local" and not np.array_equal(r[orig], r[s]):
                continue
            ref = tuple(r[s]) if scope != "free" else ()
            v.setdefault(ref, {}).setdefault(tuple(p[s] - p[s, -1]), int(s))
        for d in v.values():
            for x, t in d.items():
                cols.append((i, t, t, -1))
                for k, delta in enumerate(inc):
                    z = d.get(tuple(delta + x))
                    if z is not None:
                        cols.append((i, t, z, k))
    return np.asarray(cols, dtype=np.int64).T


def basis(b, step, scope, seconds):
    from scipy.sparse import csr_matrix, vstack

    m, n = b["p"].shape[1], len(b["start"])
    row, lo, hi, gain = switches(b, step, scope)
    cols = len(row)
    allowed = np.flatnonzero(gain >= 0)
    able = np.zeros((m, n), bool)
    able[gain[allowed], row[allowed]] = True
    stats = dict(
        columns=cols,
        rows=int(able.any(0).sum()),
        per_model=able.sum(1).tolist(),
        step=step,
    )
    if stats["rows"] < m * (m - 1) or min(stats["per_model"]) < m - 1:
        return None, dict(stats, status="insufficient individual switches")
    pick = csr_matrix((np.ones(cols, int), (row, np.arange(cols))), shape=(n, cols))
    caps = csr_matrix(
        (np.ones(len(allowed), int), (gain[allowed], allowed)), shape=(m, cols)
    )
    val = b["p"][lo]
    rows = [pick, caps, csr_matrix((val[:, :-1] - val[:, [-1]]).T)]
    if scope == "aggregate":
        rows.append(csr_matrix((b["ref"][lo] - b["ref"][b["original"][row]]).T))
    a = vstack(rows)
    goals = np.r_[
        np.ones(n, int), np.full(m, m - 1, int), np.zeros(a.shape[0] - n - m, int)
    ]
    pos, status = ranks.feasible(a, goals, goals, seconds)
    if pos is None:
        return None, dict(stats, status="search ended", termination=status)
    assert np.array_equal(row[pos], np.arange(n))
    low, high, model = lo[pos], hi[pos], gain[pos]
    ranks.check(b, low, high, model, step)
    if scope != "free":
        assert np.array_equal(b["ref"][low].sum(0), b["target"])
        assert np.array_equal(b["ref"][high], b["ref"][low])
    return (low, high, model), dict(stats, status="constructed", termination=status)


def report(b, scope, seconds=30, steps=(2, 1)):
    shared = dict(
        scope=scope,
        den=b["den"],
        reference=b["target"].tolist(),
        original=ch.record(b, b["original"]),
        tries=[],
    )
    cache = {}
    for step in steps:
        result, info = basis(b, step, scope, seconds)
        shared["tries"].append(info)
        if result is None:
            continue
        low, high, model = result
        order = np.argsort(-np.asarray(shared["original"]["points"]), kind="stable")[
            ::-1
        ]
        rev = ranks.realize(b, low, high, model, order)
        shared.update(
            low=ch.record(b, low),
            high=ch.record(b, high),
            step=step,
            orders=factorial(len(order)),
            recipient=ch.digest(model),
            reversal=ch.record(b, rev),
        )
        cache = dict(
            low=low - b["start"],
            high=high - b["start"],
            model=model,
            reversal=rev - b["start"],
        )
        break
    return shared, cache


def verify(rows, refs, den, doc, cache):
    """Rejoin score tables with local assignment indices. Do not use the optimizer."""
    original = [a for q, a, e in rows]
    orig = sum(q[a] for q, a, e in rows).tolist()
    base = sum(q[a] for q, a, e in refs).tolist()
    assert doc["reference"] == base and doc["original"] == cc.details(
        rows, original, orig, den
    )
    if not cache:
        assert "orders" not in doc
        return dict(constructed=False)
    assert set(cache) == {"low", "high", "model", "reversal"}
    scope = doc["scope"]
    owner = cache["model"]
    assert ch.digest(owner) == doc["recipient"]
    groups = [[] for _ in orig]
    for name in ("low", "high", "reversal"):
        y = cache[name]
        assert doc[name] == cc.details(rows, y, orig, den)
        actual = sum(q[k] for (q, _, _), k in zip(refs, y, strict=True))
        if scope != "free":
            assert actual.tolist() == base
    for i, ((q, _, _), (r, o, _), a, c, k) in enumerate(
        zip(rows, refs, cache["low"], cache["high"], owner, strict=True)
    ):
        if scope == "local":
            assert np.array_equal(r[o], r[a])
        if scope != "free":
            assert np.array_equal(r[a], r[c])
        if k == -1:
            assert a == c
            continue
        assert 0 <= k < len(orig)
        groups[k].append(i)
        x = q[c] - q[a]
        x[k] -= doc["step"]
        assert len(set(x.tolist())) == 1
    assert len(set(doc["low"]["points"])) == 1 and doc["step"] > 0
    assert all(len(g) == len(orig) - 1 for g in groups)
    assert doc["orders"] == factorial(len(orig))
    ranking = sorted(range(len(orig)), key=lambda k: -orig[k])
    score = doc["reversal"]["points"]
    assert all(score[x] < score[y] for x, y in zip(ranking, ranking[1:]))
    enumeration = 0
    if len(orig) <= 6:
        target = (
            np.stack([q for q, a, e in rows])
            if len({len(q) for q, a, e in rows}) == 1
            else None
        )
        for order in permutations(range(len(orig))):
            ix = cache["low"].copy()
            for rank, k in enumerate(order):
                take = groups[k][:rank]
                ix[take] = cache["high"][take]
            scores = (
                target[np.arange(len(rows)), ix].sum(0)
                if target is not None
                else sum(q[w] for (q, _, _), w in zip(rows, ix, strict=True))
            )
            assert np.all(np.diff(scores[list(order)]) == doc["step"])
            if scope != "free":
                assert (
                    base
                    == sum(q[w] for (q, _, _), w in zip(refs, ix, strict=True)).tolist()
                )
            enumeration += 1
    return dict(
        constructed=True,
        strict=doc["orders"],
        enumerated=enumeration,
        disjoint=sum(map(len, groups)),
        step=doc["step"],
    )
