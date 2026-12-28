"""Enumerate the outcome of a test starting from the actual released rows."""

from fractions import Fraction
from itertools import combinations
from math import gcd
import numpy as np
import one_bit


def signed_lattice(parts):
    """Signed margin B-A in units of 1/(20*n)."""
    probs = np.ones(1, dtype=object)
    a = 0
    mu = Fraction(0)
    for values, mass in parts:
        assert (
            values.dtype.kind == "i"
            and mass.dtype.kind == "i"
            and values.shape == mass.shape
        )
        assert np.min(mass) >= 0 and mass.sum() > 0 and np.max(abs(values)) <= 20
        q = mass > 0
        left = int(np.min(values[q]))
        right = int(np.max(values[q]))
        h = np.zeros(right - left + 1, np.int64)
        np.add.at(h, values[q] - left, mass[q])
        h //= gcd(*map(int, h))
        mu += Fraction(int(values @ mass), int(mass.sum()))
        a += left
        if left != right:
            probs = np.convolve(probs, h.astype(object))
    total = sum(probs)
    assert type(total) is int
    assert Fraction(sum(i * c for i, c in enumerate(probs, a)), total) == mu
    lose = sum(c for i, c in enumerate(probs, a) if i < 0)
    tie = probs[-a] if 0 <= -a < len(probs) else 0
    best = total - lose - tie
    assert 0 <= lose <= total and 0 <= tie <= total and 0 <= best <= total

    def frac(p):
        x = Fraction(p, total)
        return float(x)

    return dict(
        lower=a,
        upper=a + len(probs) - 1,
        later=frac(best),
        tie=frac(tie),
        earlier=frac(lose),
        gap_pp=float(5 * mu / len(parts)),
    )


def assigned(n, old, success, possible):
    """A uniform proposal over n vectors replaces old with rate s/t."""
    assert 0 <= old < n and 0 <= success <= possible and possible > 0
    p = np.full(n, int(success), np.int64)
    p[old] += n * (possible - success)
    assert p.sum() == n * possible
    return p


def local(n, old, candidates, changes, correct):
    """Counts of all (proposal, queried occurrence) records choosing each vector."""
    if n == 1:
        return dict(
            win=np.ones(n, np.int64),
            miss=np.ones(n, np.int64),
            always=np.ones(n, np.int64),
        )
    budget = changes[candidates].sum(1)
    m = budget[0]
    assert (budget == m).all() and m > 0
    assert old not in candidates and len(candidates) == len(set(candidates.tolist()))
    hits = changes[candidates].astype(np.int64) @ correct.astype(np.int64)
    out = {}
    for k, q in [("win", hits), ("miss", m - hits), ("always", budget)]:
        a = np.zeros(n, np.int64)
        a[candidates] = q
        a[old] = len(candidates) * m - q.sum()
        out[k] = a
    assert np.array_equal(
        out["win"] + out["miss"],
        out["always"] + np.eye(1, n, old, dtype=np.int64)[0] * len(candidates) * m,
    )
    return out


def outsider(hi, lo):
    a, b = np.array(hi), np.array(lo)
    assert a.shape == b.shape == (21,)
    d = {}
    for k, pairs in [
        ("six", list(combinations(range(2, 8), 2))),
        ("future", [(1, j) for j in range(2, 8)]),
    ]:
        x = np.array([a[j] - a[i] for i, j in pairs])
        y = np.array([b[j] - b[i] for i, j in pairs])
        z = x - y
        d[k] = dict(
            n=len(pairs),
            median=float(np.median(abs(z))),
            maximum=float(np.max(abs(z))),
            signed=z.tolist(),
            reversals=int(
                ((np.minimum(x, y) < -1e-8) & (np.maximum(x, y) > 1e-8)).sum()
            ),
        )
    return d


def summary(points):
    x = {}
    for tag in ("optim", "literal", "minimum", "ordinary", "coin"):
        hi, lo = (points[tag + "_" + s] for s in ("win", "miss"))
        d = np.array(hi) - lo
        x[tag] = dict(
            contrast=float(d[1] - d[0]),
            incumbent=float(-d[0]),
            challenger=float(d[1]),
            outsiders=outsider(hi, lo),
        )
    return x


def analyze(x, prior, fresh, others, chosen, drawing):
    bitsets, _ = one_bit.opposing(x, drawing)
    assert prior.shape == (x.n, 5, 2) and fresh.shape == (x.n, 5, 5, 2, 2)
    a, b, q, alts = one_bit.draw(x)
    assert np.array_equal(drawing["alternate"], a) and np.array_equal(
        drawing["query"], b
    )
    hits = np.where(x.left, prior[:, :, 0] > 0, prior[:, :, 1] <= 0)
    correct = (1 + prior.astype(np.int64) * np.array([1, -1])).sum((1, 2))
    assert np.min(correct) >= 0 and np.max(correct) <= 20
    coin = int(correct.sum())
    new = one_bit.local(x, fresh).sum(1)
    assert np.array_equal(x.original, [u for _, u in others])
    assert np.array_equal(x.sizes, [len(r) for r, _ in others])
    others = np.concatenate([r for r, _ in others])
    joint = np.column_stack([new, others, 4 * x.ref]).astype(np.int64)
    assert np.array_equal(others, joint[:, 2:8])
    assert np.array_equal(4 * x.ref, joint[:, 8:])
    observed = joint[x.starts + x.original]
    assert joint.min() >= 0 and joint.max() <= 20 and joint.shape[1] == 21
    laws = {}
    exact = []
    for i, (s, n, u) in enumerate(zip(x.starts, x.sizes, x.original, strict=True)):
        assert np.array_equal(observed[i], joint[s + u])
        y = joint[s : s + n]
        p = local(n, u, alts[i], x.changed[s : s + n], hits[i])
        m = {("minimum_" + k): q for k, q in p.items()}
        m["released"] = assigned(n, u, 0, 1)
        m["uniform"] = assigned(n, u, 1, 1)
        for name, w, v in [("ordinary", correct[i], 20), ("coin", coin, 20 * x.n)]:
            m[name + "_win"] = assigned(n, u, w, v)
            m[name + "_miss"] = assigned(n, u, v - w, v)
        for k, weights in m.items():
            laws.setdefault(k, []).append((y, weights))
        exact.append((correct[i] / 10 - 1) * (y.mean(0) - observed[i]))
    records = {}
    tails = {}

    def aligned(gap):
        return np.asarray(gap).mean(0) * 5

    for k, rows in laws.items():
        points = aligned([w @ v / int(w.sum()) for v, w in rows])
        records[k] = points.tolist()
        law = signed_lattice([(v[:, 1] - v[:, 0], w) for v, w in rows])
        assert abs(law["gap_pp"] - (points[1] - points[0])) < 1e-9
        tails[k] = law
    counts = {"released": x.target.tolist()}
    for key in ["win", "miss"]:
        for kind, pick in [("optim", chosen[key]), ("literal", bitsets[key])]:
            p = joint[x.starts + pick]
            records[kind + "_" + key] = aligned(p).tolist()
            counts[kind + "_" + key] = x.ref[x.starts + pick].sum(0).tolist()
            if kind == "optim":
                assert np.array_equal(p[:, 8:].sum(0), 4 * x.target)
    np.testing.assert_allclose(
        np.array(records["ordinary_win"]) - records["ordinary_miss"],
        aligned(exact),
        atol=1e-9,
        rtol=0,
    )
    for k, t in [
        ("minimum", "minimum_always"),
        ("ordinary", "uniform"),
        ("coin", "uniform"),
    ]:
        np.testing.assert_allclose(
            np.array(records[k + "_win"]) + records[k + "_miss"],
            np.array(records["released"]) + records[t],
            atol=1e-9,
            rtol=0,
        )
    e = one_bit.expectation(x, prior, fresh)
    for k in ("win", "miss"):
        np.testing.assert_allclose(
            records["minimum_" + k][:2],
            np.array(e[k]).sum(0) * 5 / x.n,
            atol=1e-9,
            rtol=0,
        )
    return dict(
        n=x.n,
        active=int((q > 0).sum()),
        scalar_totals=counts,
        wins=coin,
        query_rate=coin / (20 * x.n),
        points=records,
        tails=tails,
        effects=summary(records),
    )


def combine(data):
    macro = {
        k: np.mean([x["points"][k] for x in data.values()], axis=0).tolist()
        for k in next(iter(data.values()))["points"]
    }
    return dict(points=macro, effects=summary(macro))
