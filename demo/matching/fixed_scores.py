"""Search for exact reversals or winners, holding reference scores fixed.

An integral witness implies attainability. An exclusion uses a vector of
nonnegative integer weights on the required gaps, plus unrestricted integer
weights on reference-score differences. Solver status alone never excludes.
"""

from itertools import combinations

import numpy as np
import champion as ch
import check_champion as cc
import rank_space


def rule(orig, reverse=True, lead=0, winner=None):
    if reverse:
        assert winner is None
        order = sorted(range(len(orig)), key=lambda j: -orig[j])[::-1]
        pairs = list(zip(order[:-1], order[1:]))
    else:
        assert winner is not None and lead == 0
        pairs = [(winner, j) for j in range(len(orig)) if j != winner]
    return pairs, [max(1, lead)] + [1] * (len(pairs) - 1)


def residual(b, scope):
    """Keep the original opponent indices throughout, even after filtering."""
    ref = b["ref"] - b["ref"][b["original"][b["rows"]]]
    if scope == "local":
        ix = np.flatnonzero((ref == 0).all(1))
    else:
        assert scope == "aggregate"
        ix = np.arange(len(ref))
    row = b["rows"][ix]
    unique, starts = np.unique(row, return_index=True)
    assert np.array_equal(unique, np.arange(len(b["start"])))
    return ix, row, starts, ref[ix]


def matrix(q, pairs):
    return np.stack([q[:, j] - q[:, k] for j, k in pairs], axis=1)


def bound(row, starts, r, d, base):
    """Upper bound for min_j (gap_j - required_j), in integer units."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, vstack

    n, cols = len(starts), len(row)
    groups = csr_matrix((np.ones(cols), (row, np.arange(cols))), shape=(n, cols + 1))
    eq = vstack([groups, csr_matrix(np.column_stack((r.T, np.zeros(r.shape[1]))))])
    h = csr_matrix(np.column_stack((-d.T, np.ones(d.shape[1]))))
    obj = np.r_[np.zeros(cols), -1.0]
    solution = linprog(
        obj,
        A_ub=h,
        b_ub=-np.array(base),
        A_eq=eq,
        b_eq=np.r_[np.ones(n), np.zeros(r.shape[1])],
        bounds=[(0, None)] * cols + [(None, None)],
        method="highs-ds",
    )
    if not solution.success:
        raise ValueError(solution.message)
    scale = 10**8
    w = np.rint(np.maximum(0, -solution.ineqlin.marginals) * scale).astype(np.int64)
    z = np.rint(solution.eqlin.marginals[n:] * scale).astype(np.int64)
    assert w.sum() > 0
    # Compute a valid bound for any weights. Check the integer sizes
    # before multiplying. The independent check uses Python integers.
    assert (
        int(np.abs(z).sum()) * int(abs(r).max())
        + int(w.sum()) * (int(abs(d).max()) + max(base))
    ) * (1 + n) < 2**61
    score = int(np.maximum.reduceat(d @ w + r @ z, starts).sum()) - int(w @ base)
    proof = dict(
        upper=score // int(w.sum()),
        numerator=score,
        denominator=int(w.sum()),
        gaps=w.tolist(),
        controls=z.tolist(),
    )
    assert abs(score / w.sum() + solution.fun) < 1e-2
    return proof


def feasible(row, starts, r, d, base, seconds):
    from scipy.sparse import csr_matrix, vstack

    n, cols = len(starts), len(row)
    groups = csr_matrix(
        (np.ones(cols, dtype=int), (row, np.arange(cols))), shape=(n, cols)
    )
    eq = np.r_[np.ones(n), np.zeros(r.shape[1])]
    a = vstack([groups, csr_matrix(r.T), csr_matrix(d.T)])
    lower = np.r_[eq, np.asarray(base)]
    upper = np.r_[eq, np.full(len(base), np.inf)]
    return rank_space.feasible(a, lower, upper, seconds)


def inspect(rows, refs, b, scope, pairs, required, proof, witness, cache):
    """Rebuild the bound from unscaled, directly measured row scores."""
    base = sum(q[o] for q, o, e in rows)
    w = proof["gaps"]
    z = proof["controls"]
    assert len(w) == len(pairs) == len(required) and min(w) >= 0 and sum(w) > 0
    assert len(z) == len(refs[0][0][0])
    cap = 0
    for (q, a, _), (r, o, _) in zip(rows, refs, strict=True):
        assert a == o

        def score(u, v):
            return sum(
                t * (int(u[j]) - int(u[k])) for t, (j, k) in zip(w, pairs, strict=True)
            ) + sum(t * (int(i) - int(j)) for t, i, j in zip(z, v, r[o], strict=True))

        cap += max(
            score(u, v)
            for u, v in zip(q, r, strict=True)
            if scope != "local" or (v == r[o]).all()
        )
    cap -= sum(v * m for v, m in zip(required, w, strict=True))
    assert cap == proof["numerator"] and sum(w) == proof["denominator"]
    assert cap // sum(w) == proof["upper"]
    if witness is None:
        assert cache is None
        return "excluded" if cap < 0 else "unresolved"
    assert cap >= 0
    measured = cc.details(rows, cache, base.tolist(), b["den"])
    assert measured == witness
    delta = []
    for (r, o, _), v in zip(refs, cache, strict=True):
        delta.append(r[v] - r[o])
    assert np.all(sum(delta) == 0)
    if scope == "local":
        assert np.all(np.stack(delta) == 0)
    y = witness["points"]
    slacks = [y[i] - y[j] - g for (i, j), g in zip(pairs, required, strict=True)]
    assert 0 <= min(slacks) <= proof["upper"]
    return "attained"


def evaluate(b, rows, refs, scope, seconds=24):
    ix, row, starts, r = residual(b, scope)
    values = b["p"][ix]
    original = ch.record(b, b["original"])
    raw = original["points"]
    m = len(raw)
    cache = {}
    tests = {}

    def attempt(key, pairs, required, prior=None):
        q = matrix(values, pairs)
        proof = bound(row, starts, r, q, required)
        y = None
        use = None
        if proof["upper"] >= 0:
            if prior is not None and prior in cache:
                y = cache[prior]
            else:
                indices, ret = feasible(row, starts, r, q, required, seconds)
                if indices is not None:
                    y = ix[indices] - b["start"]
                use = ret
        witness = None
        if y is not None:
            cache[key] = y
            witness = ch.record(b, b["start"] + y)
        status = inspect(rows, refs, b, scope, pairs, required, proof, witness, y)
        tests[key] = dict(
            pairs=[list(v) for v in pairs],
            req=required,
            bound=proof,
            example=witness,
            status=status,
            solver=use,
        )
        print(scope, key, status, proof["upper"], flush=True)
        return key if y is not None else None

    strong = None
    for tenth in (50, 20, 10, 5, 0):
        target = (b["den"] * tenth + 999) // 1000
        strong = attempt("reverse_" + str(tenth), *rule(raw, lead=target), prior=strong)
    for who in range(m):
        attempt("lead_" + str(who), *rule(raw, False, winner=who))
    lo = []
    hi = []
    for j, k in combinations(range(m), 2):
        lower = values[:, j] - values[:, k]
        lo.append(int(np.minimum.reduceat(lower, starts).sum()))
        hi.append(int(np.maximum.reduceat(lower, starts).sum()))
    return dict(
        original=original,
        den=b["den"],
        reference=b["target"].tolist(),
        tests=tests,
        eligible=len(ix),
        variable=int(np.sum(np.diff(np.r_[starts, len(row)]) > 1)),
        possible_pairs=dict(low=lo, high=hi) if scope == "local" else None,
    ), cache
