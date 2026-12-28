"""Exact upper bounds for the two worst-ranking questions with fixed reference scores.
A continuous solver proposes the multipliers. All stored bounds are integer certificates.
"""

import numpy as np
from itertools import permutations
from math import factorial
from scipy.sparse import csr_matrix, vstack
from scipy.optimize import linprog

from fixed_scores import residual


def objectives(m):
    return dict(lead=np.eye(m - 1, dtype=int)[0], all=np.ones(m - 1, dtype=int))


def bounds(b):
    ix, row, starts, r = residual(b, "aggregate")
    p = b["p"][ix]
    assert p.shape[1] == 6
    n, cols = len(starts), len(row)
    groups = csr_matrix((np.ones(cols), (row, np.arange(cols))), shape=(n, cols + 1))
    eq = vstack([groups, csr_matrix(np.column_stack((r.T, np.zeros(r.shape[1]))))])
    costs = np.r_[np.zeros(cols), -1.0]
    rhs = np.r_[np.ones(n), np.zeros(r.shape[1])]
    limits = [(0, None)] * cols + [(None, None)]
    # All reference constraints are equalities with unrestricted multipliers.
    settings = objectives(p.shape[1])
    out = {k: [] for k in settings}
    orders = list(permutations(range(p.shape[1])))
    for index, order in enumerate(orders):
        d = -np.diff(p[:, order], axis=1)
        for rule, weight in settings.items():
            base = 1 - weight
            sol = linprog(
                costs,
                A_ub=csr_matrix(np.column_stack((-d.T, weight))),
                b_ub=-base,
                A_eq=eq,
                b_eq=rhs,
                bounds=limits,
                method="highs-ds",
            )
            if not sol.success:
                raise ValueError(sol.message)
            scale = 10**9
            w = np.rint(np.maximum(0, -sol.ineqlin.marginals) * scale).astype(np.int64)
            z = np.rint(sol.eqlin.marginals[n:] * scale).astype(np.int64)
            assert abs(int(w @ weight) - scale) < 10
            assert (
                int(abs(z).sum()) * int(abs(r).max())
                + int(w.sum()) * (int(abs(d).max()) + 1)
            ) * (n + 1) < 2**61
            top = int(np.maximum.reduceat(d @ w + r @ z, starts).sum()) - int(w @ base)
            den = int(w @ weight)
            assert abs(top / den + sol.fun) < 1e-3
            out[rule].append(
                dict(
                    order=list(order),
                    gaps=w.tolist(),
                    controls=z.tolist(),
                    numerator=top,
                    denominator=den,
                    upper=top // den,
                )
            )
        if (index + 1) % 120 == 0:
            print(
                index + 1,
                {k: min(c["upper"] for c in v) for k, v in out.items()},
                flush=True,
            )
    return out


def verify(rows, refs, doc):
    """Work directly with independent integer counts in each question.

    The sum of rowwise maxima bounds every common test. The contributions
    of the fixed reference scores add up to zero for every legal test.
    """
    m = rows[0][0].shape[1]
    assert set(doc) == {"all", "lead"}
    results = {}
    gaps = np.concatenate([r for r, i, a in rows], axis=0).astype(np.int64)
    c = np.concatenate([r - r[i] for r, i, a in refs], axis=0).astype(np.int64)
    starts = np.cumsum([0] + [len(r) for r, i, a in rows[:-1]])
    for kind, records in doc.items():
        assert len(records) == factorial(m)
        assert [tuple(v["order"]) for v in records] == list(permutations(range(m)))
        high = []
        for ex in records:
            w, z = ex["gaps"], ex["controls"]
            assert len(w) == m - 1 and min(w) >= 0 and len(z) == c.shape[1]
            assert all(type(x) == int and abs(x) < 10**13 for x in w + z)
            order = ex["order"]
            a = [0] * m
            for i, v in enumerate(w):
                a[order[i]] += v
                a[order[i + 1]] -= v
            den = w[0] if kind == "lead" else sum(w)
            fixed = sum(w) - den
            assert den == ex["denominator"] > 0
            assert (
                max(map(abs, a)) * m * int(abs(gaps).max())
                + sum(map(abs, z)) * int(abs(c).max())
            ) * len(rows) < 2**62
            totals = gaps @ a + c @ z
            value = int(np.maximum.reduceat(totals, starts).sum()) - fixed
            assert value == ex["numerator"] and value // den == ex["upper"]
            high.append(value // den)
        results[kind] = dict(
            n=len(records),
            min=min(high),
            max=max(high),
            blocked=sum(x < 1 for x in high),
            worst=records[high.index(min(high))]["order"],
        )
    return results
