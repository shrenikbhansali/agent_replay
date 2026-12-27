"""Sharp finite-bank bounds for paired success, failure and conflicting order effects.

Bits for each writer are solo success, success with the passing proposal in
the training-favored position, and success with it in the other position.
Keep strata separate and add endpoints. An observation is a single conflict.
"""

from fractions import Fraction
from itertools import combinations, product
from math import lcm
from functools import lru_cache
import warnings

import numpy as np

BITS = np.array([[int(c) for c in f"{i:06b}"] for i in range(64)], int)
POS, REV = int("110110", 2), int("101101", 2)
P = np.arange(64) == POS
R = np.arange(64) == REV
NET = P.astype(int) - R.astype(int)
LABELS = ("margins", "triples", "joint_solo", "pairwise", "condition")
MODE = ("positive", "net")
PAIRS = tuple(f"{a}{b}" for a, b in product("SGB", repeat=2))


def checked(x):
    x = np.asarray(x)
    if x.shape != (64,) or not np.issubdtype(x.dtype, np.integer) or (x < 0).any():
        raise ValueError("Expected 64 nonnegative integer pattern counts.")
    return x.astype(int)


def encode(x):
    bits = np.asarray(x)
    if bits.ndim != 2 or bits.shape[1] != 6 or not np.isin(bits, (0, 1)).all():
        raise ValueError("Expected one six-bit success pattern per row.")
    return np.bincount(bits.astype(int) @ (2 ** np.arange(5, -1, -1)), minlength=64)


def sparse(hist):
    return {f"{i:06b}": int(v) for i, v in enumerate(checked(hist)) if v}


def expand(counts):
    if any(
        k not in {f"{i:06b}" for i in range(64)} or type(v) != int or v < 0 for k, v in counts.items()
    ):
        raise ValueError("Counts must have six-bit keys and nonnegative integer values.")
    return np.array([counts.get(f"{i:06b}", 0) for i in range(64)], int)


def couple(n, plus, minus):
    p, q = map(int, plus)
    r, s = map(int, minus)
    if min(p, q, r, s) < 0 or max(p + r, q + s) > n:
        raise ValueError("Invalid disjoint positive and reverse counts.")
    return dict(
        positive=[max(0, p + q - n), min(p, q)],
        net=[max(-min(r, s), p + q - n), min(min(p, q), n - r - s)],
    )


def separate(hist, level):
    """Exact without a solver. With joint solo size fixed, allocate that subset first."""
    x = checked(hist).reshape(8, 8)
    if level == "condition":
        x = x[4:, 4:]
        p = [x[2, :].sum(), x[:, 2].sum()]
        r = [x[1, :].sum(), x[:, 1].sum()]
        return couple(int(x.sum()), p, r)
    p = np.array([x[6, :].sum(), x[:, 6].sum()])
    r = np.array([x[5, :].sum(), x[:, 5].sum()])
    if level == "triples":
        return couple(int(x.sum()), p, r)
    if level != "joint_solo":
        raise ValueError(level)
    joint = int(x[4:, 4:].sum())
    outside = np.array([x[4:, :4].sum(), x[:4, 4:].sum()])
    # To minimize the net, fill the joint subgroup in reverse/other/positive order.
    lower = couple(joint, np.maximum(0, p - outside), np.minimum(joint, r))
    upper = couple(joint, np.minimum(joint, p), np.maximum(0, r - outside))
    return {k: [lower[k][0], upper[k][1]] for k in MODE}


@lru_cache(maxsize=None)
def design(level):
    rows = [np.ones(64, int), *BITS.T]
    if level == "margins":
        return np.stack(rows)
    if level not in LABELS and level not in PAIRS:
        raise ValueError(level)
    for i in (0, 3):
        triple = BITS[:, i : i + 3]
        for bits in combinations(triple.T, 2):
            rows.append(bits[0] * bits[1])
        rows.append(triple.prod(1))
    if level in PAIRS:
        i, j = ["SGB".index(c) for c in level]
        rows.append(BITS[:, i] * BITS[:, 3 + j])
    if level in ("joint_solo", "condition"):
        rows.append(BITS[:, 0] * BITS[:, 3])
    if level == "pairwise":
        rows.extend(BITS[:, i] * BITS[:, j] for i in (0, 1, 2) for j in (3, 4, 5))
    if level == "condition":
        for i in (1, 4):
            for group in ([i], [i + 1], [i, i + 1]):
                rows.append((BITS[:, 0] * BITS[:, 3]) * BITS[:, group].prod(1))
    return np.stack(rows)


def optimize(hist, level):
    """Integral endpoints and realizing tables. All constraints rechecked in integers."""
    from scipy.optimize import milp, LinearConstraint

    x = checked(hist)
    a = design(level)
    b = a @ x
    # Unobserved combinations are excluded only when logically forced by margins.
    viable = np.all((a == 0) | (b[:, None] > 0), axis=0) & np.all(
        (a == 1) | (b[:, None] < x.sum()), axis=0
    )
    assert not np.any(x[~viable])
    proofs = {}
    endpoints = {}
    for label, c in (("positive", P.astype(int)), ("net", NET)):
        vals = []
        tables = []
        for sign in (1, -1):
            if x.sum() == 0 or not np.any(c[viable]):
                y = x
            else:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="(Unrecognized options detected|Unknown solver options).*threads.*",
                    )
                    res = milp(
                        sign * c[viable],
                        integrality=1,
                        constraints=LinearConstraint(a[:, viable], b, b),
                        options={"mip_rel_gap": 0.0, "threads": 1},
                    )
                if not res.success:
                    raise RuntimeError(res.message)
                y = np.zeros_like(x)
                y[viable] = np.rint(res.x).astype(int)
                assert np.max(np.abs(y[viable] - res.x)) < 1e-6 and (y >= 0).all()
                assert abs(sign * (c @ y) - res.fun) < 1e-6
                # The integer objective and the MIP lower bound certify this integer endpoint.
                assert res.fun - 1 + 1e-6 < res.mip_dual_bound <= res.fun + 1e-6
            assert np.array_equal(a @ y, b)
            vals.append(int(c @ y))
            tables.append(sparse(y))
        assert vals[0] <= int(c @ x) <= vals[1]
        endpoints[label] = vals
        proofs[label] = tables
    return endpoints, proofs


def certificates(hist, level, expected):
    """An independent LP relaxation. Verify its dual by integer arithmetic.

    A certificate suffices even when the optimum is fractional if rounding
    the bound up matches the value of the feasible integer witness.
    """
    from scipy.optimize import linprog

    x = checked(hist)
    a = design(level)
    b = a @ x
    out = {}
    for label, c in (("positive", P.astype(int)), ("net", NET)):
        enc = []
        for i, sign in enumerate((1, -1)):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="(Unrecognized options detected|Unknown solver options).*threads.*",
                )
                r = linprog(sign * c, A_eq=a, b_eq=b, method="highs-ds", options={"threads": 1})
            assert r.success
            fractions = [Fraction(float(y)).limit_denominator(512) for y in r.eqlin.marginals]
            den = lcm(*[f.denominator for f in fractions])
            num = np.array([int(f * den) for f in fractions])
            assert np.max(np.abs(num)) < 100000 and den < 100000
            assert (num @ a <= sign * c * den).all()
            assert -(int(-num @ b) // den) == sign * expected[label][i], (level, label, i)
            enc.append([den, {str(j): int(v) for j, v in enumerate(num) if v}])
        out[label] = enc
    return out


def informative(hist):
    x = checked(hist)
    bounds = {}
    witnesses = {}
    dual = {}
    for k in (*LABELS, *PAIRS):
        bounds[k], witnesses[k] = optimize(x, k)
        dual[k] = certificates(x, k, bounds[k])
        if k in ("triples", "joint_solo", "condition"):
            assert bounds[k] == separate(x, k)
    assert bounds["joint_solo"] == bounds["SS"]
    for k, c in (("positive", P.astype(int)), ("net", NET)):
        actual = int(c @ x)
        assert all(r[k][0] <= actual <= r[k][1] for r in bounds.values())
        for a, b in zip(LABELS[:3], LABELS[1:4]):
            assert bounds[a][k][0] <= bounds[b][k][0] <= bounds[b][k][1] <= bounds[a][k][1]
    return dict(n=int(x.sum()), observed=sparse(x), bounds=bounds, proofs=witnesses, dual=dual)
