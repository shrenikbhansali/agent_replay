"""Recompute selection, post-selection deletion and conditional refresh.

All calculations condition on the observed row. None of the proposals read
the outcomes on new pairs or any score of the competing model.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

import audit_gpqa as pairs
import feedback
import ppe
import rectangle


def optimal_cost(c):
    """Primal permutation, with an exact integer proof of optimality."""
    n = len(c)
    assert c.shape == (n, n) and c.dtype.kind in "iu"
    if n == 1:
        return int(c[0, 0])
    row, pi = linear_sum_assignment(c, maximize=True)
    assert np.array_equal(row, np.arange(n)) and sorted(pi) == list(range(n))
    hits = c[row, pi].astype(np.int64)
    w = c[:, pi].astype(np.int64) - hits
    # Dual potentials. No positive-weight directed cycle at an optimum.
    left = np.zeros(n, np.int64)
    for _ in range(n):
        y = np.maximum(left, (w + left).max(1))
        if np.array_equal(y, left):
            break
        left = y
    right = np.empty(n, np.int64)
    right[pi] = hits - left
    assert (left[:, None] + right >= c).all()
    assert left.sum() + right.sum() == hits.sum()
    return int(hits.sum())


def turnover(vectors, z, units):
    """Absolute counts, conditional on the law, averaging over all queried positions.

    Statistics also include rows on which a policy would keep the old file.
    The last index is a trigger type, in order always, win, miss.
    """
    L, m, h = z.shape
    u = np.array(vectors)
    c = (u[:, None] != u[None, :]).sum(-1)
    assert c.shape == (L, L) and np.diag(c).sum() == 0
    info = np.zeros((h, 3, 5), float)
    for k in range(m):
        triggers = np.stack([np.full((L, h), units), z[:, k], units - z[:, k]], -1)
        info[:, :, 0] += np.einsum("iab,i->ab", triggers, c.sum(1).astype(float)) / L
        info[:, :, 1] += triggers.sum(0) * ((L - 1) / L)
        for value in np.unique(u[:, k]):
            g = np.flatnonzero(u[:, k] == value)
            R = len(g)
            # Every test in the conditional class has the same bit law.
            q = triggers[g[0]]
            assert np.all(triggers[g] == q)
            # Check integer incoming masses for every final assignment, model and rule.
            incoming = (units - triggers[g]) * R + triggers[g].sum(0)
            assert np.all(incoming == units * R)
            cost = c[np.ix_(g, g)]
            info[:, :, 2] += q * (int(cost.sum()) / R)
            info[:, :, 3] += q * (R - 1)
            info[:, :, 4] += q * optimal_cost(cost)
    info /= L * m * units
    assert np.max(abs(info[:, 0] - info[:, 1] - info[:, 2])) < 1e-10
    np.testing.assert_allclose(info[:, 0] - info[0, 0], 0, atol=1e-11)
    assert np.all(info[:, :, 4] >= info[:, :, 2] - 1e-11)
    best = optimal_cost(c) / L
    assert info[0, 0, 4] <= best + 1e-12
    return info, best


def place(z, units, scalar=False):
    """Signed effects on each reported score, then their pairwise gaps."""
    L, m, h = z.shape
    assert m >= 2 and z.dtype.kind == "i"
    s = z.sum(1)
    a = z.transpose(1, 0, 2)
    center = L * a - a.sum(1, keepdims=True)

    def score(target, count):
        # Difference in E[reported] = sum over old tests of expected
        # change to a fresh draw times the old win-minus-miss probability.
        y = L * target - target.sum(1, keepdims=True)
        mass = 2 * a - units
        step = -(mass.transpose(0, 2, 1) @ y).sum(0)
        return step / (L * L * m * units * units * count)

    def difference(t):
        return t - np.diag(t)[:, None]

    focal = score(a, 1)
    rest = score(s[None] - a, m - 1)
    total = score(np.broadcast_to(s, a.shape), m)
    np.testing.assert_allclose(total * m, focal + (m - 1) * rest, atol=1e-11, rtol=0)
    num = (center.transpose(0, 2, 1) @ center).sum(0)
    np.testing.assert_allclose(
        focal, -2 * num / (m * units**2 * L**3), atol=1e-12, rtol=0
    )
    full = feedback.row(s, m * units)
    np.testing.assert_allclose(full[0][2] - full[0][1], total, atol=1e-12)
    baseline = full[1][0]
    assert np.diag(focal).max() < 1e-10
    if units == 1:
        assert difference(focal).min() > -1e-10
    if scalar:
        assert np.diag(rest).min() > -1e-10
    return dict(
        uniform=baseline,
        full=difference(total),
        focal=difference(focal),
        rest=difference(rest),
        historical_full=-np.diag(total),
        historical_focal=-np.diag(focal),
        historical_rest=-np.diag(rest),
    )


def one(good, bad, side, choices, targets=None):
    u = sorted(choices)
    certain = len(set(good)) == len(good)
    if targets is None:
        raise ValueError("supply per-display credits")
    points, units = targets
    q = points[np.arange(len(good)), np.array([[bad.index(b) for b in v] for v in u])]
    unrestricted = rectangle.uniform_attempts(bad, side)
    if units == 1:
        assert np.array_equal(q.sum(1), np.stack([choices[v] for v in u]))
    metrics = place(q, units, scalar=units == 1 and len(unrestricted) == len(u))
    if units == 1 and len(unrestricted) > len(u):
        all_q = points[
            np.arange(len(good)),
            np.array([[bad.index(b) for b in v] for v in unrestricted]),
        ]
        place(all_q, units, scalar=True)
    edits, maximum = turnover(u, q, units)
    return dict(
        decisions=metrics,
        change=edits,
        maximum=maximum,
        distinct=certain,
        unfiltered=len(unrestricted) == len(u),
    )


def describe(x):
    assert x.size and np.isfinite(x).all()
    return dict(
        minimum=float(x.min()),
        maximum=float(x.max()),
        mean=float(x.mean()),
        median=float(np.median(x)),
    )


def summary(bundle):
    values = bundle["decisions"]
    keep = bundle["change"]
    h = keep.shape[0]
    mask = ~np.eye(h, dtype=bool)
    by_policy = {}
    for i, k in enumerate(("always", "win", "miss")):
        data = keep[:, i]
        per = {}
        for j, q in enumerate(
            ("changed", "rows", "protected", "protected_rows", "optimal")
        ):
            per[q] = describe(data[:, j])
        per["retained"] = describe(data[:, 2] / data[:, 0])
        per["retained_rows"] = describe(data[:, 3] / data[:, 1])
        per["optim_ratio"] = describe(data[:, 4] / data[:, 0])
        by_policy[k] = per
    by_policy["optimal_always"] = float(bundle["maximum"])
    results = {}
    for k in ("full", "focal", "rest"):
        a = values[k]
        b = values["uniform"]
        left = b - a / 2
        right = b + a / 2
        discord = (np.minimum(left, right) < -1e-11) & (np.maximum(left, right) > 1e-11)
        results[k] = dict(
            n=int(mask.sum()),
            positive=int((a > 1e-11).sum()),
            negative=int((a < -1e-11).sum()),
            reversal=int(discord.sum()),
            clear=int((discord & (np.minimum(abs(left), abs(right)) > 0.001)).sum()),
            gap_pp=describe(100 * a[mask]),
            own_pp=describe(100 * values["historical_" + k]),
            effects=(100 * a).tolist(),
        )
    return dict(edits=by_policy, results=results)


def reduce(records):
    def avg(values):
        return np.mean(list(values), axis=0)

    return dict(
        change=avg(q["change"] for q in records),
        maximum=avg(q["maximum"] for q in records),
        decisions={
            k: avg(q["decisions"][k] for q in records) for k in records[0]["decisions"]
        },
    )


def panel(data, grid=None):
    rows = pairs.prepare(data)
    records = []
    for i, (good, bad, side, choices) in enumerate(rows):
        if grid is None:
            y = data["scores"][i, :, :13]
            pos = y[np.array(good)][:, None, :]
            neg = y[np.array(bad)][None, :, :]
            p = np.where(np.array(side)[:, None, None], pos > neg, pos >= neg).astype(
                np.int64
            )
            units = 1
        else:
            p = grid[i].sum(2).astype(np.int64)
            units = 4
        records.append(one(good, bad, side, choices, (p, units)))
    r = reduce(records)
    counts = dict(
        size=len(rows),
        distinct_good=sum(o["distinct"] for o in records),
        eligible=sum(o["unfiltered"] for o in records),
        own_positive=sum(
            int(o["decisions"]["historical_rest"].max() > 1e-11) for o in records
        ),
        own_positive_unfiltered=sum(
            int(o["decisions"]["historical_rest"].max() > 1e-11)
            for o in records
            if o["unfiltered"]
        ),
        any_negative=sum(int(o["decisions"]["rest"].min() < -1e-11) for o in records),
    )
    return r, dict(**counts, **summary(r))


def run(tasks, store, grid=None):
    out = {}
    records = []
    for t in tasks:
        r, x = panel(ppe.load(store, t)[0], None if grid is None else grid[t])
        out[t] = x
        records.append(r)
        print(t, x["results"]["rest"]["gap_pp"], flush=True)
    macro = summary(reduce(records))
    print("mean", macro["results"]["rest"]["gap_pp"])
    for k in ("always", "win", "miss"):
        print(k, macro["edits"][k]["retained"])
    return dict(tables=out, mean=macro)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("store", type=Path)
    cli.add_argument("--task", choices=(*ppe.TASKS, "all"), default="gpqa")
    cli.add_argument("--download", action="store_true")
    cli.add_argument("--save", type=Path)
    arg = cli.parse_args()
    tasks = ppe.TASKS if arg.task == "all" else (arg.task,)
    ppe.cache(arg.store, tasks, download=arg.download)
    info = run(tasks, arg.store)
    if arg.save:
        with arg.save.open("x") as out:
            json.dump(info, out, sort_keys=True, indent=2)
            out.write("\n")
