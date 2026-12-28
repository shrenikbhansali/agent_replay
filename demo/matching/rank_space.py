"""Explicit rank constructions for one fixed set of correct and incorrect answers."""

import argparse
from collections import Counter
import json
from math import factorial
from pathlib import Path
import numpy as np

import champion as ch
import ppe

PLAN = "8bdaa033598eac467924f0f2bb95f82926ee9785079c3fab938b2935afa71334"
FREEZE = "99062c133a492b4190b0fdc5f76363f0a457e9204e713903833fbd33030039fc"


def candidates(b, step):
    """Columns are (row, low index, high index, individual recipient or -1)."""
    m = b["p"].shape[1]
    eye = np.eye(m, dtype=np.int64) * step
    # Center by the last model so a common change never affects the order.
    eye -= eye[:, [-1]]
    cols = []
    for i, ix in enumerate(np.split(np.arange(len(b["p"])), b["start"][1:])):
        p = b["p"][ix]
        p = p - p[:, [-1]]
        order = sorted(range(len(ix)), key=lambda j: (int(b["slots"][ix[j]]), j))
        unique = {}
        for j in order:
            unique.setdefault(tuple(p[j].tolist()), int(ix[j]))
        for base, j in unique.items():
            cols.append((i, j, j, -1))
            for k, alt in enumerate(eye + base):
                h = unique.get(tuple(alt.tolist()))
                if h is not None:
                    cols.append((i, j, h, k))
    return np.array(cols, dtype=np.int64).T


def feasible(a, low, high, seconds):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    n = a.shape[1]
    res = milp(
        np.zeros(n),
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csc_matrix(a), low, high),
        options={"presolve": True, "time_limit": float(seconds)},
    )
    if res.x is None:
        return None, int(res.status)
    x = np.rint(res.x).astype(np.int64)
    assert set(np.unique(x)).issubset({0, 1})
    z = a @ x
    assert np.all(low <= z) and np.all(z <= high)
    return np.flatnonzero(x), int(res.status)


def oneshot(b, step, seconds):
    """Find m-1 disjoint switches per model, all at the same tied origin."""
    from scipy.sparse import csr_matrix, vstack

    n, m = len(b["start"]), b["p"].shape[1]
    row, lo, hi, gain = candidates(b, step)
    cols = len(row)
    on = np.flatnonzero(gain >= 0)
    members = np.zeros((m, n), bool)
    members[gain[on], row[on]] = True
    tally = dict(
        proposals=cols,
        rows=int(members.any(0).sum()),
        per_model=members.sum(1).tolist(),
    )
    if members.any(0).sum() < m * (m - 1) or members.sum(1).min() < m - 1:
        return None, dict(**tally, search="too few individual switches")
    group = csr_matrix(
        (np.ones(cols, dtype=int), (row, np.arange(cols))), shape=(n, cols)
    )
    caps = csr_matrix((np.ones(len(on), dtype=int), (gain[on], on)), shape=(m, cols))
    p = b["p"][lo]
    dist = (p[:, :-1] - p[:, [-1]]).T
    a = vstack([group, caps, csr_matrix(dist)], format="csr")
    rhs = np.r_[np.ones(n, int), np.full(m, m - 1, int), np.zeros(m - 1, int)]
    chosen, status = feasible(a, rhs, rhs, seconds)
    print("independent search", tally, status, flush=True)
    if chosen is None:
        return None, dict(**tally, search="no certificate", status=status)
    assert np.array_equal(row[chosen], np.arange(n))
    base = lo[chosen]
    high = hi[chosen]
    model = gain[chosen]
    check(b, base, high, model, step)
    return (base, high, model), dict(
        **tally,
        search="certificate",
        status=status,
        step=step,
        strictly_ordered=factorial(m),
        switches=m * (m - 1),
    )


def check(b, base, high, model, step):
    m = b["p"].shape[1]
    z = b["p"][base].sum(0)
    assert np.ptp(z) == 0 and np.array_equal(b["rows"][base], b["rows"][high])
    assert Counter(model[model >= 0]) == Counter({j: m - 1 for j in range(m)})
    d = b["p"][high] - b["p"][base]
    assert np.array_equal(
        d - d.min(1, keepdims=True), step * (model[:, None] == np.arange(m))
    )


def realize(b, base, high, model, order):
    """The first index in order should score highest."""
    k = len(order)
    assert sorted(order) == list(range(k))
    out = base.copy()
    for pos, j in enumerate(order):
        adjustments = np.flatnonzero(model == j)[: k - 1 - pos]
        out[adjustments] = high[adjustments]
    val = b["p"][out].sum(0)
    assert np.all(np.diff(val[list(order)]) < 0)
    return out


def reverse(b, seconds):
    """Find an actual common test reversing the original total order."""
    from scipy.sparse import csr_matrix, vstack

    val = b["p"][b["original"]].sum(0)
    asc = np.argsort(-val, kind="stable")[::-1]
    d = -np.diff(b["p"][:, asc], axis=1)
    x, upper, proof = ch.lp(b, d, False)
    y = ch.integer(b, d, x, False)
    meta = dict(upper=upper, certificate=proof)
    if d[y].sum(0).min() < 1 and upper > 0:
        n = len(b["start"])
        group = csr_matrix(
            (np.ones(len(d), int), (b["rows"], np.arange(len(d)))), shape=(n, len(d))
        )
        a = vstack([group, csr_matrix(d.T)], format="csr")
        pos, status = feasible(
            a,
            np.ones(a.shape[0]),
            np.r_[np.ones(n), np.full(d.shape[1], np.inf)],
            seconds,
        )
        if pos is not None:
            y = pos
        meta.update(status=status)
    strictly = bool(d[y].sum(0).min() > 0)
    meta.update(strictly=strictly, best=ch.record(b, y))
    return y, meta


def solve(b, rule, seconds, try_all=True):
    m = b["p"].shape[1]
    ref = b["p"][b["original"]].sum(0)
    order = np.argsort(-ref, kind="stable")[::-1]
    top = ch.record(b, b["original"])
    out = dict(original=top, den=b["den"], rows=len(b["start"]))
    portfolio = {}
    if try_all:
        result, w = oneshot(b, 1 if rule == "official" else 2, seconds)
        out.update(switches=w)
        if result is not None:
            low, high, model = result
            rev = realize(b, low, high, model, order)
            w.update(
                low=ch.record(b, low),
                high=ch.record(b, high),
                recipient=ch.digest(model),
            )
            portfolio.update(low=low, high=high)
            assert len(set(model.tolist()) - {-1}) == m
            out.update(reversal=dict(strictly=True, best=ch.record(b, rev)))
        else:
            rev, lookup = reverse(b, seconds)
            out.update(reversal=lookup)
        portfolio.update(reversal=rev)
    cache = {k: v - b["start"] for k, v in portfolio.items()}
    if "low" in portfolio:
        cache.update(model=model)
    return out, cache


def run(root, output, task, rule, seconds):
    import scipy

    ch.check_plan()
    assert ppe.digest(ch.HERE.parents[1] / "prereg/v4_rank_space.md") == PLAN
    q = output / "champions" / "check.json"
    assert ppe.digest(q) == FREEZE
    slug = task + "_" + rule
    check = json.loads(q.read_bytes())["checked"][slug]
    assert check["source"] == ppe.digest(output / "champions" / (slug + ".json"))
    names, b = ch.problem(root, task, rule)
    frozen = json.loads((output / "champions" / (slug + ".json")).read_bytes())
    result, cache = solve(b, rule, seconds, check["excluded"] == 0)
    assert frozen["original"] == result["original"]
    result.update(
        plan=PLAN,
        freeze=FREEZE,
        names=names,
        task=task,
        rule=rule,
        search_program=ppe.digest(__file__),
        optimizer=ppe.digest(ch.__file__),
        scipy=scipy.__version__,
        exclusions=check["excluded"],
    )
    print(
        slug,
        "strict",
        result.get("reversal", {}).get("strictly"),
        "orders",
        result.get("switches", {}).get("strictly_ordered"),
        flush=True,
    )
    if cache:
        ch.store(root / "orders", slug, cache)
    file = output / "orders" / (slug + ".json")
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.is_file():
        assert json.loads(file.read_bytes()) == result
    else:
        file.write_text(
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("task", choices=(*ch.PANELS, "remaining"))
    cli.add_argument("--rule", choices=ch.MODES, default="official")
    cli.add_argument("--seconds", type=int, default=360)
    z = cli.parse_args()
    if z.task == "remaining":
        for name in ch.PANELS:
            if name not in ("gpqa", "ifeval"):
                run(z.root, z.output, name, z.rule, z.seconds)
    else:
        run(**vars(z))
