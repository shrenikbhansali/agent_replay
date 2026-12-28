"""Optimize a necessary condition. A solver proposes weights, fractions prove the bound."""

import math
from fractions import Fraction as Q
import argparse
from pathlib import Path
import json

import numpy as np
import audit_gpqa
import dependence
import ppe


def table(root, task):
    data, meta = ppe.load(root, task)
    rows = audit_gpqa.prepare(data)
    choices = [np.stack([v[x] for x in sorted(v)]) for _, _, _, v in rows]
    scores = sum(v[old] for _, old, _, v in rows)
    order = np.argsort(-scores, kind="stable")
    lead, runner = map(int, order[:2])
    assert scores[lead] > scores[runner]
    return dict(
        leader=lead,
        runner=runner,
        decisions=scores.tolist(),
        names=meta["models"][:13],
        rows=len(rows),
        task=task,
    ), choices


def gaps(tables, target):
    return [x[:, target : target + 1] - x for x in tables]


def margins(n):
    return [1, math.ceil(n / 40), math.ceil(n / 20), math.ceil(n / 10)]


def solve(views, target, k, options=None):
    from scipy.sparse import csr_matrix, hstack
    from scipy.optimize import linprog

    others = [i for i in range(views[0].shape[1]) if i != target]
    v = np.vstack(views)[:, others]
    sizes = np.array(list(map(len, views)))
    n = len(sizes)
    t = int(sum(sizes))
    a = csr_matrix(
        (np.ones(t), (np.repeat(np.arange(n), sizes), np.arange(t))), shape=(n, t)
    )
    eq = hstack([a, -np.ones((n, 1))], format="csr")
    ineq = csr_matrix(np.column_stack((-v.T, k * np.ones(len(others)))))
    cap = np.r_[np.repeat(1 / sizes, sizes), 1.0]
    fit = linprog(
        np.r_[np.zeros(t), -1.0],
        A_ub=ineq,
        b_ub=np.zeros(len(others)),
        A_eq=eq,
        b_eq=np.zeros(n),
        bounds=np.column_stack((np.zeros(t + 1), cap)),
        method="highs",
        options=options,
    )
    assert fit.success, fit.message
    alpha = np.zeros(len(others) + 1)
    alpha[others] = np.maximum(-fit.ineqlin.marginals, 0.0)
    if not alpha.any():
        alpha[others[0]] = 1.0
    return fit.x[-1], alpha / alpha.sum(), np.split(fit.x[:-1], np.cumsum(sizes)[:-1])


def integral(alpha, maxden=1000000):
    weights = [Q(float(x)).limit_denominator(maxden) for x in alpha]
    mult = math.lcm(*(r.denominator for r in weights))
    whole = [int(r * mult) for r in weights]
    g = math.gcd(*whole)
    return [x // g for x in whole]


def upper(views, weights, k):
    assert all(type(v) == int and v >= 0 for v in weights) and sum(weights) > 0
    if sum(weights) * max([k, 5]) < 2**62:
        x = [(v @ np.array(weights, dtype=np.int64)).tolist() for v in views]
    else:
        x = [
            [sum(int(z) * a for z, a in zip(r, weights, strict=True)) for r in v]
            for v in views
        ]
    return dependence.upper(x, sum(weights) * k)


def certificate(views, target, k, a):
    p, w, _ = solve(views, target, k)
    attempts = [
        (upper(views, y, k), y)
        for y in (integral(w), integral(w, 200), integral(w, 16))
    ]
    for j in set([a, *np.flatnonzero(w).tolist()]):
        weights = [int(i == j) for i in range(len(w))]
        attempts.append((upper(views, weights, k), weights))
    best, weights = min(attempts, key=lambda u: (u[0], sum(u[1])))
    assert weights[target] == 0
    assert float(best) >= p - 1e-7
    return dict(k=k, weights=weights, upper=str(best), lp=float(p))


def report(root, task, all_models=False):
    info, mat = table(root, task)
    target = info["runner"]
    result = {}
    for j in range(13) if all_models else [target]:
        if j == info["leader"]:
            continue
        v = gaps(mat, j)
        cols = []
        for k in margins(len(v)) if j == target else [1]:
            item = certificate(v, j, k, info["leader"])
            print(
                task,
                j,
                k,
                item["upper"],
                round(item["lp"], 6),
                [f"{i}x{n}" for i, n in enumerate(item["weights"]) if n],
                flush=True,
            )
            cols.append(item)
        result[str(j)] = cols
    return dict(info=info, certificates=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--task", choices=ppe.TASKS)
    p.add_argument("--all", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    rec = {t: report(a.root, t, a.all) for t in ([a.task] if a.task else ppe.TASKS)}
    if not a.check:
        a.output.write_text(
            json.dumps(rec, indent=2, sort_keys=True) + "\n"
        ) if not a.output.exists() else None
    old = json.loads(a.output.read_bytes())
    for z in (rec, old):
        for t in z.values():
            for v in t["certificates"].values():
                for r in v:
                    r.pop("lp")
    assert old == rec
