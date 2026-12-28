"""Seek fresh witnesses on a supplied judge grid. No fitted weights or responses included.

The supplied multipliers let us prune choices. They need not be optimal or
even useful for a different grid. Every found order is checked with integers.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack

import audit_joint as au
from audit_gpqa import require
import ppe


def problem(table, original):
    n = np.array([len(z) for z in table])
    rows = np.repeat(np.arange(len(table)), n)
    start = np.cumsum(n) - n
    grades = np.vstack(table)
    delta = grades[:, :19].copy()
    delta[:, 6:] -= original[rows, 6:19]
    return start, rows, delta


def check(table, old, idx, order, required):
    score = au.grouped(table, idx).sum(axis=0)
    require(np.array_equal(score[6:19], old.sum(0)[6:19]), "reference changed")
    gaps = -np.diff(score[np.asarray(order)])
    require((gaps >= required).all(), "gap not attained")
    return gaps.tolist()


def find(table, old, prepared, target, rule, proof, seconds):
    start, rows, delta = prepared
    order = proof["order"]
    required = np.full(5, target, dtype=np.int64)
    if rule == "lead":
        required[1:] = 1
    coef = au.multipliers(proof)
    weight = np.asarray(proof["gaps"], dtype=np.int64)
    den = weight.sum() if rule == "all" else weight[0]
    require(den > 0, "nonzero gap multiplier")
    objective = delta @ coef
    best = np.maximum.reduceat(objective, start)
    upper = int((best.sum() - (weight.sum() - den)) // den)
    slack = int(best.sum() - weight @ required)
    if slack < 0:
        return dict(upper=upper, result="excluded")
    penalty = best[rows] - objective
    # A preliminary small set for loose bounds, then the full feasible support.
    for limit in sorted(set((min(2 * int(den), slack), slack))):
        option = np.flatnonzero(penalty <= limit)
        n = len(option)
        row_sum = csr_matrix(
            (np.ones(n), (rows[option], np.arange(n))), shape=(len(table), n)
        )
        equality = np.r_[np.ones(len(table)), np.zeros(13)]
        bounds = Bounds(0, 1)
        changes = delta[option]
        gap = -np.diff(changes[:, order], axis=1)
        mat = vstack(
            [row_sum, csr_matrix(changes[:, 6:].T), csr_matrix(gap.T)], format="csc"
        )
        constraints = LinearConstraint(
            mat, np.r_[equality, required], np.r_[equality, np.full(5, np.inf)]
        )
        result = milp(
            np.zeros(n),
            integrality=1,
            bounds=bounds,
            constraints=constraints,
            options=dict(time_limit=float(seconds), presolve=True),
        )
        if result.x is None:
            continue
        selected = option[result.x > 0.5]
        require(
            np.array_equal(rows[selected], np.arange(len(table))), "one option per row"
        )
        gaps = check(table, old, selected - start, order, required)
        require(
            (gaps[0] if rule == "lead" else min(gaps)) <= upper,
            "inconsistent upper bound",
        )
        return dict(upper=upper, result="found", gaps=gaps)
    return dict(upper=upper, result="unresolved")


def run(task, rule, grid, cache, location, order=None, shard=None, seconds=10):
    record = json.loads((location / (task + "_records.json")).read_bytes())
    au.verify(task, record)
    weights = json.loads((location / "multipliers.json").read_bytes())[task][rule]
    require(len(weights) == 720, "weights")
    goal = record["cases"][rule]
    target = goal["target"]
    data, meta = ppe.load(cache, task)
    require(meta["models"][:13] == record["references"], "model order")
    table, original = au.tables(data, np.load(grid, allow_pickle=False))
    if not np.array_equal(
        au.blocks(original)[:, :6], np.asarray(record["baseline"])[:, :6]
    ):
        print(
            "Different scores on released tests. Reporting results on this new grid only."
        )
    prepared = problem(table, original)
    if shard is None:
        request = (
            goal["bound"]["order"]
            if order is None
            else ["ABCDEF".index(k) for k in order]
        )
        items = [au.ORDERS.tolist().index(request)]
    else:
        i, m = shard
        require(0 <= i < m <= 720, "invalid shard")
        items = range(i, 720, m)
    report = {}
    for j, k in enumerate(items):
        spec = dict(
            order=au.ORDERS[k].tolist(), gaps=weights[k][:5], controls=weights[k][5:]
        )
        report[k] = find(table, original, prepared, target, rule, spec, seconds)
        if j % 20 == 0:
            print("checked", j + 1, "of", len(items), k, report[k], flush=True)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("task", choices=au.TARGETS)
    p.add_argument("rule", choices=["all", "lead"])
    p.add_argument("cache", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parent)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--order", help="Any permutation of ABCDEF, first to last")
    which.add_argument(
        "--shard",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        help="Use 0 1 for all 720",
    )
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Keep Python assertions enabled")
    result = run(
        args.task,
        args.rule,
        args.grid,
        args.cache,
        args.folder,
        args.order,
        args.shard,
        args.seconds,
    )
    if args.report:
        with args.report.open("x") as f:
            json.dump(
                dict(task=args.task, rule=args.rule, checks=result), f, sort_keys=True
            )
    print(
        "Minimum upper bound in examined orders",
        min(x["upper"] for x in result.values()),
    )
    for name in ("found", "unresolved", "excluded"):
        print(name, sum(x["result"] == name for x in result.values()))


if __name__ == "__main__":
    main()
