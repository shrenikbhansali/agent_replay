"""Tighten the finite budget curve for reversing an entire PPE assessment.

Use a Lagrangian bound to discard choices that alone exceed the proposed
budget. Search over what remains. No search failure is treated as a proof.
"""

import argparse
from pathlib import Path
import json
import numpy as np

import champion as ch
import check_champion as cc
import check_margins as checker
import margins
import ppe
import rank_space as ranks


def within(b, d, t, cap, proof, seconds):
    from scipy.sparse import csr_matrix, vstack

    n = len(b["start"])
    q = np.array(proof["multipliers"], dtype=np.int64)
    local = ch.SCALE * b["c"] - d @ q
    least = np.minimum.reduceat(local, b["start"])
    slack = cap * ch.SCALE - int(least.sum()) - t * sum(map(int, q))
    assert 0 <= slack == cap * ch.SCALE - proof["numerator"]
    possible = np.flatnonzero(local - least[b["rows"]] <= slack)
    codes = np.column_stack((b["rows"][possible], b["c"][possible], d[possible]))
    _, keep = np.unique(codes, axis=0, return_index=True)
    pool = possible[keep]
    assert len(np.unique(b["rows"][pool])) == n
    active = d[pool]
    g = csr_matrix(
        (np.ones(len(pool), int), (b["rows"][pool], np.arange(len(pool)))),
        shape=(n, len(pool)),
    )
    a = vstack(
        [g, csr_matrix(active.T), csr_matrix(b["c"][pool][None, :])], format="csr"
    )
    lo = np.r_[np.ones(n), np.full(d.shape[1], t), 0]
    hi = np.r_[np.ones(n), np.full(d.shape[1], np.inf), cap]
    ix, status = ranks.feasible(a, lo, hi, seconds)
    meta = dict(cap=cap, options=len(pool), status=status)
    if ix is None:
        return None, meta
    chosen = pool[ix]
    assert b["c"][chosen].sum() <= cap and int(d[chosen].sum(0).min()) >= t
    assert np.array_equal(b["rows"][chosen], np.arange(n))
    return chosen, meta


def run(root, output, rule, seconds):
    import scipy

    ch.check_plan()
    task = "gpqa"
    path = output / "margins" / ("gpqa_" + rule + ".json")
    plan = json.loads(path.read_bytes())
    assert (
        plan["plan"]
        == margins.PLAN
        == ppe.digest(ch.HERE.parents[1] / "prereg/v4_rank_margin.md")
    )
    assert plan["program"] == ppe.digest(margins.__file__)
    names, b = ch.problem(root, task, rule)
    rows, alternate, den = cc.matrices(root, task, rule)
    assert alternate == names and den == b["den"]
    base = ch.record(b, b["original"])
    order = np.argsort(-np.array(base["points"]), kind="stable")[::-1]
    d = -np.diff(b["p"][:, order], axis=1)
    closure = np.concatenate([m for m, _, _ in rows])[:, order]
    direct = closure[:, :-1] - closure[:, 1:]
    cost = (np.concatenate([e for _, _, e in rows]) != 0).astype(np.int64)
    starts = np.cumsum([0] + [len(m) for m, _, _ in rows[:-1]])
    assert np.array_equal(direct, d) and np.array_equal(cost, b["c"])
    target = plan["reverse"]
    with np.load(
        root / "margins" / ("gpqa_" + rule + ".npz"), allow_pickle=False
    ) as cached:
        first = cached["reverse_max"] + b["start"]
    assert ch.record(b, first) == target["witness"]
    bound = checker.certificate(direct, cost, starts, target["proof"])
    assert bound == target["upper"]
    archive = {}
    collected = {}
    for k in range(bound, 0, -1):
        if int(d[first].sum(0).min()) < k:
            other = margins.seek(b, d, k, seconds)
            if other is None:
                collected[str(k)] = dict(unknown=True)
                print(rule, k, "unresolved feasibility", flush=True)
                continue
            first = other
        info, selected = margins.cost(b, d, k, first)
        lower = checker.certificate(direct, cost, starts, info["dual"], k)
        assert lower == info["cost_lower"]
        tests = []
        for cap in range(lower, min(info["example"]["row_edits"], lower + 3)):
            val, meta = within(b, d, k, cap, info["dual"], seconds)
            tests.append(meta)
            if val is not None:
                selected = val
                break
        record = ch.record(b, selected)
        offsets = selected - b["start"]
        assert cc.details(rows, offsets, base["points"], den) == record
        v = np.array(record["points"])[order]
        assert (v[:-1] - v[1:] >= k).all() and record["row_edits"] >= lower
        archive["gap_" + str(k)] = offsets
        collected[str(k)] = dict(
            unknown=False,
            dual=info["dual"],
            lower=lower,
            witness=record,
            attempts=tests,
        )
        print(rule, k, lower, record["row_edits"], flush=True)
        first = selected
    result = dict(
        grid=collected,
        reference=ppe.digest(path),
        rule=rule,
        den=den,
        task=task,
        software=scipy.__version__,
        methods=[
            ppe.digest(z)
            for z in (
                __file__,
                cc.__file__,
                ch.__file__,
                checker.__file__,
                ranks.__file__,
            )
        ],
    )
    ch.store(root / "budget", "gpqa_" + rule, archive)
    file = output / "budget" / ("gpqa_" + rule + ".json")
    file.parent.mkdir(exist_ok=True, parents=True)
    if file.is_file():
        assert json.loads(file.read_bytes()) == result
    else:
        file.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("rule", choices=ch.MODES)
    cli.add_argument("--seconds", type=int, default=12)
    run(**vars(cli.parse_args()))
