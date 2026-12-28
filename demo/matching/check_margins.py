"""Finite integer verification of ordered and single-leader gaps without optimization."""

from fractions import Fraction
import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
import ppe
import check_champion as cc

HERE = Path(__file__).resolve().parent


def certificate(d, cost, first, proof, threshold=None):
    m = proof["multipliers"]
    assert len(m) == d.shape[1] and all(type(q) is int and q >= 0 for q in m)
    s = sum(m)
    assert int(np.abs(d).max()) * s + 10**9 < 2**62
    scores = d @ np.asarray(m, dtype=np.int64)
    if threshold is None:
        assert s > 0
        z = sum(map(int, np.maximum.reduceat(scores, first)))
        den = s
        out = z // den
    else:
        den = 10**9
        z = threshold * s + sum(
            map(int, np.minimum.reduceat(cost * den - scores, first))
        )
        out = ceil(Fraction(z, den))
    assert z == proof["numerator"] and den == proof["denominator"]
    return out


def check_table(rows, order, den, cache, record, label, leader=None):
    n = len(rows)
    p = np.concatenate([x for x, _, _ in rows])
    cost = (np.concatenate([e for _, _, e in rows]) != 0).astype(np.int64)
    baseline = sum(x[i] for x, i, _ in rows).tolist()
    lengths = [len(x) for x, _, _ in rows]
    first = np.r_[0, np.cumsum(lengths)[:-1]]
    if leader is None:
        assert sorted(order) == list(range(len(baseline)))
        d = np.column_stack(
            [p[:, a] - p[:, b] for a, b in zip(order[:-1], order[1:], strict=True)]
        )
    else:
        d = np.column_stack(
            [p[:, leader] - p[:, k] for k in range(len(baseline)) if leader != k]
        )
    proof = certificate(d, cost, first, record["proof"])
    assert proof == record["upper"]
    used = set()

    def witness(key, source):
        used.add(key)
        local = cache[key]
        assert local.shape == (n,) and np.issubdtype(local.dtype, np.integer)
        res = cc.details(rows, local, baseline, den)
        v = int(d[first + local].sum(0).min())
        assert res == {k: u for k, u in source.items() if k != "gap"}
        assert v <= proof
        return v, res["row_edits"]

    if label.startswith("sample_"):
        lower, _ = witness(label, record["witness"])
        assert lower == record["lower"]
        return used
    value, _ = witness(label + "_max", record["witness"])
    assert value == record["lower"]
    targets = {"strict": 1}
    for bp in (10, 25, 50, 100, 200, 500):
        if leader is None and bp > 100:
            break
        targets["bp" + str(bp)] = ceil(Fraction(bp * den, 10000))
    assert set(targets) == set(record["targets"])
    for a, t in targets.items():
        x = record["targets"][a]
        assert x["required"] == t
        if x["status"] == "feasible":
            v, edits = witness(label + "_" + a, x["example"])
            assert v == x["example"]["gap"] >= t
            assert edits >= x["cost_lower"] == certificate(d, cost, first, x["dual"], t)
        elif x["status"] == "excluded":
            assert proof < t
        else:
            assert x["status"] == "unresolved" and value < t <= proof
    return used


def check(root, output, task, rule):
    slug = task + "_" + rule
    source = output / "margins" / (slug + ".json")
    data = json.loads(source.read_bytes())
    assert data["reference"] == ppe.digest(output / "champions" / (slug + ".json"))
    assert data["program"] == ppe.digest(HERE / "margins.py")
    assert data["plan"] == ppe.digest(HERE.parents[1] / "prereg/v4_rank_margin.md")
    assert data["support"] == [
        ppe.digest(HERE / (k + ".py")) for k in ("champion", "ppe", "rank_space")
    ]
    rows, names, den = cc.matrices(root, task, rule)
    assert (
        data["names"] == names
        and data["den"] == den
        and data["task"] == task
        and data["rule"] == rule
    )
    val = sum(x[i] for x, i, _ in rows).tolist()
    assert val.count(max(val)) == 1
    best = val.index(max(val))
    order = sorted(range(len(val)), key=lambda k: (val[k], -k))
    with np.load(root / "margins" / (slug + ".npz"), allow_pickle=False) as cache:
        used = check_table(rows, order, den, cache, data["reverse"], "reverse")
        for j, cell in enumerate(data["winners"]):
            used.update(
                check_table(rows, None, den, cache, cell, "leader_" + str(j), j)
            )
        if task == "gpqa":
            assert data["seed"] == 221149 and len(data["permutations"]) == 128
            rng = np.random.Generator(np.random.PCG64(221149))
            for k, x in enumerate(data["permutations"]):
                order = rng.permutation(len(val)).tolist()
                assert x["order"] == order
                used.update(check_table(rows, order, den, cache, x, "sample_" + str(k)))
        assert set(cache) == used
    assert len(data["winners"]) == len(names)
    assert set(data["headlines"]) == set(data["winners"][0]["targets"])
    for name, q in data["headlines"].items():
        cells = [x["targets"][name] for x in data["winners"]]
        assert all(v["required"] == q["needed"] for v in cells)
        assert q["feasible"] == [
            i for i, x in enumerate(cells) if x["status"] == "feasible"
        ]
        assert q["possible"] == [
            i for i, x in enumerate(cells) if x["status"] != "excluded"
        ]
        if set(q["feasible"]) - {best}:
            assert (q["edit_upper"], q["challenger"]) == min(
                (cells[j]["example"]["row_edits"], j)
                for j in q["feasible"]
                if j != best
            )
        else:
            assert "edit_upper" not in q
        if set(q["possible"]) - {best}:
            assert q["edit_lower"] == min(
                cells[j].get("cost_lower", 0) for j in q["possible"] if j != best
            )
        else:
            assert "edit_lower" not in q
    print(slug, "witnesses", len(used), "ok", flush=True)
    return dict(checked=len(used), source=ppe.digest(source))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--partial", action="store_true")
    q = cli.parse_args()
    results = {}
    for rule in ("official", "half"):
        for tag in ("gpqa", "ifeval", "macro", "mmlu_pro", "math", "mbpp_plus"):
            key = tag + "_" + rule
            if q.partial and not (q.output / "margins" / (key + ".json")).exists():
                continue
            results[key] = check(q.root, q.output, tag, rule)
    if not q.partial:
        rec = dict(
            checker=ppe.digest(__file__),
            auditor=ppe.digest(cc.__file__),
            results=results,
        )
        out = q.output / "margins" / "check.json"
        if out.is_file():
            assert json.loads(out.read_bytes()) == rec
        else:
            out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
