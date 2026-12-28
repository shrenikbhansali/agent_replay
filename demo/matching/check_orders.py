"""Independent integer verification of certificates covering arbitrary total orders."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import factorial
from pathlib import Path

import numpy as np

import check_champion as cc
import ppe

HERE = Path(__file__).resolve().parent


def inspect(rows, names, den, document, cache):
    n, m = len(rows), len(names)
    assert (
        document["names"] == names and document["den"] == den and document["rows"] == n
    )
    original = [o for _, o, _ in rows]
    before = sum(p[o] for p, o, e in rows).tolist()
    assert cc.details(rows, original, before, den) == document["original"]
    ties = sum(before[i] == before[j] for j in range(m) for i in range(j))
    assert set(cache).issubset({"reversal", "low", "high", "model"})
    record = document["reversal"]
    viewed = cc.details(rows, cache["reversal"], before, den)
    assert record["best"] == viewed
    desc = sorted(range(m), key=lambda j: -before[j])
    points = [viewed["points"][j] for j in desc]
    margins = [b - a for a, b in zip(points[:-1], points[1:], strict=True)]
    assert record["strictly"] == (min(margins) > 0)
    if "upper" in record:
        proof = record["certificate"]
        z = proof["multipliers"]
        assert len(z) == m - 1 and min(z) >= 0 and sum(z) > 0
        # The generator indexes adjacent margins from the last model back to the first.
        w = list(reversed(z))
        weighted = sum(
            max(
                sum(
                    v * (int(p[b]) - int(p[a]))
                    for v, a, b in zip(w, desc[:-1], desc[1:], strict=True)
                )
                for p in options
            )
            for options, _, _ in rows
        )
        assert proof["numerator"] == weighted and proof["denominator"] == sum(w)
        assert min(margins) <= record["upper"] == weighted // sum(w)
    result = dict(
        ties=ties, reversed=viewed["flips"], strict_reversal=record["strictly"]
    )
    if "low" not in cache:
        assert "strictly_ordered" not in document["switches"]
        assert set(cache) == {"reversal"}
        return result
    cert = document["switches"]
    base = cc.details(rows, cache["low"], before, den)
    top = cc.details(rows, cache["high"], before, den)
    assert cert["low"] == base and cert["high"] == top
    assert len(set(base["points"])) == len(set(top["points"])) == 1
    assert (
        cert["step"] > 0
        and record["strictly"]
        and viewed["flips"] + ties == m * (m - 1) // 2
    )
    owners = cache["model"].tolist()
    assert len(owners) == n
    assert (
        sha256(np.array(owners, dtype="<i8").tobytes()).hexdigest() == cert["recipient"]
    )
    by_model = defaultdict(set)
    shifts = []
    for i, ((table, _, _), lo, hi, j) in enumerate(
        zip(rows, cache["low"], cache["high"], owners, strict=True)
    ):
        assert -1 <= j < m
        if j == -1:
            assert hi == lo
        else:
            by_model[j].add(i)
            shift = (table[hi] - table[lo]).tolist()
            shift[j] -= cert["step"]
            assert len(set(shift)) == 1
            shifts.append(shift[0])
    assert set(by_model) == set(range(m)) and {len(u) for u in by_model.values()} == {
        m - 1
    }
    assert len(set.union(*by_model.values())) == cert["switches"] == m * (m - 1)
    assert cert["strictly_ordered"] == factorial(m)
    assert set(margins) == {cert["step"]}
    # In addition to the proof, stress-test all prefix lengths of each switch list.
    lists = [sorted(by_model[k]) for k in range(m)]
    rng = np.random.default_rng(19334)
    for _ in range(64):
        ranks = rng.permutation(m)
        idx = cache["low"].copy()
        for j, a in enumerate(lists):
            idx[a[: ranks[j]]] = cache["high"][a[: ranks[j]]]
        scores = sum(p[v] for (p, _, _), v in zip(rows, idx, strict=True))
        assert len(set((scores - ranks * cert["step"]).tolist())) == 1
    return dict(
        **result,
        orders=factorial(m),
        step=cert["step"],
        nonzero_shifts=sum(z != 0 for z in shifts),
        swaps=cert["switches"],
        stress=64,
    )


def read(root, output, task, rule):
    slug = task + "_" + rule
    source = output / "orders" / (slug + ".json")
    data = json.loads(source.read_bytes())
    assert data["search_program"] == ppe.digest(HERE / "rank_space.py")
    assert data["optimizer"] == ppe.digest(HERE / "champion.py")
    assert data["plan"] == ppe.digest(HERE.parents[1] / "prereg/v4_rank_space.md")
    q = output / "champions" / "check.json"
    assert ppe.digest(q) == data["freeze"]
    check = json.loads(q.read_bytes())["checked"][slug]
    assert check["source"] == ppe.digest(output / "champions" / (slug + ".json"))
    assert data["task"] == task and data["rule"] == rule
    assert data["exclusions"] == check["excluded"]
    if check["excluded"]:
        assert "reversal" not in data
        return dict(excluded=check["excluded"], source=ppe.digest(source))
    with np.load(root / "orders" / (slug + ".npz"), allow_pickle=False) as arrays:
        results = inspect(*cc.matrices(root, task, rule), data, arrays)
    print(slug, results, flush=True)
    return dict(**results, source=ppe.digest(source))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--task", choices=(*ppe.TASKS, "macro", "all"), default="all")
    cli.add_argument("--rule", choices=("official", "half", "all"), default="all")
    args = cli.parse_args()
    results = {}
    for rule in ("official", "half") if args.rule == "all" else [args.rule]:
        for t in (*ppe.TASKS, "macro") if args.task == "all" else [args.task]:
            results[t + "_" + rule] = read(args.root, args.output, t, rule)
    if args.task == args.rule == "all":
        verified = dict(
            results=results,
            checker=ppe.digest(__file__),
            matrices=ppe.digest(cc.__file__),
        )
        file = args.output / "orders" / "check.json"
        if file.is_file():
            assert json.loads(file.read_bytes()) == verified
        else:
            file.write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n")
