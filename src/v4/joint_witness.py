"""Find and recheck integral calibrated tests for the worst-order guarantee."""

import argparse
from itertools import permutations
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import reference_totals as ref, joint_bounds as jb
import anchored
import champion as ch
import check_champion as cc
import fixed_scores as fs
import ranking_witness as rw

LOCAL = ref.d.LOCAL / "margins6"
OUT = ref.ROOT / "margins"


def restore(stem):
    where = LOCAL / (stem + ".npz")
    if not where.exists():
        return {}
    with np.load(where, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def study(task, rule, margin, part, check, seconds, shards, hard):
    assert sha256_file(ref.d.ROOT / "prereg/v4_joint_margins.md") == jb.PLAN
    (rows, models, den), (refs, names, scale) = ref.tables(task)
    b = anchored.aligned(rows, refs, models)
    proof = ref.ROOT / f"{task}_upper.json"
    doc = load_json(proof)
    assert (
        doc["protocol"] == jb.PLAN
        and doc["grid"] == ref.GRID
        and doc["models"] == models
    )
    assert doc["den"] == den and doc["reference"] == b["target"].tolist()
    assert doc["reference_labels"] == names and doc["reference_den"] == scale
    assert doc["leaders"] == ref.LEADERS
    order = doc["bounds"][rule]
    assert [tuple(e["order"]) for e in order] == list(permutations(range(6)))
    cap = min(x["upper"] for x in order)
    assert cap >= 1 and 0 <= margin <= cap and seconds >= 1 and 720 % shards == 0
    margin = margin or cap
    code = [
        sha256_file(s)
        for s in (
            __file__,
            rw.__file__,
            jb.rb.__file__,
            fs.__file__,
            cc.__file__,
            ch.__file__,
            anchored.__file__,
            ref.__file__,
        )
    ]
    name = f"{task}_{rule}_{margin}_{shards}"
    ranked = sorted(
        range(720), key=lambda i: order[i]["numerator"] / order[i]["denominator"]
    )
    if hard:
        assert part == 0 and hard <= 720
        name += "_hard" + str(hard)
    tests = {}
    missing = []
    for s in range(shards) if part == -1 else [part]:
        assert 0 <= s < shards
        stem = f"{name}_{s}"
        items = ranked[:hard] if hard else ranked[s::shards]
        previous = restore(stem)
        assert set(previous).issubset({str(i) for i in items})
        found = {}
        for number, i in enumerate(items):
            bound = order[i]
            y = previous.get(str(i))
            if y is None and not check and part != -1:
                y, status = rw.select(b, rule, bound, margin, seconds)
                if y is None:
                    print("miss", i, bound["upper"], status, flush=True)
            if y is None:
                missing.append(i)
                continue
            audit = rw.inspect(rows, refs, b, y, rule, bound["order"], margin)
            assert i not in tests
            tests[i] = audit
            found[str(i)] = y
            if (number + 1) % 20 == 0 or (number < 2 and not check):
                print(
                    stem, number + 1, i, audit["gaps"], "total", len(tests), flush=True
                )
        if not check and part != -1 and len(previous) != len(found):
            if previous:
                ch.store(LOCAL, stem + "_before" + str(len(previous)), previous)
                (LOCAL / (stem + ".npz")).unlink()
            ch.store(LOCAL, stem, found)
    print(
        task,
        rule,
        margin,
        "success",
        len(tests),
        "missing",
        len(missing),
        missing[:12],
        flush=True,
    )
    if part != -1:
        return
    assert set(tests) | set(missing) == set(range(720))
    witness = [tests[i] for i in sorted(tests)]
    result = dict(
        protocol=jb.PLAN,
        grid=ref.GRID,
        leaders=ref.LEADERS,
        proof=sha256_file(proof),
        implementation_digests=code,
        task=task,
        judges=models,
        references=names,
        score=doc["reference"],
        reference_den=scale,
        den=den,
        rule=rule,
        upper=cap,
        requested=margin,
        shards=shards,
        missing=sorted(missing),
        witnesses=witness,
        summary=rw.count(witness),
    )
    where = OUT / (name + ".json")
    if not check:
        save_json(where, result)
    assert result == load_json(where)
    print(result["summary"], sha256_file(where))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["gpqa", "ifeval"])
    p.add_argument("rule", choices=["lead", "all"])
    p.add_argument("--margin", type=int, default=0)
    p.add_argument("--part", type=int, default=-1)
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--hard", type=int, default=0)
    p.add_argument("--seconds", type=int, default=8)
    p.add_argument("--check", action="store_true")
    study(**vars(p.parse_args()))
