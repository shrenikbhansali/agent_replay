"""Reconstruct every maximizing answer and the permitted correctness intervals."""

from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
from itertools import permutations
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    order_fresh,
    order_replication,
    order_bench as b,
    order_score as sc,
    order_panels as panels,
    three_report,
)
from . import ROOT, REPORT
import order_envelopes as calc

PIN = "7c83025e8d82149b427e98bda38ec57c523a15bdf4403348e84ee5cd60ca3e5f"


def allowed(rows, parts, models):
    # Use only the recorded letter logits. Recover option identities for all maxima.
    n = len(parts)
    assert n == len(rows) and len(set(parts)) == n
    task, wide = rows[0][0][0], len(models)
    work = []
    for data, part in zip(rows, parts, strict=True):
        allrows = b.select(part)
        indices, starts = b.indices(allrows)
        lengths = np.diff(np.r_[starts, len(indices)])
        keep = np.array([t == task for t, i, z in allrows])
        assert [x for x, v in zip(allrows, keep, strict=True) if v] == data
        use = np.repeat(keep, lengths)
        meta = []
        arr = []
        for name in models:
            plan, y, _, _ = sc.checked(name, part, True)
            rec = load_json(sc.public(name, part))
            assert (
                rec["source"] == sha256_file(sc.done(name, part))
                and rec["measurement"]["config"] == plan
            )
            y = y[use, :5]
            widths = indices[use, 0]
            peak = np.where(np.arange(5)[None, :] < widths[:, None], y, -np.inf)
            maxima = peak == peak.max(1, keepdims=True)
            assert maxima.any(1).all()
            arr.append(maxima)
            meta.append(sha256_file(sc.public(name, part)))
        z = np.stack(arr, axis=1)
        assert z.shape == (sum(lengths[keep]), wide, 5)
        subset = np.split(z, np.cumsum(lengths[keep])[:-1])
        for record, x in zip(data, subset, strict=True):
            i = record[1]
            num = len(record[2][1])
            gold = int(record[2][2])
            work.append((i, gold, x[:, :, :num], num))
    return work


def run(tag, source, omit, check):
    assert sha256_file(ROOT / "prereg/v4_fixed_support.md") == PIN
    key, num = tag.rsplit("_", 1)
    fresh = source == "answer_fresh"
    manager = (
        order_fresh.active()
        if fresh
        else order_replication.protocol()
        if source == "answer_retest"
        else nullcontext()
    )
    assert source in ("answer_order", "answer_retest", "answer_fresh")
    ids, grid, target, proof = three_report.current(tag, source, source, omit)
    with manager:
        names = list(b.PRIMARY if num == "six" else b.MODELS)
        assert names[target] == "ms24"
        meta = load_json(panels.DEST / (tag + ".json"))
        assert names == meta["roster"]
        parts = panels.grouping(key)
        task = key.replace("mmlu_all", "mmlu")
        groups = [[x for x in b.select(k) if x[0] == task] for k in parts]
        for part in parts:
            for m in names:
                assert meta["inputs"][m + "_" + part] == sha256_file(sc.public(m, part))
        records = allowed(groups, parts, names)
    if key == "mmlu_all":
        records.sort(key=lambda r: r[0])
        assert [r[0] for r in records] == list(range(14042))
        if omit:
            known = set(
                load_json(REPORT / "pilot/partition.json")["partitions"]["mmlu"][
                    "indices"
                ]
            )
            assert len(known) == 1425
            records = [x for x in records if x[0] not in known]
    assert len(records) == len(grid["sizes"])
    pooled = {
        n: np.array(list(permutations(range(n))), dtype="i8") for n in range(3, 6)
    }
    starts = grid["start"]
    cases = []
    for start, count, (_, gold, x, n) in zip(
        starts, grid["sizes"], records, strict=True
    ):
        perm = pooled[n]
        q = np.arange(count)[:, None]
        first = perm[q, np.argmax(x, 2)]
        last = perm[q, n - 1 - np.argmax(x[:, :, ::-1], 2)]
        order = np.where(x, perm[:, None, :], n)
        original = order.min(2)
        hit = first == gold
        possible = np.any(order == gold, 2)
        certain = possible & (x.sum(2) == 1)
        assert np.array_equal(ids[start : start + count], first)
        assert np.array_equal(grid["hit"][start : start + count], hit)
        assert np.array_equal(grid["tie"][start : start + count], x.sum(2) > 1)
        permitted = [tuple(int(a) for a in row if a < n) for row in order[:, target, :]]
        cases.append(
            dict(
                score={"first": hit, "last": last == gold, "index": original == gold},
                keys={
                    "first": first[:, target],
                    "last": last[:, target],
                    "index": original[:, target],
                },
                options=permitted,
                valid=gold,
                can=possible,
                must=certain,
                degree=x.sum(2),
            )
        )
    signature = sha256()
    for item in cases:
        for z in ("can", "must", "degree"):
            signature.update(item[z].tobytes())
    values = calc.report(cases, target)
    short = tag.replace("mmlu_all", "mmlu_rest") if omit else tag
    if not omit:
        f = REPORT / "keyfree" / (source + "-" + source) / (tag + "_all.json")
        baseline = load_json(f)["answer"]["laws"][str(target)]
        assert values["policies"]["first"]["independent"] == baseline["independent"]
        assert values["policies"]["first"]["recomputed"] == [
            x["all"] for x in baseline["results"]["frequency"]["tests"]
        ]
        proof["baseline"] = sha256_file(f)
    path = REPORT / "order_ties" / source / (short + ".json")
    doc = dict(
        tag=tag,
        source=source,
        roster=names,
        target=target,
        omit=omit,
        protocol=PIN,
        inputs=proof,
        intervals=signature.hexdigest(),
        report=values,
        program=sha256_file(__file__),
        method=sha256_file(calc.__file__),
    )
    if not check and not path.exists():
        save_json(path, doc)
    assert load_json(path) == doc
    print(short, values["certificates"], flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--source", default="answer_order")
    p.add_argument("--check", action="store_true")
    p.add_argument("--omit", action="store_true")
    args = p.parse_args()
    for tag in args.tags:
        run(tag, args.source, args.omit, args.check)
