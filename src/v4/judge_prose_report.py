"""Paired accuracy and error interactions and comparison with full-length stock answers."""

from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    judge_prose_check as audit,
    judge_prose,
    explain_data as d,
    explain_report as old,
    judge_prose_metrics as stats,
)
from .order_inputs import digest


def collect(m, n):
    assert m in judge_prose.READERS and n in (1, 3)
    arms = judge_prose.ARMS
    seeds = judge_prose.SEEDS[:n]
    anchor = defaultdict(set)
    start = defaultdict(set)
    finals = defaultdict(set)
    docs = {}
    allfits = defaultdict(list)
    for s in seeds:
        for a in arms:
            root, cfg = judge_prose.station(m, a, s)
            record = root / "complete.json"
            path = judge_prose.OUT / "checks" / (root.name + ".json")
            ref = load_json(path)
            assert ref["program"] == sha256_file(audit.__file__) and ref[
                "registry"
            ] == sha256_file(judge_prose.INPUT)
            assert (
                ref["source"] == sha256_file(record)
                and cfg == load_json(record)["config"]
            )
            assert ref["protocol"] == judge_prose.PLAN and (
                ref["reader"],
                ref["arm"],
                ref["seed"],
            ) == (m, a, s)
            assert ref["output"] == sha256_file(root / (ref["job"] + ".json.gz"))
            assert ref["measured"] == sha256_file(root / "scores.npz")
            with np.load(root / "scores.npz", allow_pickle=False) as f:
                vals = {k: f[k] for k in f.files}
            assert digest(vals) == ref["digest"]
            start[s].add(ref["early"])
            finals[s].add(ref["late"])
            docs[root.name] = sha256_file(path)
            for task in d.ROWS:
                p = ref["panels"][task]
                anchor[task].add(p["ids"])
                assert p["totals"] == vals[task].sum(0).tolist()
                assert p["flags"] == vals[task + "_f"].sum(0).tolist()
                allfits[task].append((vals[task], vals[task + "_f"]))
    assert all(len(g) == 1 for g in anchor.values())
    assert all(len(start[q]) == 1 and len(finals[q]) == 2 for q in seeds)
    data = {}
    for task in d.ROWS:
        z, y = zip(*allfits[task])
        assert all(np.array_equal(a, y[0]) for a in y)
        data[task] = (np.stack(z).reshape(len(seeds), 2, *z[0].shape), y[0])
    base, sources = old.reference(m, anchor)
    arrays = {}
    for t, (z, f) in data.items():
        assert z.shape[2] == len(base[t]) and z.shape[1] == 2
        arrays[t] = z
        arrays[t + "_mask"] = f
        arrays[t + "_base"] = base[t]
    return arrays, dict(
        receipts=docs, stock=sources, ids={t: next(iter(v)) for t, v in anchor.items()}
    )


def build(m, n, check=False):
    assert stats.LABELS == audit.scorer.LABELS and stats.TASKS == d.ROWS
    array, refs = collect(m, n)
    results = stats.analyze(array)
    doc = dict(
        protocol=judge_prose.PLAN,
        reader=m,
        n=n,
        study=sha256_file(__file__),
        estimator=sha256_file(stats.__file__),
        grades=refs,
        reported=results,
    )
    p = judge_prose.OUT / "results" / f"{m}_{n}.json"
    if not check and not p.exists():
        save_json(p, doc)
    assert load_json(p) == doc
    print(m, n, results["passed"], results["competitive"])
    for t, v in results["panels"].items():
        print(
            t,
            *[
                round(v["scores"]["values"][tag]["mean"], 1)
                for tag in ("C", "E", "AB_verbose", "BA_verbose")
            ],
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("m", choices=judge_prose.READERS)
    parser.add_argument("n", type=int, choices=(1, 3))
    parser.add_argument("--check", action="store_true")
    build(**vars(parser.parse_args()))
