"""Audit with one-answer traces, cross-fit historical development and export counts."""

import argparse
import json
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import ROOT, REPORT
from .report_cross_development import assemble, texts, MODELS, READERS
from .cross_metrics import sampler
from .order_log import vote, counts, curve, evaluate, CHANNELS

PLAN = ROOT / "prereg/v4_order_log.md"
STORE = REPORT / "order_log"


def source(reader, task, meta, p):
    a, b = MODELS[task][0], MODELS[task][-1]
    x, y = p.proposals[a], p.proposals[b]
    traces = []
    for arm in ("first", "last"):
        logs = []
        for i, seed in enumerate(meta["seeds"]):
            d, proof = texts(task, reader, arm, seed, p)
            assert meta["receipts"][arm][i] == proof
            l, r = d["orig"]
            logs.append([vote(l, x, y), vote(r, y, x)])
        traces.append(logs)
    paths = {}
    params = {}
    for ch in CHANNELS:
        f, groups = counts(traces, ch, p.cluster)
        paths[ch] = {n: u[:, :, groups] for n, u in curve(f).items()}
        params[ch] = counts(traces, ch, None)[0].tolist()
    return params, paths


def report(task, reader, draws=10000):
    meta, p, panels = assemble(task, reader)
    prior = REPORT / "cross_development" / f"{task}_{reader}.json"
    prev = load_json(prior)
    for k in ("inputs", "bank", "receipts"):
        assert prev[k] == json.loads(json.dumps(meta[k]))
    records, probs = source(reader, task, meta, p)
    policy = dict(
        reader=reader,
        task=task,
        seeds=meta["seeds"],
        n=meta["n"],
        protocol=sha256_file(PLAN),
        development=sha256_file(prior),
        receipts={k: prev["receipts"][k] for k in ("first", "last")},
        counts=records,
    )
    save_json(STORE / "lock" / f"{task}_{reader}.json", policy, overwrite=True)
    measure = sampler(p.cluster, draws)
    out = {}
    for line, (pair, writers, sample, labels, support, _) in panels.items():
        cell = evaluate(probs, writers, pair, support, labels, measure)
        out[line] = cell
        short = cell["randomized"]["n32"]["0.5"]
        print(
            task,
            reader,
            line,
            "error",
            np.round(short["error"]["point"], 2),
            "gain",
            np.round(short["gain"]["point"], 2),
            np.round(short["gain"]["ci95"], 2).tolist(),
            "fixed biases",
            [round(cell[mode]["n32"]["0.5"]["gain"]["point"], 2) for mode in CHANNELS[1:]],
            "mixture",
            [round(cell["randomized"]["n32"][str(w)]["gain"]["point"], 2) for w in (0.25, 0.75)],
            flush=True,
        )
    save_json(
        STORE / f"{task}_{reader}.json", dict(config=policy, results=out, draws=draws), overwrite=True
    )


def frozen(reader, task, seeds):
    from .crossover_lock import LOCK as CROSS, key
    from .order_log_lock import HASHES

    mode = "python" if task == "apps" else "sql"
    source = "lcb" if task == "apps" else "bird"
    path = STORE / "lock" / f"{source}_{reader}.json"
    assert sha256_file(path) == HASHES[path.stem]
    d = load_json(path)
    assert d["protocol"] == sha256_file(PLAN)
    known = load_json(CROSS)["writers"]
    for arm in ("first", "last"):
        for rep in seeds:
            prev = known[key(mode, reader, arm, rep)]
            assert prev["archive"] == d["receipts"][arm][rep - 1]["manifest"]
            assert prev["seed"] == d["seeds"][rep - 1]
    return {k: curve(np.array(f)[:, np.array(seeds) - 1]) for k, f in d["counts"].items()}, sha256_file(
        path
    )


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("task", choices=MODELS)
    q.add_argument("reader", choices=READERS)
    report(**vars(q.parse_args()))
