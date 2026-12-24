"""Reconstruct both rankings and both counterbalanced ID assignments from checked results."""
from pathlib import Path
import os
import sys

import numpy as np

import audit1244 as w
from audit1244 import h, p
from bxproof import ROOT, sha, tasks, load, freeze
import contrast1244 as c
from report1232 import unpack


def encode(y):
    arr = np.asarray(y, float)
    assert np.isin(arr, [0., .5, 1.]).all()
    return (48+2*arr).astype(np.uint8).tobytes().decode("ascii")


def votes(x):
    return encode(.5+.5*np.sign(x))


def judgment(obs, data, record, grade):
    # Decode the two digit logits without the worker's vectorized indexing.
    values = np.full((len(data), 2, 2), np.nan)
    eligible = np.full_like(values, np.nan)
    for r, item in enumerate(data):
        key = item["scores"].index(1)
        for order in (0, 1):
            for assignment in (0, 1):
                logits, best = obs["rows"][4*r+2*order+assignment]
                gold = key if assignment == 0 else 1-key
                place = key if order == 0 else 1-key
                values[r, place, gold] = logits[gold]-logits[1-gold]
                eligible[r, place, gold] = float(best in record["codes"])
    assert np.isfinite(values).all() and np.isin(eligible, [0, 1]).all()
    np.testing.assert_array_equal(values, grade["gap"])
    np.testing.assert_array_equal(eligible, grade["legal"])
    assert record["n"] == len(obs["rows"]) == values.size and record["legal"] == int(eligible.sum())
    assert record["positions"] == h.hx(grade)
    z = np.exp(-np.logaddexp(0., -values))
    return dict(vote=votes(values), legal=encode(eligible), soft=z.mean(axis=2).tolist())


def collect(tags):
    parents = {}
    for t in tasks(tags, "aggregate1232"):
        key = tuple(t["args"])
        assert key not in parents
        parents[key] = t
    bank = p.read()
    assert tuple(p.CAP) == c.PANELS and tuple(p.NAMES) == c.VIEWS
    runs, frozen, fixed = {}, {}, {}
    for task in tasks(tags, "audit1244"):
        key = tuple(task["args"])
        model, seed, role = h.parse(key)
        original = parents.pop(key)
        expected, md, _ = h.engine(key[2]).verified(original)
        info, meta, scores = w.verified(task)
        job = task["job"]
        assert job != original["job"] and job not in runs
        for name in ("state", "args", "training", "device", "budget"):
            assert info[name] == expected[name]
        if role != "base":
            a = h.OUT/original["job"]/"bill.json"
            z = p.OUT/job/"bill.json"
            assert sha(a) == sha(z)
            design = info["training"]["fixed"]
            assert fixed.setdefault((model, seed, key[2]), design) == design
        out = {}
        for env, rows in bank.items():
            block = out[env] = {}
            for name in c.VIEWS:
                label = env+"_"+name
                detail = info["metrics"][label]
                observed = load(p.OUT/job/(label+".json"))
                proof = scores[env][name]
                if name == "judge":
                    assert detail["codes"] == load(p.INDEX)["digit_ids"][model]
                    digest = detail["prompts"]
                    block[name] = judgment(observed, rows, detail, proof)
                else:
                    g = unpack(rows, observed, detail)
                    digest = detail["data"]
                    result = {}
                    for k, field in enumerate(("mean", "sum")):
                        np.testing.assert_array_equal(g[:, :, k], proof[field])
                        result[field] = votes(g[:, :, k])
                    block[name] = result
                assert digest == frozen.setdefault((model, label), digest)
        meta["parent"] = dict(job=original["job"], check=md["check"], manifest=md["manifest"])
        runs[job] = dict(meta, votes=out)
        print("Verified", key, job, "against", original["job"], flush=True)
    assert not parents
    files = [Path(__file__), Path(c.__file__), ROOT/"src/report1232.py", ROOT/"src/intervals1168.py",
             ROOT/"src/bxproof.py"]
    source = {w.e.localpath(f): sha(f) for f in files}
    for m in c.READERS:
        source.update(w.pins(m))
    return dict(runs=runs, n={env: len(rows) for env, rows in bank.items()}, sources=source,
                encoding=dict(scale=2, axes=["request", "preferred position", "preferred ID for vote and legal"],
                              tied="arbitrary reference", soft="ID average conditional on a legal selection"))


def test():
    for k in (0, 1):
        data = [dict(scores=[1-k, k])]
        obs = dict(rows=[[[1-a, a], 16+a] for i in (0, 1) for a in (i, 1-i)])
        grade = dict(gap=[[[1, 1], [-1, -1]]], legal=[[[1, 1], [1, 1]]])
        record = dict(n=4, legal=4, positions=h.hx(grade), codes=[16, 17])
        decoded = judgment(obs, data, record, grade)
        assert decoded["vote"] == "2200" and decoded["legal"] == "2222"
    c.test()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        card = collect(sys.argv[2:])
        report = c.analyze(card)
        print(report["decisions"])
        freeze(p.OUT/(sys.argv[1]+".json"), dict(**card, **report, job=os.environ["SLURM_JOB_ID"]))
