"""Check the free generations against frozen letters and recalculate the decision contrasts."""
from collections import defaultdict
from pathlib import Path
import base64
import os
import sys
import zlib

import numpy as np

from bxproof import tasks, load, sha, freeze, ROOT
import free1229 as w
import report1224 as base


def compress(scores):
    assert scores.ndim == 3 and scores.shape[1:] == (2, 8)
    assert np.isin(scores[..., :-1], (0, 1)).all()
    assert np.all((scores[..., -1] > 0) & (scores[..., -1] <= w.CAP))
    flag = np.packbits(scores[..., :-1].astype("u1"), axis=2, bitorder="little")
    payload = flag.tobytes()+scores[..., -1].astype("u1").tobytes()
    entry = base64.b64encode(zlib.compress(payload)).decode()
    assert np.array_equal(expand(entry), scores)
    return entry


def expand(entry):
    bits, lengths = np.split(np.frombuffer(zlib.decompress(base64.b64decode(entry)), dtype="u1"), 2)
    flags = np.unpackbits(bits.reshape(-1, 2, 1), axis=2, count=7, bitorder="little")
    return np.concatenate((flags, lengths.reshape(-1, 2, 1)), axis=2).astype(int)


def collect(tags):
    panels, drafts = base.membership(w.p.engine())
    anchors = base.training_anchors(tags)
    engine = w.engine()
    grid, runs, control = defaultdict(dict), {}, {}
    for task in tasks(tags, "free1229"):
        info, meta, scores = engine.verified(task)
        m, s, family, role = key = w.parse(task["args"])
        if family == "reference":
            assert info["training"] is None and info["state"]["before"] == info["state"]["after"]
            links = []
        else:
            prior, links = anchors[key]
            assert info["state"] == prior["state"] and info["training"] == prior["training"]
            assert info["digests"]["bill.json"] == prior["bill"]
        if s == base.SEEDS[0]:
            assert info["state"]["before"] == drafts["details"][m]["weights"]["before"]

        def same(k, x):
            assert control.setdefault((m, k), x) == x, (m, k)

        same("device", info["device"])
        same("render", info["population"])
        same(("start", s), info["state"]["before"])
        arrays = {}
        for env, panel in panels.items():
            raw = np.stack([scores[env][label] for label in w.d.PLAIN], axis=1)
            assert raw.shape == (panel["n"], 2, len(w.FIELDS))
            assert np.all(raw[..., 4] == raw[..., 0]*raw[..., 5])
            assert np.all(raw[..., 0] <= raw[..., 3]) and np.all(raw[..., 5] <= raw[..., 3])
            assert np.all(raw[..., 6]+raw[..., 3] <= 1)
            solvers = np.array(panel["correct"])[:, None, :]
            matched = raw[..., 1:3]
            assert np.all(matched <= raw[..., 3, None])
            assert np.all(matched*solvers <= raw[..., 0, None])
            assert np.all(matched*(1-solvers) <= 1-raw[..., 0, None])
            for j, label in enumerate(w.d.PLAIN):
                obj = info["metrics"][env+"_"+label]
                same((env, label, "prompts"), obj["prompts"])
                assert obj["n"] == panel["n"] and obj["out"] == raw[:, j, -1].sum()
                assert obj["truncated"] == raw[:, j, 6].sum()
            arrays[env] = compress(raw)
            cell = grid[env, m, family, role]
            assert s not in cell
            cell[s] = raw
        runs[task["job"]] = dict(meta, repeated=links, outcomes=arrays, population=info["population"])
        print("verified", task["job"], key, flush=True)
    assert runs
    return panels, drafts, grid, runs


def metrics(data, sign):
    a, b = data[:, :, 0], data[:, :, 1]
    valid_third = data[..., 3]-data[..., 1:3].max(-1)
    assert np.all(valid_third >= 0)
    return dict(o=a[..., 0], q=b[..., 0], D=(a[..., 0]-b[..., 0])*sign[None],
                strict_D=(a[..., 4]-b[..., 4])*sign[None], success=data[..., 0].mean(2),
                valid=data[..., 3].mean(2), strict=data[..., 4].mean(2),
                literal=data[..., 5].mean(2), truncated=data[..., 6].mean(2),
                first_both=a[..., 1]*b[..., 2], last_both=a[..., 2]*b[..., 1],
                third=valid_third.mean(2), switch=np.abs(a[..., 0]-b[..., 0]))


def analyze(panels, grid, rep=10000):
    decisions, results = {}, {}
    for env, model in sorted({z[:2] for z in grid}):
        p = panels[env]
        labels = np.asarray(p["groups"])
        sign = np.subtract(*np.asarray(p["correct"]).T)
        mask = (sign != 0) & np.asarray(p["present"]).all(1)
        assert mask.sum() == p["conflict"]

        def stats(trials):
            seeds = sorted(trials)
            return seeds, metrics(np.stack([trials[k] for k in seeds]), sign)

        for family in ("sql", "math"):
            block = {arm: grid[env, model, family, arm] for arm in ("first", "last", "equal")
                     if (env, model, family, arm) in grid}
            if not block:
                continue
            assert {"first", "last"} <= set(block)
            if (env, model, "reference", "base") in grid:
                block["base"] = grid[env, model, "reference", "base"]
            arms, fits, seeds = {}, {}, {}
            for policy, rows in block.items():
                seed, rec = stats(rows)
                fits[policy], seeds[policy] = rec, seed
                whole = {k: rec[k] for k in ("o", "q", "success", "valid", "strict", "literal", "truncated", "switch")}
                arms[policy] = dict(all=base.point(whole),
                                    conflict=base.point({k: v[:, mask] for k, v in rec.items()}))
            assert seeds["first"] == seeds["last"]
            a, b = fits["first"], fits["last"]
            diff = {key: (a[key]-b[key])/2 for key in ("D", "strict_D")}
            diff["priority"] = (a["first_both"]+b["last_both"])/2
            diff["opposite"] = (a["last_both"]+b["first_both"])/2
            for field in ("success", "valid", "strict", "literal", "truncated", "third", "switch"):
                diff[field] = (a[field]+b[field])/2
            cases = {k: v[:, mask] for k, v in diff.items()}
            observed = base.bounds(cases, labels[mask], rep)
            full = {k: a[k]-b[k] for k in ("o", "q", "success", "valid", "strict", "literal", "truncated")}
            task = base.bounds(full, labels, rep)
            out = dict(arms=arms, seeds=seeds, all=task, conflict=observed, n=int(mask.sum()))
            if env == "pro":
                subjects = np.asarray(p["subject"])
                out["subjects"] = base.bounds(cases, subjects[mask], rep)
            key = "/".join((env, model, family))
            results[key] = out
            if seeds["first"] == list(base.SEEDS):
                decisions[key] = observed["D"]["interval"][0] > 0 and observed["strict_D"]["mean"] > 0
            print("analyzed", key, seeds, observed["D"], flush=True)
    thresholds = {}
    for family in ("sql", "math"):
        flags = [decisions.get("/".join((env, m, family))) for env in base.N for m in base.MODELS]
        if None not in flags:
            thresholds[family] = all(flags)
    return dict(results=results, decisions=decisions, thresholds=thresholds)


def test():
    panel = dict(n=10, conflict=10, groups=[0, 0, 2, 3, 4, 5, 6, 7, 8, 8],
                 correct=[[1, 0], [0, 1]]*5, present=[[1, 1]]*10)
    grid = {}
    for role in ("first", "last"):
        y = np.zeros((10, 2, len(w.FIELDS)), int)
        for j in (0, 1):
            pick = j ^ int(role == "last")
            y[:, j, 0] = np.asarray(panel["correct"])[:, pick]
            y[:, j, 1+pick] = y[:, j, 3] = y[:, j, -1] = 1
        compress(y)
        grid["arc", "o37", "sql", role] = {119301: y}
    out = analyze({"arc": panel}, grid, 1000)
    assert out["thresholds"] == {}
    q = out["results"]["arc/o37/sql"]
    for key in ("D", "priority", "switch"):
        assert q["conflict"][key]["mean"] == 100
    for key in ("third", "strict_D"):
        assert q["conflict"][key]["mean"] == 0
    assert q["all"]["success"]["mean"] == 0
    print("Free-answer statistics, masks, strict sensitivity and release encoding checked.")


def report(name, tags):
    panels, drafts, grid, runs = collect(tags)
    summary = analyze(panels, grid)
    sources = {w.e.localpath(z): sha(z) for z in (Path(__file__), Path(base.__file__), ROOT/"src/bxproof.py")}
    engine = w.engine()
    for family, role in set(x[2:] for x in grid):
        sources.update(engine.pins(family, role))
    freeze(w.OUT/(name+".json"), dict(**summary, panels=panels, drafts=drafts, runs=runs,
          sources=sources, fields=w.FIELDS, orders=w.d.PLAIN, job=os.environ["SLURM_JOB_ID"],
          encoding="Base64 zlib. One byte LSB-first binary indicators per response in row-major order, then lengths as uint8."))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
