"""Paired ranking and answer contrasts after learning from two public collections."""
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

import aggregate1232 as w
from bxproof import tasks, ROOT, load, sha, freeze
from intervals1168 import Paired
import report1223 as ref

SEEDS = [119301, 119302, 119303]


def unpack(items, obs, record):
    # Independent reading of losses ordered by list direction, then candidate identity.
    groups = []
    assert obs["error"] == record["error"] and 0 <= record["error"] < .025
    assert len(items) == record["rows"] and obs["signature"] == record["data"]
    assert len(obs["scores"]) == len(items)*4
    for index, item in enumerate(items):
        top, = w.bank.top(item["scores"])
        results = []
        for on_left in (True, False):
            normal = (top == 0) == on_left
            i = 4*index+(0 if normal else 2)
            better, worse = obs["scores"][i+top], obs["scores"][i+1-top]
            for loss, length in (better, worse):
                assert type(length) is int and 1 < length <= w.bank.LENGTH
                assert loss >= 0 and np.isfinite(loss)
            results.append([worse[0]/worse[1]-better[0]/better[1], worse[0]-better[0]])
        groups.append(results)
    data = np.asarray(groups)
    for k, label in enumerate(["mean", "sum"]):
        r = record["rates"][label]
        delta = data[:, :, k]
        assert r["digest"] == w.hx(delta.tolist())
        assert (delta > 0).sum(0).tolist() == r["correct"]
        assert (delta == 0).sum(0).tolist() == r["ties"]
    return data


def collect(tags):
    panels, drafts = ref.populations()
    bank = w.bank.read()
    grid, ranks = defaultdict(dict), defaultdict(dict)
    runs, fixed = {}, {}
    engines = {}
    for task in tasks(tags, "aggregate1232"):
        m, seed, role = w.parse(task["args"])
        kind = task["args"][2]
        if kind not in engines:
            engines[kind] = w.engine(kind)
        info, meta, grades = engines[kind].verified(task)
        job = task["job"]
        assert job not in runs

        def require(key, value):
            assert fixed.setdefault((m, key), value) == value

        require("device", meta["device"])
        require(("initial", seed), info["state"]["before"])
        if role != "base":
            structure = info["training"]["fixed"]
            require((kind, seed, "training"), structure)
            expected = load(w.INDEX)["data"]["train"][kind]
            assert structure["changed"] == expected["distribution"]["changed"]
            assert structure["stats"]["n"] == 4*expected["selected"]
            assert structure["stats"]["steps"] == expected["selected"]//2
            assert structure["population"] == expected["digest"]
            meta["padded"] = load(w.OUT/job/"bill.json")["padded"]
        else:
            assert info["state"]["before"] == info["state"]["after"]
        for env, panel in panels.items():
            assert info["membership"][env] == panel["indices"]
            n = len(panel["indices"])
            entry = {}
            sql = env in w.e.N
            for label in w.t.ORDERS:
                stat = info["metrics"][env+"_"+label]
                require((env, label), stat["inputs" if sql else "prompts"])
                y = np.array(grades[env][label])
                assert len(y) == n == stat["n"]
                assert stat["out"] == y[:, 5 if sql else 7].sum()
                assert np.all((y[:, 1:3]*np.asarray(panel["correct"])).sum(1) <= y[:, 0])
                entry[label] = y
            node = grid[kind, env, m, role]
            assert seed not in node
            node[seed] = entry
        meta["outcomes"] = grades
        rank = {}
        for env, items in bank["test"].items():
            stats = info["metrics"]["spider_oq"]["rankings"][env]
            require(("heldout", env), stats["data"])
            raw = load(w.OUT/job/(env+"_scores.json"))
            data = unpack(items, raw, stats)
            ranks[kind, env, m, role][seed] = data
            rank[env] = data.tolist()
        runs[job] = dict(meta, differences=rank)
        print("Verified", job, task["args"], flush=True)
    assert runs
    return panels, drafts, grid, ranks, runs


def values(arrays):
    ret = {}
    for ix, key in enumerate(("D", "sum_D")):
        y = arrays[..., ix]
        score = (y > 0)+.5*(y == 0)
        ret[key] = score[:, :, 0]-score[:, :, 1]
        ret["accuracy" if ix == 0 else "sum_accuracy"] = score.mean(2)
        ret["ties" if ix == 0 else "sum_ties"] = (y == 0).mean(2)
    ret["gap"] = arrays[:, :, 0, 0]-arrays[:, :, 1, 0]
    return ret


def analyze(panels, grid, ranks, draws=10000):
    passed = {k: {} for k in w.SOURCES}
    results = {}
    for target, source in [("ranking", ranks), ("generation", grid)]:
        for kind, env, m in sorted({q[:3] for q in source if q[0] != "raw"}):
            first = source[kind, env, m, "first"]
            seeds = sorted(first)
            assert seeds and sorted(source[kind, env, m, "last"]) == seeds
            ranking = target == "ranking"
            if ranking:
                n = len(first[seeds[0]])
                groups = list(range(n))
                fields = ("D", "sum_D", "gap")
            else:
                pop = panels[env]
                sign = np.subtract(*np.asarray(pop["correct"]).T)
                assert np.isin(sign, (-1, 1)).all()
                groups = pop["groups"]
                fields = ("D", "strict_D", "screened_D")
            ci = Paired(groups, len(seeds), seed=1232, rep=draws)
            def estimate(metric, sampler=ci):
                return {k: sampler.effect(z, scale=1 if k == "gap" else 100) for k, z in metric.items()}
            arms, raw = {}, {}
            for role in ("first", "last", "base"):
                pool = source.get(("raw" if role == "base" else kind, env, m, role))
                if pool is None:
                    continue
                ids = sorted(pool)
                if ranking:
                    cell = values(np.stack([pool[i] for i in ids]))
                else:
                    linked = {name: np.stack([pool[i][name] for i in ids]) for name in w.t.ORDERS}
                    cell = ref.priority(linked, sign, env in w.e.N)
                    if env not in w.e.N:
                        both = np.stack(list(linked.values()), axis=2)
                        cell["sql"] = both[..., 6].mean(2)
                        cell["truncated"] = both[..., 8].mean(2)
                raw[role] = cell
                sampler = ci if role != "base" else Paired(groups, 1, seed=1232, rep=draws)
                arms[role] = estimate(cell, sampler)
            diff = estimate({k: .5*(raw["first"][k]-raw["last"][k]) for k in fields})
            if ranking and seeds == SEEDS:
                passed[kind][env+"/"+m] = diff["D"]["interval"][0] > 0
            print(kind, env, m, seeds, diff["D"], flush=True)
            results[kind+"/"+env+"/"+m] = dict(target=target, n=len(groups), seeds=seeds, arms=arms, effect=diff)
    flags = {k: all(v.values()) if len(v) == 4 else None for k, v in passed.items()}
    return dict(results=results, tests=passed, passed=flags)


def test():
    n = 25
    ranks = {}
    for k, role in enumerate(w.ROLES):
        # mean rank follows priority, summed likelihood stays constant
        x = np.tile([[[1., 2.], [-1., -1.]]], (n, 1, 1))
        x[:, :, 0] *= (-1)**k
        x[0] = 0.
        ranks["prm", "h4", "o37", role] = {j: x for j in SEEDS}
    result = analyze({}, {}, ranks, 2000)
    b = result["results"]["prm/h4/o37"]
    assert b["effect"]["D"]["mean"] == 96 and b["effect"]["sum_D"]["mean"] == 0
    assert b["effect"]["gap"]["mean"] == 1.92
    assert b["arms"]["last"]["ties"]["mean"] == 4
    assert result["passed"]["prm"] is None
    print("Tested tied decisions, scoring scales and paired contrast.")


def report(name, tags):
    panels, drafts, grid, ranks, runs = collect(tags)
    result = analyze(panels, grid, ranks)
    if name == "all":
        assert all(v is not None for v in result["passed"].values())
        assert len(result["results"]) == 24
    archives = [Path(__file__), Path(ref.__file__), Path(ref.r.__file__), ROOT/"src/intervals1168.py",
                ROOT/"src/bxproof.py"]
    sources = {w.e.localpath(p): sha(p) for p in archives}
    for m in w.MODELS:
        sources.update(w.pins(m))
    freeze(w.OUT/(name+".json"), dict(**result, panels=panels, drafts=drafts, runs=runs,
           sql=w.base.SQL, math=w.base.MATH_COLUMNS, views=w.t.ORDERS, job=os.environ["SLURM_JOB_ID"],
           scoring=dict(rows=["higher_first", "higher_last"], fields=["mean_logp_gap", "sum_logp_gap"]),
           sources=sources))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
