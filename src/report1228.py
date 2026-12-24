"""Link a shared, order-balanced SQL demonstration archive to its time-dependent effects."""
from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np

from bxproof import tasks, freeze, load, sha, ROOT
from intervals1168 import Paired
import chronology1228 as w
import report1223 as reference

SEEDS = [119301, 119302, 119303]


def collect(tags):
    panels, drafts = reference.populations()
    engine = w.engine()
    grid, runs, controls, required = defaultdict(dict), {}, {}, set()
    for task in tasks(tags, "chronology1228"):
        info, meta, raw = engine.verified(task)
        model, seed, role = w.parse(task["args"])
        ds = info["training"]
        tail = role.startswith("tail")
        bill = load(w.OUT/task["job"]/"bill.json")
        assert len(bill["sizes"]) == len(bill["loss"]) == len(bill["grad"]) == ds["stats"]["steps"]
        assert set(bill["sizes"]) == {w.RATE}
        assert ds["stats"]["n"] == (14096 if tail else 11856)
        assert sum(ds["counts"]) == 2812
        assert ds["basis"]["shared"]["population"]["counts"]["tie"] == 703
        assert info["state"]["before"] != info["state"]["after"]

        def same(key, value):
            assert controls.setdefault((model, key), value) == value, (model, key)

        same("device", info["device"])
        same((seed, "initial"), info["state"]["before"])
        same((seed, "archive"), ds["basis"])
        same((seed, "length", tail), ds["stats"])
        same((seed, "end", tail), ds["suffix"])
        if tail or role.startswith("block"):
            same((seed, "early", role[-1]), ds["prefix"])
            same((seed, "state", role[-1]), bill["prefix"])
            if tail:
                required.add((model, seed, "block"+role[-1]))
                assert bill["prefix"] != info["state"]["after"]
            else:
                assert bill["prefix"] == info["state"]["after"]
            for metric in ("loss", "grad"):
                same((seed, metric, role[-1]), bill[metric][:w.STEPS])
        else:
            assert bill["prefix"] == info["state"]["after"]
        for env, panel in panels.items():
            assert info["membership"][env] == panel["indices"]
            assert set(raw[env]) == set(engine.PLAIN)
            y = []
            for name in engine.PLAIN:
                values = np.asarray(raw[env][name])
                metric = info["metrics"][env+"_"+name]
                sql = env in w.e.N
                same((env, name), metric["inputs" if sql else "prompts"])
                assert metric["n"] == len(panel["indices"]) == len(values)
                assert metric["out"] == values[:, 5 if sql else 7].sum()
                assert np.all((values[:, 1:3]*np.array(panel["correct"])).sum(1) <= values[:, 0])
                assert np.all(values[:, 4] <= values[:, 0])
                if not sql:
                    assert np.all(values[:, 0] <= values[:, 9])
                y.append(values)
            assert seed not in grid[env, model, role]
            grid[env, model, role][seed] = np.stack(y, axis=1)
        runs[task["job"]] = dict(meta, outcomes=raw, prefix=bill["prefix"], padded=bill["padded"])
        print("checked", task["job"], model, seed, role, flush=True)
    assert runs and all(seed in grid["spider", model, role] for model, seed, role in required)
    return panels, drafts, grid, runs


def measures(y, sign, sql):
    assert y.shape[2] == 2
    a, b = y[:, :, 0], y[:, :, 1]
    def diff(j):
        return (a[:, :, j]-b[:, :, j])*sign[None, :]
    col = 0 if sql else 9
    return dict(D=diff(col), success=y[..., col].mean(2), screened=diff(0), strict=diff(4),
                first_both=a[:, :, 1]*b[:, :, 2], last_both=a[:, :, 2]*b[:, :, 1],
                valid=y[..., 3].mean(2), cut=y[..., 6 if sql else 8].mean(2),
                switch=np.abs(diff(col)), olmo_first=a[:, :, col], qwen_first=b[:, :, col])


def difference(a, b):
    result = {k: (a[k]-b[k])/2 for k in ("D", "screened", "strict")}
    result.update(average=(a["success"]+b["success"])/2,
                  priority=(a["first_both"]+b["last_both"])/2,
                  opposite=(a["last_both"]+b["first_both"])/2,
                  switch=(a["switch"]+b["switch"])/2)
    return result


def analyze(panels, grid):
    results, complete = {}, {}
    for env, model in sorted({k[:2] for k in grid}):
        p = panels[env]
        g = np.array(p["groups"])
        direction = np.subtract(*np.asarray(p["correct"]).T)
        assert np.all(np.abs(direction) == 1)
        sql = env in w.e.N
        pop = {"conflict": np.ones(len(g), bool)}
        if sql:
            pop["executable"] = np.asarray(p["valid"], bool)
        samples = {}

        def summarize(values):
            out = {}
            for key, keep in pop.items():
                n = len(values["D"])
                if (key, n) not in samples:
                    samples[key, n] = Paired(g[keep].tolist(), n, 1228)
                out[key] = {k: samples[key, n].effect(x[:, keep]) for k, x in values.items()}
            return out

        part = {r: trials for (e, m, r), trials in grid.items() if (e, m) == (env, model)}
        names = {key: sorted(trials) for key, trials in part.items()}
        arms = {r: measures(np.stack([part[r][s] for s in keys]), direction, sql) for r, keys in names.items()}
        estimates, seeds = {}, {}
        for prefix in ("block", "mix", "tail"):
            i, j = prefix+"F", prefix+"L"
            if i in arms and j in arms and names[i] == names[j]:
                estimates[prefix] = difference(arms[i], arms[j])
                seeds[prefix] = names[i]
        for other, name in (("mix", "attenuation"), ("tail", "loss")):
            if other in estimates and seeds[other] == seeds.get("block"):
                estimates[name] = {k: estimates["block"][k]-estimates[other][k] for k in estimates[other]}
                seeds[name] = seeds["block"]
        rows = {k: summarize(a) for k, a in estimates.items()}
        for key, row in rows.items():
            if seeds[key] == SEEDS:
                complete[env, model, key] = row["conflict"]["D"]["interval"][0] > 0
        results[env+"/"+model] = dict(arms={k: summarize(a) for k, a in arms.items()}, runs=names,
                                      effects=rows, seeds=seeds, n=len(g))
    verdict = {}
    for key in ("block", "attenuation", "tail"):
        vals = [complete.get((env, m, key)) for env in w.e.N for m in w.v.MODELS]
        if None not in vals:
            verdict[key] = all(vals)
    full = all(sorted(grid.get((env, m, r), {})) == SEEDS for r in w.SCHEDULES
               for m in w.v.MODELS for env in w.t.DOMAINS)
    return dict(full=full, results=results, decisions=verdict)


def test():
    m = w.v.MODELS[0]
    panels = dict(gsm=dict(correct=[[1, 0], [0, 1]]*6, groups=list(range(12))))
    grid = {}
    for role in w.SCHEDULES:
        per = {}
        for seed in SEEDS:
            y = np.zeros((12, 2, len(w.base.MATH_COLUMNS)), int)
            for i, row in enumerate(y):
                for j in range(2):
                    pick = (j ^ int(role.endswith("L"))) if role.startswith("block") else 0
                    row[j, 1+pick] = 1
                    row[j, 0] = row[j, 4] = row[j, 9] = int(i % 2 == pick)
            per[seed] = y
        grid["gsm", m, role] = per
    result = analyze(panels, grid)
    assert not result["full"] and not result["decisions"]
    row = result["results"]["gsm/"+m]
    for name, vals in row["effects"].items():
        q = vals["conflict"]
        assert q["D"]["mean"] == (0 if name in ("mix", "tail") else 100)
        assert q["priority"]["mean"] == q["D"]["mean"]
    assert row["arms"]["local"]["conflict"]["D"]["mean"] == 0
    print("Checked all schedule contrasts, constant order, unique winner and endpoint tests.")


def report(name, tags):
    panels, drafts, grid, runs = collect(tags)
    result = analyze(panels, grid)
    if name == "all":
        assert result["full"]
    paths = [Path(__file__), Path(reference.__file__), Path(reference.r.__file__),
             ROOT/"src/bxproof.py", ROOT/"src/intervals1168.py"]
    sources = {w.e.localpath(k): sha(k) for k in paths}
    for m in w.v.MODELS:
        sources.update(w.pins(m))
    freeze(w.OUT/(name+".json"), dict(**result, panels=panels, drafts=drafts, sql=w.base.SQL,
          math=w.base.MATH_COLUMNS, orders=w.base.PLAIN, runs=runs, sources=sources,
          job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
