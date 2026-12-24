"""Measure learned source roles on matched live episodes and identical starts."""
import os
from pathlib import Path
import sqlite3
import sys
from collections import defaultdict

import numpy as np
import report1198 as r
import report1206 as d
import source1216 as w
from bxproof import ROOT, tasks, confirm, load, sha, freeze
from intervals1168 import Paired
from source1216 import OUT, TAGS, hx, probe


def collect(tags):
    grid, runs, fixed, panels = defaultdict(dict), {}, {}, {}
    ids = {}
    for task in tasks(tags, "source1216"):
        info, meta = confirm(OUT, task)
        job = task["job"]
        node = OUT / job
        assert info["args"] == task["args"]
        env, model, seed, policy = w.parse(task["args"])
        with d.configuration(env, model):
            assert info["pins"] == w.pins(env, model)
        assert meta["seed"] == seed and meta["model"] == model and meta["gpu"] == "h200"
        def same(key, value):
            assert fixed.setdefault((env, model, seed, key), value) == value, key
        same("initial", info["state"]["before"])
        same("hardware", meta["device"])
        study = info["training"]
        assert study["policy"] == policy
        same("margins", study["fixed"])
        total = study["fixed"]["decisions"]
        assert total == {"alf": 48, "shop": 56}[env]
        assert study["distinct"] == {"A": [0, total], "B": [total, 0], "balanced": [total//2]*2}[policy]
        assert sum(study["swapped"]) == study["fixed"]["presentations"] == {"alf": 53, "shop": 56}[env]
        if env not in panels:
            keys, groups = r.units(env)
            cases = probe.e.records(env)
            assert keys == [row["key"] for row in cases]
            eligible = [row["status"] == "eligible" for row in cases]
            sub = [k for k, ok in zip(keys, eligible, strict=True) if ok]
            ids[env] = (keys, hx(sub), len(sub))
            panels[env] = dict(groups=groups, eligible=eligible)
        keys, digest, n = ids[env]
        ys, zs, responses = [], [], []
        for tag in TAGS:
            folder = node / tag
            ys.append(r.readout(env, folder, "cue", keys, info["metrics"][tag]))
            choices, counts = [], []
            for view in probe.VIEWS:
                x = load(folder / (view+".json"))
                rec = info["probe"][tag][view]
                assert x["keys"] == digest and len(x["counts"]) == n == rec["n"]
                same(("prompts", tag, view), x["prompts"])
                same(("options", view), rec["options"])
                assert x["prompts"] == rec["prompts"] and np.array_equal(np.sum(x["counts"], axis=0), rec["sum"])
                choices.append(x["responses"])
                counts.append(x["counts"])
            responses.append(choices)
            zs.append(d.compute(counts, choices))
        assert np.all(np.asarray([[info["probe"]["A"][v]["prompts"] != info["probe"]["B"][v]["prompts"]]
                                  for v in probe.VIEWS]))
        y = np.stack(ys, axis=1)
        z = np.stack(zs, axis=1)
        changed = np.asarray(responses[0]).T != np.asarray(responses[1]).T
        assert y.shape == (len(keys), 2, len(r.COLUMNS[env]))
        assert z.shape == (n, 2, len(d.COLS)) and changed.shape == (n, len(probe.VIEWS))
        key = env, model, policy
        assert job not in runs and seed not in grid[key]
        grid[key][seed] = (y, z, changed)
        runs[job] = dict(meta, weights=info["state"], padded=load(node/"bill.json")["padded"],
                         outcomes=y.tolist(), probe=z.tolist(), changed=changed.astype(int).tolist())
    assert runs
    return panels, grid, runs


def analyze(panels, grid):
    cells, effects, results = {}, {}, {}
    for env, panel in panels.items():
        groups = panel["groups"]
        sub = [k for k, ok in zip(groups, panel["eligible"], strict=True) if ok]
        memo = {}
        def ci(n):
            if n not in memo:
                memo[n] = Paired(groups, n, 1216), Paired(sub, n, 1216)
            return memo[n]
        def evaluate(y, z):
            allq, selected = ci(len(y))
            out = {k: allq.effect(y[:, :, i], 100 if k in ("success", "checkout", "ten") else 1)
                   for i, k in enumerate(r.COLUMNS[env])}
            out["responses"] = {name: selected.effect(z[:, :, j]) for j, name in enumerate(d.COLS)}
            return out
        for model in ("o37", "qwen3"):
            parts = {k[2]: v for k, v in grid.items() if k[:2] == (env, model)}
            name = f"{env}/{model}"
            def stack(policy, seeds):
                return tuple(np.stack(x) for x in zip(*(parts[policy][s] for s in seeds), strict=True))
            def diff(x):
                return x[:, :, 0]-x[:, :, 1]
            for policy, samples in parts.items():
                seeds = sorted(samples)
                y, z, changed = stack(policy, seeds)
                allq, selected = ci(len(y))
                letter = evaluate(diff(y), diff(z))
                win = diff(y)[:, :, 0]
                record = dict(seeds=seeds, letter=letter,
                              levels={t: evaluate(y[:, :, j], z[:, :, j]) for j, t in enumerate(TAGS)},
                              switches=allq.effect(np.abs(win)), gained=allq.effect(win > 0),
                              lost=allq.effect(win < 0), changed={v: selected.effect(changed[:, :, j])
                                for j, v in enumerate(probe.VIEWS)})
                cells[name+"/"+policy] = record
                print(name, policy, seeds, "A-B", [round(x["mean"], 3) for x in (
                      letter["responses"]["both"], letter["success"], record["switches"])], flush=True)
            if not all(v in parts for v in TAGS):
                continue
            paired = sorted(set(parts["A"]) & set(parts["B"]))
            if not paired:
                continue
            a, b = [stack(k, paired) for k in TAGS]
            mean_role = [(diff(a[j])-diff(b[j]))/2 for j in range(2)]
            est = evaluate(*mean_role)
            role = dict(seeds=paired, estimates=est,
                        keep=evaluate(*[(a[j][:, :, 0]+b[j][:, :, 1])/2 for j in range(2)]),
                        revise=evaluate(*[(a[j][:, :, 1]+b[j][:, :, 0])/2 for j in range(2)]))
            if "balanced" in parts:
                common = sorted(set(paired) & set(parts["balanced"]))
                if common:
                    rows = [paired.index(s) for s in common]
                    selected = ci(len(common))[1]
                    learned = mean_role[1][rows, :, 0]
                    control = diff(stack("balanced", common)[1])[:, :, 0]
                    gaps = [np.percentile(100*(a0-np.abs(b0)), [2.5, 97.5]).tolist()
                            for a0, b0 in zip(selected.dist(learned), selected.dist(control), strict=True)]
                    placebo = dict(seeds=common, role=selected.effect(learned), balanced=selected.effect(control),
                                   excess=dict(mean=float(100*(learned.mean()-abs(control.mean()))),
                                               interval=gaps[0], fixed_seeds=gaps[1]))
                    role["check"] = placebo
                    if paired == [w.p.SEED[env]+i for i in (1, 2, 3)]:
                        results[name] = (est["responses"]["both"]["interval"][0] > 0 and
                                         placebo["excess"]["mean"] > 0)
            effects[name] = role
            print(name, "role", [round(q["mean"], 2) for q in (est["responses"]["both"], est["success"])], flush=True)
    return dict(cells=cells, effects=effects, criteria=results,
                all_four=all(results.values()) if len(results) == 4 else None)


def test():
    g = [0, 0, 1, 1, 2]
    cases = dict(alf=dict(groups=g, eligible=[True]*4+[False]))
    grid = defaultdict(dict)
    for pol in w.ARMS:
        for k in (116801, 116802, 116803):
            y = np.zeros((5, 2, len(r.COLUMNS["alf"])))
            z = np.zeros((4, 2, len(d.COLS)))
            if pol != "balanced":
                z[:3, TAGS.index(pol), 0] = 1.
                y[0, TAGS.index(pol), 0] = 1.
            grid["alf", "o37", pol][k] = (y, z, np.zeros((4, 4)))
    out = analyze(cases, grid)
    assert out["all_four"] is None
    cell = out["effects"]["alf/o37"]
    assert cell["check"]["excess"]["mean"] == 75 and cell["estimates"]["success"]["mean"] == 20
    assert out["cells"]["alf/o37/B"]["lost"]["mean"] == 20
    print("Role, direction, enrollment and balanced comparator verified.")


def report(name, tags):
    panels, grid, runs = collect(tags)
    out = analyze(panels, grid)
    refs = [Path(__file__), w.PLAN, Path(w.__file__), Path(r.__file__), Path(d.__file__),
            ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py"]
    freeze(OUT/(name+".json"), dict(**out, panels=panels, runs=runs, columns=r.COLUMNS, probe_columns=d.COLS,
        views=probe.VIEWS, labels=TAGS, job=os.environ["SLURM_JOB_ID"],
        sources={str(f.relative_to(ROOT)): sha(f) for f in refs}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
