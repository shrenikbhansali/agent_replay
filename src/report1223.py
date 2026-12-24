"""Evidence for source assignment and tie resolution in recipients outside the solver pair."""
from collections import defaultdict
from pathlib import Path
import os
import sqlite3
import sys

import numpy as np

import extra1223 as w
import tekken1227 as corrected
import report1209 as r
from bxproof import tasks
from intervals1168 import Paired
from extra1223 import a, e, p, t, v, ROOT, OUT, sha, hx, freeze, load

SEEDS = (119301, 119302, 119303)


def populations():
    panels = {}
    original, _, drafts, _ = r.draft_stats()
    assert p.cohort(original) == p.check()
    for env, row in p.check().items():
        ids = row["selected"]
        gold, mask, _ = r.enrollment(original[env])
        assert np.array_equal(mask["disagree"].nonzero()[0], ids)
        panels[env] = dict(indices=ids, groups=[original[env]["groups"][i] for i in ids],
                           correct=gold[ids].tolist(), valid=mask["executable"][ids].tolist())
    _, math = w.arithmetic.m.resources()
    offers = w.arithmetic.offers()
    for env, row in load(t.c.INDEX)["math"].items():
        ids = row["indices"]
        gold = [[int(w.arithmetic.m.score_number(offers[env][z][i]) == math[env][i]["gold"])
                 for z in v.MODELS] for i in ids]
        assert all(sum(x) == 1 for x in gold) and hx([x[0] for x in gold]) == row["directions"]
        panels[env] = dict(indices=ids, groups=list(range(len(ids))), correct=gold)
    return panels, drafts


def repeat(anchor, env, info, raw, ids, names):
    old, meta, grades = v.verified(anchor)
    assert old["population"]["missing"] == 0 and old["state"] == info["state"]
    assert old["training"] == info["training"] and old["digests"].get("bill.json") == info["digests"].get("bill.json")
    changed, success = {}, {}
    for name in names:
        prior = a.read(v.OUT/anchor["job"]/(name+".jsonl.gz"))
        new = a.read(OUT/info["job"]/(env+"_"+name+".jsonl.gz"))
        assert len(prior) == e.N[env] and len(new) == len(ids)
        changed[name] = [int(prior[i] != z) for i, z in zip(ids, new, strict=True)]
        success[name] = [int(grades[name][i]["success"] != z[0]) for i, z in zip(ids, raw[name], strict=True)]
        assert all(k <= j for j, k in zip(changed[name], success[name], strict=True))
    return dict(anchor=meta["job"], check=meta["check"], changed=changed, success=success)


def collect(tags):
    panels, drafts = populations()
    anchors = {v.parse(x["args"]): x for x in tasks(tags, "choose1217")}
    grid, runs, fixed = defaultdict(dict), {}, {}
    # Amendment 1227 excludes one named Mistral pre-tokenization pilot.
    legacy = []
    for task in tasks(tags, "extra1223"):
        if task["args"][0] == corrected.MODEL:
            assert task["job"] == "7943303" and task["args"] == ["ms24", "1", "A"]
            continue
        legacy.append(task)
    revised = list(tasks(tags, "tekken1227"))
    assert all(task["args"][0] == corrected.MODEL for task in revised)
    updated = corrected.engine()
    for task in legacy+revised:
        model, seed, role = w.parse(task["args"])
        worker = updated if model == corrected.MODEL else w
        info, meta, raw = worker.verified(task)
        node = worker.OUT/task["job"]

        def same(key, x):
            assert fixed.setdefault((model, key), x) == x

        same("hardware", meta["device"])
        same((seed, "start"), info["state"]["before"])
        ds = info["training"]
        if role in w.SOURCE:
            for k in ("fixed", "inputs", "stats"):
                same((seed, "source", k), ds[k])
            if role in v.TAGS:
                assert ds["by_label"][v.TAGS.index(role)] == 1536
            else:
                assert sorted(ds["by_label"]) == [940, 942]
        elif role in w.POSITION:
            same((seed, "tie"), ds["fixed"])
            assert ds["fixed"]["population"]["counts"]["tie"] == 703
        else:
            assert ds is None and info["state"]["before"] == info["state"]["after"]
        prior = {}
        for env, panel in panels.items():
            ids = panel["indices"]
            assert ids == info["membership"][env]
            if model in v.MODELS and role in (*w.SOURCE, "base") and env in e.N:
                prior[env] = repeat(anchors[env, model, seed, role], env, info, raw[env], ids, w.DUAL+w.SINGLES)
            arr = {}
            for name in w.views(env, role):
                key = env+"_"+name
                metrics = info["metrics"][key]
                same((env, name, "inputs"), metrics["inputs" if env in e.N else "prompts"])
                values = np.asarray(raw[env][name])
                assert values.shape == (len(ids), len(w.SQL) if env in e.N else len(w.MATH_COLUMNS))
                assert metrics["n"] == len(ids)
                assert metrics["out"] == int(values[:, 5 if env in e.N else 7].sum())
                if env in e.N:
                    assert np.all((values[:, 1:3]*np.asarray(panel["correct"])).sum(1) <= values[:, 0])
                arr[name] = values
            assert seed not in grid[env, model, role]
            grid[env, model, role][seed] = arr
        assert task["job"] not in runs
        runs[task["job"]] = dict(meta, outcomes=raw, repeated=prior,
                                 padded=load(node/"bill.json")["padded"] if ds else 0)
        print("checked", task["job"], model, seed, role, flush=True)
    assert runs
    return panels, drafts, grid, runs


def common(y, j=0):
    return dict(accuracy=y[:, :, :, j].mean(2), valid=y[:, :, :, 3].mean(2),
                strict=y[:, :, :, 4].mean(2), screened=y[:, :, :, 0].mean(2))


def source(by_name, role, sign, sql):
    y = np.stack([by_name[q] for q in w.DUAL], axis=2)
    index = 0 if sql else 9
    ans = common(y, index)
    role_o = int(role == "B")
    cube = y.reshape(*y.shape[:2], 2, 2, -1)
    o, q = cube[:, :, :, role_o], cube[:, :, :, 1-role_o]
    direction = sign[None, :, None]
    ans.update(D=((o[:, :, :, index]-q[:, :, :, index])*direction).mean(2),
               strict_D=((o[:, :, :, 4]-q[:, :, :, 4])*direction).mean(2),
               screened_D=((o[:, :, :, 0]-q[:, :, :, 0])*direction).mean(2),
               switch=np.abs(o[:, :, :, index]-q[:, :, :, index]).mean(2),
               role_both=(o[:, :, :, 1]*q[:, :, :, 2]).mean(2),
               correct_role=np.where(direction == 1, o[:, :, :, index], q[:, :, :, index]).mean(2),
               wrong_role=np.where(direction == 1, q[:, :, :, index], o[:, :, :, index]).mean(2))
    assert np.array_equal(ans["correct_role"]-ans["wrong_role"], ans["D"])
    if sql:
        h, other = (by_name[k] for k in w.SINGLES[::1 if role_o == 0 else -1])
        ans.update(single_copy=h[:, :, 1]-other[:, :, 1], single_success=h[:, :, 0]-other[:, :, 0])
    else:
        ans.update(sql=y[:, :, :, 6].mean(2), truncation=y[:, :, :, 8].mean(2))
    return ans


def priority(by_name, sign, sql):
    y = np.stack([by_name[q] for q in w.PLAIN], axis=2)
    index = 0 if sql else 9
    ans = common(y, index)
    x, z = y[:, :, 0], y[:, :, 1]
    ans.update(D=(x[:, :, index]-z[:, :, index])*sign[None],
               strict_D=(x[:, :, 4]-z[:, :, 4])*sign[None],
               screened_D=(x[:, :, 0]-z[:, :, 0])*sign[None],
               switch=np.abs(x[:, :, index]-z[:, :, index]),
               first_both=x[:, :, 1]*z[:, :, 2], last_both=x[:, :, 2]*z[:, :, 1])
    return ans


def analyze(panels, grid):
    results = {}
    complete = {}
    for env, model in sorted({z[:2] for z in grid}):
        panel = panels[env]
        sql = env in e.N
        g = np.array(panel["groups"])
        sign = np.array(panel["correct"])[:, 0]*2-1
        masks = {"conflict": np.ones(len(g), dtype=bool)}
        if sql:
            masks["executable"] = np.asarray(panel["valid"], bool)
        samplers = {}

        def rates(estimates, n):
            out = {}
            for k, mask in masks.items():
                if (k, n) not in samplers:
                    samplers[k, n] = Paired(g[mask], n, 1223)
                out[k] = {metric: samplers[k, n].effect(y[:, mask]) for metric, y in estimates.items()}
            return out

        for test, labels in (("tag", (*w.SOURCE, "base")), ("position", (*w.POSITION, "base"))):
            if test == "position" and model not in w.NEW:
                continue
            arrays, arms, keys = {}, {}, {}
            for role in labels:
                trials = grid.get((env, model, role))
                if not trials:
                    continue
                keys[role] = sorted(trials)
                by_name = {name: np.stack([trials[s][name] for s in keys[role]])
                           for name in next(iter(trials.values()))}
                y = (source(by_name, role, sign, sql) if test == "tag" else priority(by_name, sign, sql))
                if not sql and test == "position":
                    y["sql"] = np.stack([by_name[q][:, :, 6] for q in w.PLAIN], axis=2).mean(2)
                    y["truncation"] = np.stack([by_name[q][:, :, 8] for q in w.PLAIN], axis=2).mean(2)
                arrays[role] = y
                arms[role] = rates(y, len(trials))
            if not arms:
                continue
            first, second = labels[:2]
            obj = dict(arms=arms, seeds=keys)
            if first in arrays and second in arrays and keys[first] == keys[second]:
                a0, b0 = arrays[first], arrays[second]
                if test == "tag":
                    contrast = {k: (a0[k]+b0[k])/2 for k in a0}
                else:
                    contrast = {k: (a0[k]-b0[k])/2 for k in ("D", "strict_D", "screened_D")}
                    contrast["average"] = (a0["accuracy"]+b0["accuracy"])/2
                    contrast["priority"] = (a0["first_both"]+b0["last_both"])/2
                    contrast["reverse"] = (a0["last_both"]+b0["first_both"])/2
                obj["effect"] = rates(contrast, len(keys[first]))
                if keys[first] == list(SEEDS):
                    complete[env, model, test] = obj["effect"]["conflict"]["D"]["interval"][0] > 0
            results["/".join((env, model, test))] = obj
    decisions = {}
    for test in ("tag", "position"):
        main = [complete.get((env, model, test)) for env in e.N for model in w.NEW]
        if None not in main:
            decisions[test] = all(main)
    full = all(set(grid.get((env, model, role), {})) ==
               (set(SEEDS) if model in w.NEW and role not in ("base", "balanced") else {SEEDS[0]})
               for model in w.MODELS for env in t.DOMAINS
               for role in (*w.SOURCE, "base", *(w.POSITION if model in w.NEW else ())))
    return dict(results=results, decisions=decisions, full=full)


def test():
    # Half the time OLMo is correct. Reverse solver order and the keeper independently.
    grid = {}
    for role in ("A", "B", "first", "last", "equal"):
        arr = {}
        for name in w.DUAL if role in w.SOURCE else w.PLAIN:
            x = np.zeros((6, len(w.MATH_COLUMNS)), int)
            left = 0 if name.startswith("oq") else 1
            if role in w.SOURCE:
                chosen = int(name[-1] != role)
            else:
                chosen = left if role == "first" else 1-left
            x[:, 0] = np.array([1-chosen, chosen]*3)
            x[:, 1+chosen] = 1
            if role == "equal":
                x[:, 0], x[:, 1], x[:, 2] = 1, [1, 0]*3, [0, 1]*3
            x[:, 4] = x[:, 9] = x[:, 0]
            arr[name] = x
        grid["gsm", w.NEW[0], role] = {119301: arr}
    panels = {"gsm": dict(groups=list(range(6)), correct=[[1, 0], [0, 1]]*3)}
    result = analyze(panels, grid)
    assert not result["full"] and not result["decisions"]
    tag = result["results"]["gsm/"+w.NEW[0]+"/tag"]
    plain = result["results"]["gsm/"+w.NEW[0]+"/position"]
    for k in ("D", "role_both", "correct_role"):
        assert tag["effect"]["conflict"][k]["mean"] == 100
    assert tag["effect"]["conflict"]["wrong_role"]["mean"] == 0
    assert plain["effect"]["conflict"]["D"]["mean"] == 100
    assert plain["arms"]["equal"]["conflict"]["D"]["mean"] == 0
    assert plain["arms"]["last"]["conflict"]["D"]["mean"] == -100
    # Distinguish raw parsing and screened output when all raw numbers are correct.
    for x in grid["gsm", w.NEW[0], "B"][119301].values():
        x[:, 9] = 1
    y = analyze(panels, grid)["results"]["gsm/"+w.NEW[0]+"/tag"]["effect"]["conflict"]
    assert y["D"]["mean"] == 50 and y["screened_D"]["mean"] == 100
    print("Both tag orientations, both proposal orders, tie contrast and parser check passed.")


def report(name, tags):
    panels, drafts, grid, runs = collect(tags)
    result = analyze(panels, grid)
    if name == "all":
        assert result["full"] and len(result["decisions"]) == 2
    files = [Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py", Path(r.__file__)]
    sources = {e.localpath(k): sha(k) for k in files}
    for model in {m for _, m, _ in grid}:
        sources.update((corrected if model == corrected.MODEL else w).pins(model))
    freeze(OUT/(name+".json"), dict(**result, panels=panels, drafts=drafts, sql=w.SQL,
           math=w.MATH_COLUMNS, labels=w.DUAL, plain=w.PLAIN, singles=w.SINGLES, runs=runs,
           job=os.environ["SLURM_JOB_ID"], sources=sources))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
