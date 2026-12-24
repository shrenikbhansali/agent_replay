"""Pair published interactive outcomes and alternative suggestions by room/query and seed."""
import copy
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import decision1202 as decision
import report1198 as r
import report1202 as native
import report1206 as d
import transfer1214 as w
from bxproof import ROOT, confirm, freeze, load, sha, tasks
from intervals1168 import Paired
from transfer1214 import OUT, PLAN, data, hx, p

VIEWS = ("none", "cue")


def collect(tags):
    panels, ids, starts, prompts, fixed, runs = {}, {}, {}, {}, {}, {}
    arms = defaultdict(dict)
    for task in tasks(tags, "transfer1214"):
        job, args = task["job"], task["args"]
        node = OUT / job
        info, meta = confirm(OUT, task)
        env, m, seed, method, src = w.origin(args)
        panel, tag, prev = args
        assert info["args"] == args and info["source"] == src["args"]
        with d.configuration(env, m):
            assert info["pins"] == w.pins(args, src)
        assert task["gpu"] == "h200" and meta["model"] == m and meta["seed"] == seed
        assert meta["device"] == src["device"] == info["device"]
        assert info["state"] == src["state"] and info["training"] == src["training"]
        test = info["training"]
        assert test["change"] == method
        if method == "reverse":
            assert test["exchanges"] == test["fixed"]["eligible"]
        elif method == "half":
            assert 0 < test["exchanges"] < test["fixed"]["eligible"]
        else:
            assert test["exchanges"] == 0
        def same(field, v):
            assert fixed.setdefault((env, m, seed, field), v) == v, field
        for key in ("targets", "batches", "eligible", "games", "decisions"):
            same(key, test["fixed"][key])
        if method not in p.MODES:
            same("fixed", test["fixed"])
        same("initial", src["state"]["before"])
        same(("adapter", method), [prev, src["state"]["after"]])
        if panel not in panels:
            paneldata, keys, stamp = native.subgroup(env, panel)
            rows = data.records(panel)
            assert keys == [z["key"] for z in rows]
            keep = [z["status"] == "eligible" for z in rows]
            selected = [k for k, ok in zip(keys, keep, strict=True) if ok]
            record = load(data.PANEL)["data"][panel]
            assert record["eligible"] == hx(selected) and stamp == record["members"]
            panels[panel] = dict(paneldata, eligible=keep, members=stamp, reasons=record["status"])
            ids[panel] = (keys, hx(selected), len(selected), hx([z["start"] for z in rows]))
        keys, khash, n, initial = ids[panel]
        assert info["members"] == panels[panel]["members"]
        val = load(node / "validation.json")
        assert val["verifier"] == meta["verifier"] and val["receipt"] == info["receipt"]
        audit = val["audit"]
        arr = []
        for v in VIEWS:
            rows = d.b.b.readrows(node / (v+".jsonl.gz"))
            y = r.outcomes(env, rows, keys, info["metrics"][v])
            h = hx([z["steps"][0]["before"] for z in rows])
            assert starts.setdefault(panel, h) == h == initial
            if env == "alf":
                a = audit[v]
                assert a["wins"] == int(y[:, 0].sum()) and a["keys"] == hx(keys)
                assert a["split"] == "valid_" + panel and a["tasks"] == len(y)
                assert a["errors"] == int(y[:, 3].sum()) and a["actions"] == int(y[:, 4].sum())
            arr.append(y)
        if env == "shop":
            a = audit["rewards"]
            assert a["n"] == 2*len(keys)
            assert a.get("settled", 0) == sum(x[:, 3].sum() for x in arr)
            assert a["actions"] == sum(x[:, 2].sum() for x in arr)
        responses, counts = [], []
        for v in d.VIEWS:
            x = load(node / (v + ".json"))
            metric = info["probe"][v]
            assert x["keys"] == khash and len(x["counts"]) == n == metric["n"]
            assert x["prompts"] == metric["prompts"] == prompts.setdefault((panel, m, v), x["prompts"])
            assert np.array_equal(np.sum(x["counts"], axis=0), metric["sum"])
            counts.append(x["counts"])
            responses.append(x["responses"])
        outcomes, probe = np.stack(arr, axis=1), d.compute(counts, responses)
        key = (panel, m, method)
        assert job not in runs and seed not in arms[key]
        runs[job] = dict(meta, outcomes=outcomes.tolist(), probe=probe.tolist(), weights=info["state"],
                         source=info["source"], validation=sha(node / "validation.json"),
                         padded=load(node / "bill.json")["padded"])
        arms[key][seed] = (outcomes, probe)
    assert runs
    return panels, arms, runs


def summarize(env, panel, items, memo, contrast):
    g = panel["groups"]
    eligible = [v for v, ok in zip(g, panel["eligible"], strict=True) if ok]
    # Reuse full-task cluster draws even if one query has no eligible starts.
    # Renormalize each draw using only its selected starts. No reindexed groups.
    n = len(items)
    if n not in memo:
        full = Paired(g, n, 1214)
        selected = copy.copy(full)
        selected.inc = full.inc[np.asarray(panel["eligible"], bool)]
        selected.shape = (n, len(eligible))
        mass = full.weights @ selected.inc.sum(0)
        assert np.all(mass > 0) and len(set(eligible)) > 1
        selected.weights = full.weights / mass[:, None]
        memo[n] = full, selected
    ci, sub = memo[n]
    assert np.array_equal(ci.seeds, sub.seeds)
    y = np.stack([z[0] for z in items])
    z = np.stack([z[1] for z in items])
    scores = {}
    for i, k in enumerate(r.COLUMNS[env]):
        scale = 100 if k in ("success", "checkout", "ten") else 1
        a, b = y[:, :, 0, i], y[:, :, 1, i]
        scores[k] = {v: ci.effect(x, scale) for v, x in
                     [("none", a), ("cue", b), ("equal", (a+b)/2), ("interaction", a-b)]}
    scores["response"] = {name: sub.effect(z[:, :, j]) for j, name in enumerate(d.COLS)}
    if contrast:
        scores["response"]["both"]["omit_one_group"] = decision.ranges(z[:, :, 0], eligible)
        for i, v in enumerate(VIEWS):
            scores["success"][v]["omit_one_group"] = decision.ranges(y[:, :, i, 0], g)
        a, b, c = -z[:, :, 0], y[:, :, 0, 0], y[:, :, 1, 0]
        def margin(drop, solo, assisted):
            return 100*(drop-np.maximum(np.abs(solo), np.abs(assisted)))
        boot = zip(sub.dist(a), ci.dist(b), ci.dist(c), strict=True)
        limits = [np.percentile(margin(*sample), [2.5, 97.5]).tolist() for sample in boot]
        scores["separation"] = dict(mean=float(margin(a.mean(), b.mean(), c.mean())),
                                    interval=limits[0], fixed_seeds=limits[1],
                                    by_seed=margin(a.mean(1), b.mean(1), c.mean(1)).tolist())
    return scores


def analyze(panels, arms):
    cells, contrasts = {}, {}
    for panel, info in panels.items():
        memo = {}
        env = data.PANELS[panel]
        for model in ("o37", "qwen3"):
            choices = {key[2]: v for key, v in arms.items() if key[:2] == (panel, model)}
            title = f"{panel}/{model}/"
            for name, arm in choices.items():
                seeds = sorted(arm)
                values = [arm[k] for k in seeds]
                cells[title + name] = dict(seeds=seeds, estimates=summarize(env, info, values, memo, False),
                    successes=[q[:, :, 0].sum(0).astype(int).tolist() for q, _ in values],
                    both=[int(z[:, 0].sum()) for _, z in values])
            for i, j in [("reverse", "factual"), ("half", "factual"), ("hidden", "shown"),
                         ("factual", "shown"), ("factual", "hidden")]:
                if i not in choices or j not in choices:
                    continue
                a, b = choices[i], choices[j]
                seeds = sorted(set(a) & set(b))
                if not seeds:
                    continue
                items = [tuple(y-x for y, x in zip(a[s], b[s], strict=True)) for s in seeds]
                rec = summarize(env, info, items, memo, True)
                name = title + i + "_vs_" + j
                contrasts[name] = dict(seeds=seeds, estimates=rec)
                print(name, seeds, [round(q["mean"], 2) for q in (rec["response"]["both"],
                      rec["success"]["none"], rec["success"]["cue"], rec["separation"])], flush=True)
    primary = {}
    for panel in ("unseen", "test"):
        env = data.PANELS[panel]
        for model in ("o37", "qwen3"):
            label = f"{panel}/{model}/reverse_vs_factual"
            x = contrasts.get(label)
            if x is None or x["seeds"] != [p.SEED[env]+k for k in (1, 2, 3)]:
                continue
            primary[label] = x["estimates"]["response"]["both"]["interval"][1] < -10
    return dict(cells=cells, contrasts=contrasts, primary=primary,
                all_four=all(primary.values()) if len(primary) == 4 else None)


def test():
    panel = dict(groups=[1, 2, 1, 2, 1], eligible=[True, True, False, True, True])
    arms = defaultdict(dict)
    for k in range(1, 4):
        for m in ("o37", "qwen3"):
            for pl in ("unseen", "test"):
                env = data.PANELS[pl]
                for a in ("reverse", "factual"):
                    y = np.zeros((5, 2, len(r.COLUMNS[env])))
                    z = np.zeros((4, len(d.COLS)))
                    z[:, 0] = int(a == "factual")
                    y[0, 0, 0] = int(a == "reverse")
                    arms[pl, m, a][p.SEED[env]+k] = (y, z)
    ans = analyze({"unseen": panel, "test": panel}, arms)
    assert ans["all_four"]
    for row in ans["contrasts"].values():
        rec = row["estimates"]
        np.testing.assert_allclose([rec["separation"]["mean"], *rec["separation"]["interval"]], [80., 200/3, 100.])
        assert rec["response"]["both"]["omit_one_group"] == [-100., -100.]
    del arms["test", "o37", "factual"]
    assert analyze({"unseen": panel, "test": panel}, arms)["all_four"] is None
    print("Checked missing comparisons, unequal subsets, direction, shared bootstrap and leave-one-out.")


def report(name, tags):
    panels, arms, runs = collect(tags)
    out = analyze(panels, arms)
    refs = [Path(__file__), PLAN, data.PANEL, data.PROOF, ROOT/"src/bxproof.py", ROOT/"src/intervals1168.py"]
    refs += [Path(m.__file__) for m in (data, decision, w, p, d, native, r)]
    freeze(OUT / (name + ".json"), dict(**out, panels=panels, columns=r.COLUMNS, probe_columns=d.COLS,
           views=VIEWS, runs=runs, job=os.environ["SLURM_JOB_ID"],
           sources={str(k.relative_to(ROOT)): sha(k) for k in refs}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
