"""Cross visibility with the number of distinct role-specific decisions."""
from collections import defaultdict
from pathlib import Path
import os
import sqlite3
import sys

import numpy as np

import bridge1221 as w
import report1209 as r
import render1220 as templates
from bxproof import tasks
from intervals1168 import Paired
from bridge1221 import a, e, l, v, ROOT, OUT, VIEWS, TAGS, DESIGNS, hx, load, sha, freeze

COLUMNS = ("success", "copy", "valid", "tokens")


def collect(tags):
    panels, offers, drafts, render = r.draft_stats()
    for env in e.N:
        p = panels[env]
        p["distinct"] = [int(x != y and w.MISSING not in (x, y)) for x, y in zip(
            offers[env]["o37"], offers[env]["gemma412"], strict=True)]
    grid, runs, fixed, tokenizers, anchors = defaultdict(dict), {}, {}, {}, {}
    source = e.amended.resources()
    for worker in ("choose1217", "bridge1221"):
        baseline = worker == "choose1217"
        for t in tasks(tags, worker):
            if baseline:
                single, model, seed, role = v.parse(t["args"])
                if role not in TAGS:
                    continue
                design = "two595"
                info, meta, raw = v.verified(t)
                node = v.OUT/t["job"]
            else:
                model, seed, design, role = w.parse(t["args"])
                info, meta, raw = w.verified(t)
                node = OUT/t["job"]
            if model not in tokenizers:
                tokenizers[model] = l.c.get_tokenizer(model)
            tk = tokenizers[model]
            if baseline:
                if (model, seed, role) not in anchors:
                    anchors[model, seed, role] = w.training(tk, source, seed, design, role)[1]
                training = anchors[model, seed, role]
                assert info["training"]["history"] == training["history"]
            else:
                training = info["training"]
            def same(key, value):
                assert fixed.setdefault((model, key), value) == value, key
            same("hardware", info["device"])
            same((seed, "before"), info["state"]["before"])
            same((seed, design, role), info["state"]["after"])
            same((seed, design, "fixed"), training["fixed"])
            for k in ("order", "targets"):
                same((seed, k), training["fixed"][k])
            for k in ("dose", "active"):
                same((seed, design[3:], k), training["fixed"][k])
            same((seed, design[:3], "inputs"), training["fixed"]["inputs"])
            assert training["copies"][TAGS.index(role)] == 768*training["fixed"]["visible"]
            outputs = {}
            for env in ([single] if baseline else e.N):
                pop = info["population"] if baseline else info["population"][env]
                same((env, "population"), pop)
                assert pop["render"] == render[env, model]
                assert pop["drafts"] == hx(offers[env])
                n = e.N[env]
                keep = v.prepare(env, tk)[0] if pop["missing"] else list(range(n))
                assert hx(keep) == pop["retained"]
                size = len(tk)
                columns = []
                for view in VIEWS:
                    solver = view[:-1]
                    key = view if baseline else env+"_"+view
                    stat = info["metrics"][key]
                    same((env, view, "prompts"), stat["inputs"])
                    tokens = a.read(node/(key+".jsonl.gz"))
                    assert len(keep) == len(tokens) == stat["n"] and sum(map(len, tokens)) == stat["out"]
                    texts, lengths = [None]*n, [0]*n
                    for i, z in zip(keep, tokens, strict=True):
                        texts[i], lengths[i] = a.parse(tk, z, size), len(z)
                    assert hx(texts) == stat["all_outputs"]
                    grades = raw[view] if baseline else raw[env][view]
                    seq = []
                    for i, item in enumerate(grades):
                        assert item["scorable"] == panels[env]["scorable"][i]
                        draft = offers[env][solver][i]
                        copy = bool(texts[i]) and draft != w.MISSING and texts[i] == draft
                        if copy:
                            assert item["success"] == panels[env]["proposals"][solver]["correct"][i]
                        seq.append([int(item["success"]), int(copy), int(item["valid"]), lengths[i]])
                    columns.append(seq)
                x = np.stack(columns, axis=1)
                assert x.shape == (n, 4, len(COLUMNS))
                cell = grid[env, model, design, role]
                assert seed not in cell
                cell[seed] = x
                outputs[env] = x.tolist()
            assert t["job"] not in runs
            runs[t["job"]] = dict(meta, common=training, outcomes=outputs, population=info["population"],
                                  padded=load(node/"bill.json")["padded"])
            print("verified", worker, t["job"], model, seed, design, role, flush=True)
    assert runs
    return panels, drafts, grid, runs


def metrics(y):
    a0, a1, b0, b1 = [y[:, :, j, :] for j in range(4)]
    bothA, bothB = a0[:, :, 1]*b0[:, :, 1], a1[:, :, 1]*b1[:, :, 1]
    out = dict(both=bothA-bothB)
    for kind, j in (("copy", 1), ("execution", 0), ("valid", 2)):
        out["o37_"+kind] = a0[:, :, j]-a1[:, :, j]
        out["gemma_"+kind] = b0[:, :, j]-b1[:, :, j]
    out["value_difference"] = out["gemma_execution"]-out["o37_execution"]
    return out, dict(both_A=bothA, both_B=bothB,
                     success_switch=(np.abs(a0[:, :, 0]-a1[:, :, 0])+np.abs(b0[:, :, 0]-b1[:, :, 0]))/2)


def minus(x, y, scale=1):
    return {k: scale*(v0-y[k]) for k, v0 in x.items()}


def analyze(panels, grid):
    results = {}
    for env, panel in panels.items():
        g = np.asarray(panel["groups"])
        whole = np.ones(len(g), bool)
        diff = np.asarray(panel["distinct"], bool)
        data = panel["proposals"]
        conflict = diff & (np.asarray(data["o37"]["correct"]) != np.asarray(data["gemma412"]["correct"]))
        memo = {}
        def ci(y, mask):
            key = (len(y), mask.tobytes())
            if key not in memo:
                memo[key] = Paired(g[mask].tolist(), len(y), 1221)
            return memo[key].effect(y[:, mask])
        def stats(d):
            out = {k: ci(x, diff if k.startswith("both") else whole) for k, x in d.items()}
            if "both" in d:
                out["conflict"] = ci(d["both"], conflict)
            return out
        for model in v.MODELS:
            present = {(key[2], key[3]): trials for key, trials in grid.items() if key[:2] == (env, model)}
            if not present:
                continue
            assert len(present) == 8
            seeds = sorted(present["two595", "A"])
            assert all(sorted(d) == seeds for d in present.values())
            allf = {}
            cells = {}
            for design in DESIGNS:
                sides = []
                for label in TAGS:
                    arr = np.stack([present[design, label][s] for s in seeds])
                    d, levels = metrics(arr)
                    cells[design+"/"+label] = dict(letter=stats(d), levels=stats(levels))
                    sides.append(d)
                allf[design] = minus(*sides, scale=.5)
            for vis in ("one", "two"):
                allf[vis+"_density"] = minus(allf[vis+"595"], allf[vis+"48"])
            for n in ("48", "595"):
                allf["visibility_"+n] = minus(allf["two"+n], allf["one"+n])
            allf["interaction"] = minus(allf["two_density"], allf["one_density"])
            assert np.allclose(allf["interaction"]["both"],
                               allf["visibility_595"]["both"]-allf["visibility_48"]["both"])
            name = env+"/"+model
            effects = {k: stats(z) for k, z in allf.items()}
            results[name] = dict(seeds=seeds, n=len(g), distinct=int(diff.sum()), conflicts=int(conflict.sum()),
                                 cells=cells, effects=effects)
            print(name, {d: round(effects[d]["both"]["mean"], 3) for d in DESIGNS}, flush=True)
    return results


def test():
    panel = dict(groups=[0, 0, 1, 1, 2, 2], distinct=[1]*6,
                 proposals={k: dict(correct=[u, 1-u]*3) for u, k in enumerate(("o37", "gemma412"))})
    grid = {}
    for i, design in enumerate(DESIGNS):
        for v0, label in enumerate(TAGS):
            x = np.zeros((6, 4, len(COLUMNS)))
            x[:2*i, v0::2, 1] = 1
            grid["toy", "qwen3", design, label] = {119301: x}
    out = analyze(dict(toy=panel), grid)["toy/qwen3"]["effects"]
    assert out["two595"]["both"]["mean"] == out["two595"]["gemma_copy"]["mean"] == 100
    assert np.isclose(out["interaction"]["both"]["mean"], 0)
    assert np.isclose(out["visibility_48"]["both"]["mean"], 100/3)
    print("Checked role reversal, conditioning, both displays and factor contrasts.")


def report(name, tags):
    with templates.by_model():
        panels, drafts, grid, runs = collect(tags)
    results = analyze(panels, grid)
    if name == "all":
        assert len(results) == 4 and all(x["seeds"] == [119301, 119302, 119303] for x in results.values())
    files = [Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py", Path(r.__file__), Path(templates.__file__)]
    freeze(OUT/(name+".json"), dict(results=results, panels=panels, drafts=drafts, views=VIEWS,
           columns=COLUMNS, runs=runs, job=os.environ["SLURM_JOB_ID"],
           sources={**w.pins(), **{e.localpath(k): sha(k) for k in files}}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
