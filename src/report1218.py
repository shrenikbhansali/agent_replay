"""Do opposite presentations of the same balanced archive teach opposite roles?"""
from collections import defaultdict
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

import order1218 as w
import report1209 as r
from bxproof import tasks
from intervals1168 import Paired
from order1218 import a, e, p, v, l, OUT, ROOT, VIEWS, ORDERS, sha, hx, load, freeze

COLUMNS = ("pass", "valid", "strict", "copy_o", "copy_q", "copy_g", "tokens", "cut", "limit")
SEEDS = (119301, 119302, 119303)


def collect(tags):
    panels, offers, drafts, schemas = r.draft_stats()
    index = p.check()
    assert index == p.cohort(panels)
    for env, panel in panels.items():
        panel["time"] = v.audit.required()["record"][env]["time_sensitive"]
    grid, runs, fixed, tokenizers, kept = defaultdict(dict), {}, {}, {}, {}
    for t in tasks(tags, "order1218"):
        info, meta, raw = w.verified(t)
        model, seed, order = w.parse(t["args"])
        job = t["job"]
        node = OUT/job

        def same(k, x):
            assert fixed.setdefault((model, k), x) == x, k

        same("enrollment", info["population"])
        same("device", info["device"])
        same((seed, "start"), info["state"]["before"])
        assert info["state"]["after"] != info["state"]["before"]
        tr = info["training"]
        for k in ("archive", "basis", "stats"):
            same((seed, k), tr[k])
        assert tr["changes"] == (0 if order.startswith("block") else 594)
        assert tr["late_counts"][int(order.endswith("B"))] == (595 if order.startswith("block") else 298)
        assert tr["copies"][0] == tr["copies"][1][::-1] and sum(tr["copies"][1]) == 1882
        assert tr["stats"]["n"] == 6144 and tr["stats"]["steps"] == 768
        if model not in tokenizers:
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        ys = {}
        for env, n in e.N.items():
            pop = info["population"][env]
            assert pop["render"] == schemas[env, model] and pop["drafts"] == hx(offers[env])
            if (model, env) not in kept:
                kept[model, env] = v.prepare(env, tk)[0] if pop["missing"] else list(range(n))
            keep = kept[model, env]
            mask = set(index[env]["selected"])
            subset = [i for i in keep if i in mask]
            assert hx(keep) == pop["retained"] and hx(subset) == pop["chosen"] and pop["dual"] == len(subset)
            columns = []
            for j, view in enumerate(VIEWS):
                key = env+"_"+view
                ids = keep if j < 2 else subset
                metric = info["metrics"][key]
                same((key, "inputs"), metric["inputs"])
                tokens = a.read(node/(key+".jsonl.gz"))
                assert metric["ids"] == hx(ids) and metric["n"] == len(tokens) == len(ids)
                assert sum(map(len, tokens)) == metric["out"]
                texts, cut, size = [None]*n, [0]*n, [0]*n
                for i, z in zip(ids, tokens, strict=True):
                    texts[i] = a.parse(tk, z, len(tk))
                    cut[i], size[i] = int(z[-1] != tk.eos_token_id), len(z)
                assert hx(texts) == metric["complete"]
                seq = []
                for i, x in enumerate(raw[env][view]):
                    assert x["scorable"] == panels[env]["scorable"][i]
                    flags = []
                    for provider in r.PROPOSERS:
                        draft = offers[env][provider][i]
                        flag = bool(texts[i]) and draft != "[no complete query]" and texts[i] == draft
                        if flag:
                            assert x["success"] == panels[env]["proposals"][provider]["correct"][i]
                        flags.append(int(flag))
                    seq.append([int(x["success"]), int(x["valid"]), int(x["strict"]),
                                *flags, size[i], cut[i], int(x["status"] == "limit")])
                columns.append(seq)
            y = np.stack(columns, axis=1)
            assert y.shape == (n, len(VIEWS), len(COLUMNS))
            assert not y[~np.isin(np.arange(n), subset), 2:].any()
            assert seed not in grid[env, model, order]
            grid[env, model, order][seed] = y
            ys[env] = y.tolist()
        assert job not in runs
        runs[job] = dict(meta, grades=ys, population=info["population"], padded=load(node/"bill.json")["padded"])
        print("checked", job, model, order, seed, flush=True)
    for model in v.MODELS:
        for seed in SEEDS:
            here = [item for item in runs.values() if item["model"] == model and item["seed"] == seed]
            assert len({item["inputs"]["history"] for item in here}) == len(here)
    return panels, drafts, grid, runs


def series(y, gold, sign):
    """Orient a single fit by the letter in the arm name. Preserve literal differences too."""
    assert sign in (-1, 1)
    x, z = y[:, :, 0], y[:, :, 1]
    pos, neg = (x, z) if sign > 0 else (z, x)
    single = dict(D=x[:, :, 5]-z[:, :, 5], copy=pos[:, :, 5]-neg[:, :, 5],
                  early=neg[:, :, 5], late=pos[:, :, 5], success=pos[:, :, 0]-neg[:, :, 0],
                  pass_late=pos[:, :, 0], pass_early=neg[:, :, 0], valid=(pos[:, :, 1]+neg[:, :, 1])*.5,
                  switch=np.abs(x[:, :, 0]-z[:, :, 0]), loss=(pos[:, :, 0] < neg[:, :, 0]).astype(float),
                  gain=(pos[:, :, 0] > neg[:, :, 0]).astype(float))
    dual = y[:, :, 2:].reshape(*y.shape[:2], 2, 2, -1)
    a0, b0 = dual[:, :, :, int(sign < 0)], dual[:, :, :, int(sign > 0)]
    right = (gold[:, 0]-gold[:, 1])[None, :, None]
    diff = (a0[:, :, :, 0]-b0[:, :, :, 0])*right
    choices = dict(value=diff.mean(2), first_o=diff[:, :, 0], first_q=diff[:, :, 1],
                   follow_both=(a0[:, :, :, 3]*b0[:, :, :, 4]).mean(2),
                   avoid_both=(a0[:, :, :, 4]*b0[:, :, :, 3]).mean(2),
                   switch=np.abs(a0[:, :, :, 0]-b0[:, :, :, 0]).mean(2))
    return dict(gemma=single, conflict=choices)


def combine(x, y, sign):
    return {s: {k: (a+sign*y[s][k])/(2 if sign > 0 else 1) for k, a in item.items()}
            for s, item in x.items()}


def absolute(sampler, pair):
    """Mean of two absolute signed rates, taking the magnitude within each fit first."""
    d = np.stack([x["gemma"]["D"] for x in pair])
    t = np.abs(d.mean(2)).mean(0)
    b = np.stack([sampler.weights @ (v0 @ sampler.inc).T for v0 in d])
    avg = np.abs(b).mean(0)
    return dict(mean=100*float(t.mean()), by_seed=(100*t).tolist(),
                interval=np.percentile((avg*sampler.seeds).sum(1)*100, [2.5, 97.5]).tolist())


def analyze(panels, grid):
    results = {}
    for env, panel in panels.items():
        g = np.asarray(panel["groups"])
        all_ids = np.ones(len(g), dtype=bool)
        gold, masks, counts = r.enrollment(panel)
        clean = ~np.asarray(panel["time"], bool)
        for m in v.MODELS:
            part = {key: grid[env, m, key] for key in ORDERS if (env, m, key) in grid}
            if not part:
                continue
            assert set(part) == set(ORDERS)
            seeds = sorted(part["blockA"])
            assert seeds and all(sorted(d) == seeds for d in part.values())
            samples = {}

            def ci(mask):
                key = mask.tobytes()
                if key not in samples:
                    samples[key] = Paired(g[mask].tolist(), len(seeds), 1218)
                return samples[key]

            def effects(data):
                out = {}
                for section, metrics in data.items():
                    mask = masks["disagree"] if section == "conflict" else all_ids
                    out[section] = {name: ci(mask).effect(q[:, mask]) for name, q in metrics.items()}
                    if section == "gemma":
                        assert np.allclose(metrics["success"], metrics["gain"]-metrics["loss"])
                        assert np.allclose(metrics["switch"], metrics["gain"]+metrics["loss"])
                out["clean"] = {k: ci(clean).effect(data["gemma"][k][:, clean])
                                for k in ("copy", "success", "switch")}
                for k, mask in (("conflicts", masks["disagree"] & clean), ("valid", masks["executable"])):
                    if np.unique(g[mask]).size >= 2:
                        out["clean"][k] = ci(mask).effect(data["conflict"]["value"][:, mask])
                out["omit_database"] = r.leave_one(data["gemma"]["copy"], g)
                return out

            fits = {key: series(np.stack([d[s] for s in seeds]), gold, 1 if key.endswith("A") else -1)
                    for key, d in part.items()}
            result = dict(seeds=seeds, n=len(g), counts=counts, arms={k: effects(z) for k, z in fits.items()})
            summaries = {}
            for group in ("block", "mix"):
                pair = [fits[group+t] for t in v.TAGS]
                summaries[group] = combine(*pair, 1)
                result[group] = dict(effects(summaries[group]), absolute=absolute(ci(all_ids), pair))
            result["change"] = effects(combine(summaries["block"], summaries["mix"], -1))
            name = env+"/"+m
            results[name] = result
            print(name, {k: [round(x, 3) for x in result[k]["gemma"]["copy"]["by_seed"]]
                         for k in ("block", "mix", "change")}, flush=True)
    assert results
    decisions = {}
    complete = len(results) == 4 and all(q["seeds"] == list(SEEDS) for q in results.values())
    if complete:
        for label, key in (("recency", "block"), ("attenuation", "change")):
            decisions[label] = all(q[key]["gemma"]["copy"]["interval"][0] > 0 for q in results.values())
        decisions["both"] = all(decisions.values())
    return dict(results=results, full=complete, decisions=decisions)


def test():
    panel = dict(groups=[0, 0, 1, 1, 2, 2], time=[0]*6)
    panel["proposals"] = {m: dict(correct=[x, 1-x]*3, valid=[1]*6, missing=[0]*6)
                          for x, m in enumerate(v.MODELS)}
    def fixture(mode, orient):
        x = np.zeros((6, 6, len(COLUMNS)))
        ok = np.array([0, 1]*3)
        flag = 0 if mode == "mix" else orient
        x[:, flag, 5] = 1
        x[:, flag, 0] = ok
        x[:, 1-flag, 0] = 1-ok
        for i in (2, 4):
            x[:, i+flag, 3] = x[:, i+1-flag, 4] = 1
            x[:, i+flag, 0] = ok
            x[:, i+1-flag, 0] = 1-ok
        return x
    grid = {("toy", v.MODELS[0], kind+t): {SEEDS[0]: fixture(kind, i)}
            for i, t in enumerate(v.TAGS) for kind in ("mix", "block")}
    d = analyze({"toy": panel}, grid)
    assert not d["full"] and not d["decisions"]
    s = d["results"]["toy/"+v.MODELS[0]]
    assert s["block"]["gemma"]["copy"]["mean"] == s["change"]["gemma"]["copy"]["mean"] == 100
    assert s["mix"]["gemma"]["copy"]["mean"] == 0 and s["mix"]["absolute"]["mean"] == 100
    assert s["block"]["conflict"]["value"]["mean"] == s["block"]["conflict"]["follow_both"]["mean"] == 100
    assert s["mix"]["conflict"]["value"]["mean"] == 0 and s["block"]["gemma"]["switch"]["mean"] == 100
    print("Directions, signed effects and uncanceled absolute preference verified.", flush=True)


def report(name, tags):
    panels, drafts, grid, runs = collect(tags)
    result = analyze(panels, grid)
    if name == "all":
        assert result["full"]
    files = [Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py"]
    freeze(OUT/(name+".json"), dict(**result, panels=panels, drafts=drafts, views=VIEWS, columns=COLUMNS,
           runs=runs, job=os.environ["SLURM_JOB_ID"],
           sources={**w.pins(), **{e.localpath(k): sha(k) for k in files}}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
