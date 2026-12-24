"""Did the assigned solver identity change arbitration, holding both programs fixed?"""
from collections import defaultdict
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

import choose1217 as w
import report1209 as r
from bxproof import freeze, load, sha, tasks
from choose1217 import ROOT, OUT, e, audit, hx, MODELS, TAGS, VIEWS
from intervals1168 import Paired

COLUMNS = ("success", "valid", "strict", "copy_o", "copy_q", "copy_g", "tokens", "truncated", "limit")
CHANGED = ("oq", "qo", "o37", "gemma412", "position_A", "position_B")


def collect(tags):
    panels, offers, drafts, schema = r.draft_stats()
    clock = audit.required()
    for env, panel in panels.items():
        panel["time"] = clock["record"][env]["time_sensitive"]
        panel["distinct"] = [x != y for x, y in zip(offers[env]["o37"], offers[env]["qwen3"], strict=True)]
    grid = defaultdict(dict)
    runs, fixed, tokenizers, retained = {}, {}, {}, {}
    for t in tasks(tags, "choose1217"):
        info, meta, raw = w.verified(t)
        env, model, seed, role = w.parse(t["args"])
        job = t["job"]
        node = OUT / job
        assert info["population"]["render"] == schema[env, model]
        assert info["population"]["drafts"] == hx(offers[env])
        def same(k, val):
            assert fixed.setdefault((model, k), val) == val, k
        same("hardware", info["device"])
        same((seed, "init"), info["state"]["before"])
        same((seed, role), (info["state"], info["training"]))
        same((env, "enrolled"), info["population"])
        if role == "base":
            assert info["state"]["before"] == info["state"]["after"] and info["training"] is None
        else:
            assert info["state"]["before"] != info["state"]["after"]
            ds = info["training"]
            for key in ("fixed", "stats", "inputs"):
                same((seed, key), ds[key])
            assert ds["fixed"]["copies"] == 1882 and ds["fixed"]["steps"] == 384
            if role in TAGS:
                assert ds["by_label"][TAGS.index(role)] == 1536
            else:
                assert sorted(ds["by_label"]) == [940, 942]
        if model not in tokenizers:
            tokenizers[model] = w.l.c.get_tokenizer(model)
        tk = tokenizers[model]
        n, size = e.N[env], len(tk)
        if info["population"]["missing"]:
            if (env, model) not in retained:
                kept, pop, _ = w.prepare(env, tk)
                assert pop == info["population"]
                retained[env, model] = kept
            ids = retained[env, model]
        else:
            ids = list(range(n))
        assert hx(ids) == info["population"]["retained"]
        columns, responses = [], []
        for view in VIEWS:
            metric = info["metrics"][view]
            same((env, view, "prompts"), metric["inputs"])
            ys = w.a.read(node/(view+".jsonl.gz"))
            assert len(ys) == len(ids) == metric["n"] and sum(map(len, ys)) == metric["out"]
            texts, length, cut = [None]*n, [0]*n, [0]*n
            for i, z in zip(ids, ys, strict=True):
                texts[i] = w.a.parse(tk, z, size)
                length[i], cut[i] = len(z), int(z[-1] != tk.eos_token_id)
            assert hx(texts) == metric["all_outputs"]
            responses.append(texts)
            row = []
            for i, v in enumerate(raw[view]):
                assert v["scorable"] == panels[env]["scorable"][i]
                assert v["empty"] == panels[env]["empty"][i]
                flags = []
                for adviser in r.PROPOSERS:
                    draft = offers[env][adviser][i]
                    copied = bool(texts[i]) and draft != "[no complete query]" and texts[i] == draft
                    if copied:
                        assert v["success"] == panels[env]["proposals"][adviser]["correct"][i]
                    flags.append(int(copied))
                row.append([int(v["success"]), int(v["valid"]), int(v["strict"]),
                            *flags, length[i], cut[i], int(v["status"] == "limit")])
            columns.append(row)
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3)]
        y = np.stack(columns, axis=1)
        changes = np.array([[int(x != z) for x, z in zip(responses[i], responses[j], strict=True)]
                            for i, j in pairs]).T
        assert y.shape == (n, 8, len(COLUMNS)) and changes.shape == (n, len(CHANGED))
        for k, (i, j) in enumerate(pairs):
            assert np.all(np.abs(y[:, i, 0]-y[:, j, 0]) <= changes[:, k])
        assert seed not in grid[env, model, role] and job not in runs
        grid[env, model, role][seed] = (y, changes)
        runs[job] = dict(meta, outcomes=y.tolist(), changed=changes.tolist(), population=info["population"],
                         padded=load(node/"bill.json")["padded"] if role != "base" else 0)
        print("checked", job, env, model, role, seed, flush=True)
    assert runs
    return panels, grid, drafts, runs


def components(y, text, gold, favor):
    """For the B orientation reverse label *assignments* within each fixed program order."""
    assert y.ndim == 4 and y.shape[2:] == (8, len(COLUMNS))
    assert np.all((gold == 0) | (gold == 1)) and gold.shape == (y.shape[1], 2)
    role = TAGS.index(favor)
    # Last binary axis identifies whether OLMo is tagged A (0) or B (1).
    mu = y[:, :, :4, :].reshape(*y.shape[:2], 2, 2, len(COLUMNS))
    a, b = mu[:, :, :, role], mu[:, :, :, 1-role]  # OLMo favored, then Qwen favored
    direction = (gold[:, 0].astype(int) - gold[:, 1].astype(int))[None, :, None]
    d = (a[:, :, :, 0]-b[:, :, :, 0])*direction
    favor_good = np.where(direction == 1, a[:, :, :, 0], b[:, :, :, 0])
    favor_bad = np.where(direction == 1, b[:, :, :, 0], a[:, :, :, 0])
    first, second = mu[:, :, 0], mu[:, :, 1]
    # Each "both" is a joint response in two counterfactual, separately decoded trials.
    out = dict(effect=d.mean(2), good=favor_good.mean(2), bad=favor_bad.mean(2),
               o_first=d[:, :, 0], q_first=d[:, :, 1],
               obey_both=(a[:, :, :, 3]*b[:, :, :, 4]).mean(2),
               avoid_both=(a[:, :, :, 4]*b[:, :, :, 3]).mean(2),
               copy_favored=(a[:, :, :, 3]+b[:, :, :, 4]).mean(2)*.5,
               copy_other=(a[:, :, :, 4]+b[:, :, :, 3]).mean(2)*.5,
               label_change=text[:, :, :2].mean(2), position_change=text[:, :, 4:].mean(2),
               success_switched=np.abs(a[:, :, :, 0]-b[:, :, :, 0]).mean(2),
               position_switched=np.abs(first[:, :, :, 0]-second[:, :, :, 0]).mean(2),
               position_effect=(direction*(first[:, :, :, 0]-second[:, :, :, 0])).mean(2),
               first_both=(first[:, :, :, 3]*second[:, :, :, 4]).mean(2),
               second_both=(first[:, :, :, 4]*second[:, :, :, 3]).mean(2))
    allq = dict(o_favored=a[:, :, :, 0].mean(2), q_favored=b[:, :, :, 0].mean(2),
                equal=mu[:, :, :, :, 0].mean((2, 3)),
                o_minus_q=(a[:, :, :, 0]-b[:, :, :, 0]).mean(2),
                success_switched=out["success_switched"], label_change=out["label_change"],
                position_change=out["position_change"], valid=mu[:, :, :, :, 1].mean((2, 3)),
                strict=mu[:, :, :, :, 2].mean((2, 3)), truncated=mu[:, :, :, :, 7].mean((2, 3)))
    single = {}
    for name, j, col in (("o37", 4, 3), ("gemma412", 6, 5)):
        x, z = y[:, :, j+role], y[:, :, j+1-role]
        single[name] = dict(copy=x[:, :, col]-z[:, :, col], accuracy=x[:, :, 0]-z[:, :, 0],
                            keep=x[:, :, 0], revise=z[:, :, 0], switch=np.abs(x[:, :, 0]-z[:, :, 0]))
    return dict(conflict=out, all=allq, **single)


def average(left, right):
    return {view: {k: (val + right[view][k])/2 for k, val in terms.items()} for view, terms in left.items()}


def analyze(panels, grid):
    cells, effects, primary = {}, {}, {}
    for env, panel in panels.items():
        g = np.array(panel["groups"])
        gold, subsets, eligibility = r.enrollment(panel)
        mask = subsets["disagree"]
        assert np.all(np.asarray(panel["distinct"])[mask])
        whole = np.ones(len(g), bool)
        allowed = ~np.array(panel["time"], bool)
        memo = {}
        def est(data, subset=whole, leave=False):
            y = data[:, subset]
            if not y.size or len(set(g[subset])) < 2:
                return dict(mean=float(100*y.mean()) if y.size else None, interval=None)
            key = (len(y), subset.tobytes())
            if key not in memo:
                memo[key] = Paired(g[subset].tolist(), len(y), 1217)
            result = memo[key].effect(y)
            if leave:
                result["omit"] = r.leave_one(y, g[subset])
            return result
        def summarize(arr):
            out = {}
            for section, values in arr.items():
                subset = mask if section == "conflict" else whole
                out[section] = {k: est(v, subset, leave=(k=="effect")) for k, v in values.items()}
            q = arr["conflict"]
            assert np.allclose((q["good"]-q["bad"])[:, mask], q["effect"][:, mask])
            assert np.all((q["copy_favored"]+q["copy_other"])[:, mask] <= 1)
            out["other"] = dict(executable=est(q["effect"], subsets["executable"]),
                omit_dates=est(q["effect"], mask & allowed), o_right=est(q["effect"], mask & (gold[:, 0] == 1)),
                q_right=est(q["effect"], mask & (gold[:, 1] == 1)),
                gemma_minus_olmo=est(arr["gemma412"]["accuracy"]-arr["o37"]["accuracy"]))
            return out
        for model in MODELS:
            parts = {k[2]: v for k, v in grid.items() if k[:2] == (env, model)}
            prefix = f"{env}/{model}"
            def raw(policy, seeds, favor):
                y, changes = [np.stack(values) for values in zip(*(parts[policy][k] for k in seeds), strict=True)]
                return components(y, changes, gold, favor)
            for pol, entries in sorted(parts.items()):
                seeds = sorted(entries)
                tag = "B" if pol == "B" else "A"
                out = raw(pol, seeds, tag)
                level = dict(seeds=seeds, reference_label=tag, role=summarize(out))
                t = np.stack([entries[k][0] for k in seeds])
                level["views"] = {name: {k: est(t[:, :, j, n]) for n, k in enumerate(COLUMNS) if k != "tokens"}
                                  for j, name in enumerate(VIEWS)}
                cells[prefix+"/"+pol] = level
                print(prefix, pol, tag, "directed", level["role"]["conflict"]["effect"]["mean"], flush=True)
            if not all(key in parts for key in TAGS):
                continue
            shared = sorted(set(parts["A"]) & set(parts["B"]))
            if not shared:
                continue
            oriented = [raw(tag, shared, tag) for tag in TAGS]
            pairing = average(*oriented)
            outcome = summarize(pairing)
            other = {}
            for arm in ("base", "balanced"):
                if arm not in parts:
                    continue
                common = sorted(set(shared)&set(parts[arm]))
                if not common:
                    continue
                match = [shared.index(s) for s in common]
                ctrl = raw(arm, common, "A")
                other[arm] = dict(seeds=common, success=est(pairing["all"]["equal"][match]-ctrl["all"]["equal"]),
                                  label_sensitivity=est(pairing["all"]["success_switched"][match]-
                                                        ctrl["all"]["success_switched"]),
                                  unconditional_letter=est(ctrl["conflict"]["effect"], mask))
            direct = {key: est(pairing["all"]["equal"]-np.asarray(panel["proposals"][key]["correct"])[None])
                      for key in MODELS}
            y = outcome["conflict"]["effect"]
            effects[prefix] = dict(seeds=shared, eligibility=eligibility, terms=outcome, contrasts=other, direct=direct)
            if shared == [119301, 119302, 119303]:
                primary[prefix] = y
            print(prefix, "joint", y, flush=True)
    checks = {}
    for threshold in (0, 10):
        checks[f"above_{threshold}"] = (all(y["interval"] is not None and y["interval"][0] > threshold
                                            for y in primary.values()) if len(primary) == 4 else None)
    return dict(cells=cells, effects=effects, primary=primary, **checks)


def test():
    n = 20
    g = np.stack([np.arange(n)%2, 1-np.arange(n)%2], axis=1)
    p = dict(groups=[k//2 for k in range(n)], distinct=[1]*n, time=[0]*n,
             proposals={k: dict(correct=g[:, j].tolist(), missing=[0]*n, valid=[1]*n)
                        for j, k in enumerate(MODELS)})
    x = defaultdict(dict)
    for i, role in enumerate((*TAGS, "balanced")):
        for s in range(119301, 119304):
            y = np.zeros((n, 8, len(COLUMNS)))
            for j in range(4):
                choice = int(i != (j%2)) if i < 2 else j//2
                y[:, j, 0] = g[:, choice]
                y[:, j, 3+choice] = 1
            x["spider", "o37", role][s] = (y, np.zeros((n, 6)))
    out = analyze({"spider": p}, x)
    q = out["effects"]["spider/o37"]
    assert q["terms"]["conflict"]["effect"]["mean"] == 100
    assert q["terms"]["conflict"]["position_effect"]["mean"] == 0
    assert q["terms"]["conflict"]["obey_both"]["mean"] == 100
    assert q["terms"]["all"]["o_minus_q"]["mean"] == 0
    assert out["cells"]["spider/o37/balanced"]["role"]["conflict"]["position_effect"]["mean"] == 100
    assert out["above_0"] is None
    print("Validated both orders, reversing names, balanced controls, cancellation and incomplete grids.")


def report(name, tags):
    panels, grid, drafts, runs = collect(tags)
    result = analyze(panels, grid)
    files = [Path(__file__), Path(w.__file__), Path(r.__file__), w.PLAN, audit.AUDIT,
             ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py"]
    freeze(OUT/(name+".json"), dict(**result, panels=panels, drafts=drafts, runs=runs, views=VIEWS,
        columns=COLUMNS, changes=CHANGED, job=os.environ["SLURM_JOB_ID"],
        sources={str(f.relative_to(ROOT)): sha(f) for f in files}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
