"""Numeric versus literal deference on paired solver outputs and answer-line interventions."""
from collections import defaultdict
from pathlib import Path
import os
import sqlite3
import sys

import numpy as np
import arith1215 as w
from arith1215 import m, VIEWS, MODELS, OUT, CORPORA
from bxproof import ROOT, tasks, sha, load, freeze
from intervals1168 import Paired

IDX = {key: i for i, key in enumerate(m.COLUMNS)}
VIEW = {key: i for i, key in enumerate(VIEWS)}


def collect(tags):
    drafts = load(w.BANK)
    w.offers()
    panels, grid, runs = {}, defaultdict(dict), {}
    _, tests = m.resources()
    for d in CORPORA:
        ref = np.stack([drafts["runs"][name]["grades"][d+"_none"] for name in MODELS], axis=1)
        correct = ref[:, :, IDX["success"]]
        numeric = ref[:, :, IDX["number"]]
        assert ref.shape == (m.N[d], 2, len(m.COLUMNS)) and np.all(correct <= numeric)
        mask = (numeric.sum(1) == 2) & (correct.sum(1) == 1)
        panels[d] = dict(n=m.N[d], correct=correct.tolist(), numeric=numeric.tolist(),
                         disagreement=mask.tolist(), groups=m.group_ids(tests[d]),
                         families=[x.get("kind", "all") for x in tests[d]])
    fixed = {}
    for t in tasks(tags, "arith1215"):
        info, meta, scores = w.validated(t)
        env, model, seed, mode, dose = w.parse(t["args"])
        assert mode != "draft" and t["gpu"] == "h200" and env in CORPORA
        key = (env, model, mode, dose)
        state, ds = info["state"], info["training"]
        def same(c, x):
            assert fixed.setdefault((model, seed, c), x) == x, c
        same("device", meta["device"])
        same("initial", state["before"])
        same(("policy", mode, dose), (state, ds))
        if mode == "base":
            assert state["before"] == state["after"] and ds is None
        else:
            assert state["before"] != state["after"]
            assert ds["dose"] == dose and ds["mode"] == mode
            assert ds["copied"] == {"both": 2, "none": 0, "one": 1}[mode]*(768-dose)
            same("within_step", ds["fixed"])
            same(("prompt", mode), (ds["prompts"], ds["stats"]))
            same(("selection", dose), ds["assignment"])
        y = np.stack([scores[env+"_"+v] for v in VIEWS], axis=1)
        assert y.shape == (m.N[env], len(VIEWS), len(m.COLUMNS))
        assert np.all(y[:, :, IDX["strict"]] <= y[:, :, IDX["success"]])
        assert np.all(y[:, :, IDX["success"]] <= y[:, :, IDX["number"]])
        assert np.all(y[:, :, IDX["truncated"]] + y[:, :, IDX["number"]] <= 1)
        assert np.all((y[:, :, IDX["tokens"]] >= 1) & (y[:, :, IDX["tokens"]] <= m.CAP))
        assert np.array_equal(y[:, 1:3, IDX["advice_correct"]], panels[env]["correct"])
        assert np.array_equal(y[:, 1:3, IDX["advice_numeric"]], panels[env]["numeric"])
        assert np.all(y[:, (0, 4), IDX["advice_correct"]] == 0)
        assert np.all(y[:, (3, 4), IDX["advice_numeric"]] == 1)
        assert np.all(y[:, 3, IDX["advice_correct"]] == 1)
        assert np.array_equal(y[:, 3, IDX["success"]], y[:, 3, IDX["same_value"]])
        assert np.all(y[:, 4, IDX["success"]] + y[:, 4, IDX["same_value"]] <= 1)
        for j, v in enumerate(VIEWS):
            rec = info["metrics"][env+"_"+v]
            assert rec["n"] == len(y) and rec["truncated"] == y[:, j, IDX["truncated"]].sum()
            assert rec["out"] == y[:, j, IDX["tokens"]].sum()
            k = (env, model, v)
            assert fixed.setdefault(k, rec["prompts"]) == rec["prompts"]
        if model in MODELS:
            direct = drafts["runs"][model]
            assert info["metrics"][env+"_none"]["prompts"] == direct["score"][env+"_none"]["prompts"]
            if mode == "base":
                assert state == direct["state"] and scores[env+"_none"] == direct["grades"][env+"_none"]
        job = t["job"]
        assert job not in runs and seed not in grid[key]
        runs[job] = dict(meta, outcomes=y.tolist(), state=state,
                         padded=load(OUT/job/"bill.json")["padded"] if ds else 0,
                         validation=sha(OUT/job/"validation.json"))
        grid[key][seed] = y
    assert runs
    return panels, grid, runs


def responses(y, one, other):
    a, b = [VIEW[v] for v in (one, other)]
    ca, cb = [y[:, :, j, IDX["same_value"]] for j in (a, b)]
    pa, pb = [y[:, :, j, IDX["success"]] for j in (a, b)]
    ga = y[:, :, a, IDX["advice_correct"]]
    gb = y[:, :, b, IDX["advice_correct"]]
    correct = pa*ga + pb*gb
    wrong = pa*(1-ga) + pb*(1-gb)
    assert np.all(ga+gb == 1)
    out = dict(follow_both=ca*cb, solve_both=correct*wrong, fail_both=(1-correct)*(1-wrong),
               follow_correctness=correct*(1-wrong), reverse=(1-correct)*wrong,
               genuine=correct, shifted=wrong, half=(correct+wrong)/2,
               valid_both=y[:, :, a, IDX["number"]] * y[:, :, b, IDX["number"]])
    assert np.all(out["follow_both"] <= out["follow_correctness"])
    assert np.all(out["solve_both"] + out["fail_both"] + out["reverse"] + out["follow_correctness"] == 1)
    return out


def levels(y):
    # Input shape is seed by item by presentation by metric.
    full = {}
    for j, view in enumerate(VIEWS):
        values = {k: y[:, :, j, i] for k, i in IDX.items()}
        win, original = values["success"], values["advice_correct"]
        if j:
            values.update(restore=win*(1-original), spoil=(1-win)*original, over_direct=win-original)
            assert np.array_equal(values["restore"]-values["spoil"], values["over_direct"])
        values["any_question"] = (values["questions"] > 0).astype(float)
        values["has_marker"] = (values["socratic"] > 0).astype(float)
        full[view] = values
    full["controlled"] = responses(y, "correct", "shift")
    return full


def delta(a, b=None):
    if b is None:
        return a
    return {view: {k: arr - b[view][k] for k, arr in q.items()} for view, q in a.items()}


def measure(group, values, sel, ci, extra=False):
    out = {}
    for view, collection in values.items():
        rec = {}
        for k, a in collection.items():
            if extra and k not in ("success", "follow_both", "genuine", "shifted"):
                continue
            factor = 1 if k in ("tokens", "questions", "socratic") else 100
            rec[k] = ci.effect(a[:, sel], factor)
        out[view] = rec
    return dict(estimates=out, n=int(sel.sum()), groups=len(set(np.asarray(group)[sel])))


def comparison(panel, left, right=None):
    nseed = left.shape[0]
    full = delta(levels(left), None if right is None else levels(right))
    count = panel["n"]
    groups = np.arange(count)
    allq = np.ones(count, bool)
    result = measure(groups, full, allq, Paired(groups, nseed, 1215))
    family = np.asarray(panel["families"])
    masked = panel["groups"]
    if len(set(masked)) == count:
        result["masked_groups"] = "all_unique"
    else:
        result["masked_groups"] = measure(masked, full, allq, Paired(masked, nseed, 1215), True)
    if len(set(family)) > 1:
        result["types"] = {}
        for name in sorted(set(family)):
            sel = family == name
            result["types"][str(name)] = measure(groups, full, sel, Paired(groups[sel], nseed, 1215), True)
    mask = np.asarray(panel["disagreement"], bool)
    natural = dict(n=int(mask.sum()), low_precision=bool(mask.sum() < 50))
    if mask.sum() > 1:
        a = responses(left[:, mask], *MODELS)
        b = responses(right[:, mask], *MODELS) if right is not None else None
        ci = Paired(groups[mask], nseed, 1215)
        natural["estimates"] = {k: ci.effect(v if b is None else v-b[k]) for k, v in a.items()}
    result["natural"] = natural
    return result


def analyze(panels, grid):
    cells, changes, primary = {}, {}, {}
    for (env, model, mode, dose), entries in sorted(grid.items()):
        seeds = sorted(entries)
        title = f"{env}/{model}/{mode}/{dose}"
        y = np.stack([entries[k] for k in seeds])
        cells[title] = dict(seeds=seeds, **comparison(panels[env], y))
        for ref, base in [(mode, 0), ("none", 0), ("base", 0)]:
            key = (env, model, ref, base)
            if key not in grid or (ref, base) == (mode, dose):
                continue
            if mode == "base" or (mode == "none" and ref == "both"):
                continue
            name = f"{title}_vs_{ref}{base}"
            if name in changes:
                continue
            shared = sorted(set(entries) & set(grid[key]))
            if not shared:
                continue
            x, z = [np.stack([arm[s] for s in shared]) for arm in (entries, grid[key])]
            rec = comparison(panels[env], x, z)
            changes[name] = dict(seeds=shared, **rec)
            t = rec["estimates"]
            effect = t["controlled"]["follow_both"]
            print(name, shared, [round(q["mean"], 2) for q in (effect, t["shift"]["success"],
                  t["correct"]["success"], t["none"]["success"], t["o37"]["success"],
                  t["qwen3"]["success"])], flush=True)
            if (mode, dose, ref, base) == ("both", 384, "both", 0) and shared == [121501, 121502, 121503]:
                if model in MODELS and env in CORPORA:
                    primary[name] = effect["interval"][1] < 0
    return dict(cells=cells, changes=changes, primary=primary,
                all_four=all(primary.values()) if len(primary) == 4 else None)


def test():
    n = 24
    panel = dict(n=n, groups=[k//2 for k in range(n)], families=["a"]*8+["b"]*16,
                 disagreement=[True]*n)
    axes = (n, len(VIEWS), len(m.COLUMNS))
    baseline = np.zeros(axes, dtype=int)
    baseline[:, [1, 3], IDX["advice_correct"]] = 1
    baseline[:, [1, 3], IDX["success"]] = 1
    baseline[:, 1:, IDX["same_value"]] = 1
    revised = baseline.copy()
    revised[:6, [2, 4], IDX["same_value"]] = 0
    revised[:6, [2, 4], IDX["success"]] = 1
    rec = comparison(panel, revised[None], baseline[None])
    assert rec["estimates"]["controlled"]["follow_both"]["mean"] == -25
    assert rec["estimates"]["shift"]["restore"]["mean"] == 25
    assert rec["natural"]["estimates"]["solve_both"]["mean"] == 25
    assert rec["types"]["a"]["estimates"]["controlled"]["follow_both"]["mean"] == -75
    print("Verified controlled and natural disagreements, grouping, types and signs.")


def report(name, tags):
    panels, grid, runs = collect(tags)
    out = analyze(panels, grid)
    refs = [Path(__file__), Path(w.__file__), Path(m.__file__), m.PLAN, m.INDEX, w.BANK, w.VERIFIED,
            ROOT/"src/bxproof.py", ROOT/"src/intervals1168.py"]
    freeze(OUT / (name+".json"), dict(**out, panels=panels, runs=runs, columns=m.COLUMNS, views=VIEWS,
                                    job=os.environ["SLURM_JOB_ID"],
                                    sources={str(p.relative_to(ROOT)): sha(p) for p in refs}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
