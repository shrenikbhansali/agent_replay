"""Task-matched curves for changing which of two conflicting programs is displayed.

This uses only the released outcome arrays. The hypothetical route uses reference grades.
No proposed program or student is selected for real deployment by this calculation.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from bxproof import ROOT, load, sha, freeze
from intervals1168 import Paired

OUT = ROOT / "results/program/1213"
PLAN = ROOT / "notes/1213_pre.md"
MODELS = ("o37", "qwen3")
CORPORA = ("spider", "bird")
PROB = (0., .25, .50, .75, 1.)


def setup(num, card):
    assert num in ("1208", "1209")
    assert card["views"][:3] == ["none", "o37", "qwen3"]
    fields = [card["columns"].index(k) for k in ("success", "copy")]
    panels, grid = {}, defaultdict(dict)
    for env in CORPORA:
        panel = card["panels"][env]
        if num == "1209":
            def field(key):
                return np.stack([panel["proposals"][m][key] for m in MODELS], axis=1)
            correct = field("correct")
            executable = field("valid").all(axis=1)
            present = ~field("missing").any(axis=1)
        else:
            correct = np.array(panel["correct"])[:, :2]
            executable = np.array(panel["valid_pair"], bool)
            # The original development analysis asserted both drafts present on all disagreements.
            present = np.ones(len(correct), bool)
        diff = correct[:, 0] != correct[:, 1]
        eligible = diff & present
        assert np.isin(correct, [0, 1]).all()
        for category, mask in {"disagree": eligible, "executable": eligible & executable}.items():
            panels[env, category] = dict(gold=correct[mask], groups=np.array(panel["groups"])[mask],
                                         mask=mask, omitted=int((diff & ~present).sum()))
    for row in card["runs"].values():
        if num == "1209":
            env, model, seedid, mode, dose = row["args"]
            data = {env: row["outcomes"]}
        else:
            model, seedid, mode, dose = row["args"]
            data = row["outcomes"]
        assert row["seed"] == 119300 + int(seedid)
        if model not in (*MODELS, "phi14") or int(dose) not in (0, 298):
            continue
        for env, full in data.items():
            arr = np.asarray(full)[:, :3, fields].astype(int)
            assert arr.shape == (len(card["panels"][env]["groups"]), 3, 2)
            assert np.isin(arr, [0, 1]).all()
            for cat in ("disagree", "executable"):
                panel = panels[env, cat]
                sel = arr[panel["mask"]]
                exact = sel[:, 1:, 1]
                assert np.all((exact == 0) | (sel[:, 1:, 0] == panel["gold"]))
                key = env, cat, model, mode, int(dose)
                assert row["seed"] not in grid[key]
                grid[key][row["seed"]] = sel
    return panels, grid


def values(sel, gold):
    # sel is seeds x questions x deployments x (success, literal copying)
    y = sel[:, :, 1:, 0]
    copy = sel[:, :, 1:, 1]
    assert np.all(gold.sum(1) == 1)
    good = (y * gold[None]).sum(2)
    bad = (y * (1 - gold[None])).sum(2)
    keep = (copy * gold[None]).sum(2)
    mistake = (copy * (1 - gold[None])).sum(2)
    assert np.all(keep <= good) and np.all(mistake <= 1 - bad)
    out = dict(plus=good, minus=bad, slope=good-bad, solo=sel[:, :, 0, 0],
               copy_both=keep*mistake, depart_plus=1-keep, depart_minus=1-mistake,
               solve=good*bad, fail=(1-good)*(1-bad), follow=good*(1-bad), invert=(1-good)*bad,
               o37=y[:, :, 0], qwen3=y[:, :, 1])
    assert np.all(out["solve"] + out["fail"] + out["follow"] + out["invert"] == 1)
    assert np.all(out["copy_both"] <= out["follow"])
    assert np.array_equal(out["slope"], out["follow"] - out["invert"])
    for j, name in enumerate(MODELS):
        assert np.array_equal(out[name], bad + out["slope"]*gold[None, :, j])
    for p in PROB:
        out[f"V{int(100*p)}"] = bad + p * out["slope"]
    return out


def switch(ci, delta):
    gain = delta["minus"]
    loss = -delta["plus"]
    out = dict(gain=ci.effect(gain), loss=ci.effect(loss))
    g, _ = ci.dist(gain)
    z, _ = ci.dist(loss)
    good = (g > 0) & (z > 0)
    out["draws"] = len(g)
    out["interior_draws"] = int(good.sum())
    out["point"] = None
    if gain.mean() > 0 and loss.mean() > 0:
        out["point"] = float(gain.mean() / (gain.mean() + loss.mean()))
        if min(out[q]["interval"][0] for q in ("gain", "loss")) > 0:
            out["interval_given_interior"] = np.percentile(g[good] / (g[good]+z[good]), [2.5, 97.5]).tolist()
    return out


def selection(ci, vals, gold):
    result = {}
    for j, name in enumerate(MODELS):
        p = gold[:, j].mean()
        z = vals[name] - vals["minus"] - p * vals["slope"]
        # Compare fixed adviser with routing independently of question. Bootstrap the
        # correct rate jointly with the observed effects, including its covariance.
        q = np.broadcast_to(gold[None, :, j], z.shape)
        np.testing.assert_allclose(z, (q-p)*vals["slope"], atol=1e-12)
        rate, _ = ci.dist(q)
        base, _ = ci.dist(vals[name]-vals["minus"])
        beta, _ = ci.dist(vals["slope"])
        residual = base-rate*beta
        result[name] = dict(rate=float(p), actual=ci.effect(vals[name]),
                            uniform=float(100*(vals["minus"].mean()+p*vals["slope"].mean())),
                            residual=dict(mean=float(z.mean()*100),
                                          interval=np.percentile(residual*100, [2.5, 97.5]).tolist()))
    np.testing.assert_allclose(result["o37"]["residual"]["mean"], -result["qwen3"]["residual"]["mean"], atol=1e-8)
    return result


def analyze(panels, grid):
    groups = {}
    for (env, cat), panel in panels.items():
        gold, g = panel["gold"], panel["groups"]
        info = dict(n=len(g), databases=int(len(set(g))), missing=panel["omitted"])
        if info["databases"] < 2:
            groups[f"{env}/{cat}"] = dict(info, insufficient=True)
            continue
        memo, levels, changes, differences = {}, {}, {}, {}
        def ci(n):
            if n not in memo:
                memo[n] = Paired(g, n, 1213)
            return memo[n]
        def summarize(v, seeds):
            sampler = ci(len(seeds))
            result = {k:sampler.effect(x) for k,x in v.items()}
            return dict(estimates=result, seeds=seeds, routing=selection(sampler, v, gold))
        def subset(key, seeds):
            return values(np.stack([pool[key][s] for s in seeds]), gold)
        def delta(m, mode, seeds):
            a, b = [subset((m,mode,dose), seeds) for dose in (298,0)]
            return {k:a[k]-b[k] for k in a}
        pool = {k[2:]:v for k,v in grid.items() if k[:2] == (env,cat)}
        for key, records in sorted(pool.items()):
            seeds = sorted(records)
            name = "/".join(map(str, key))
            v = subset(key, seeds)
            levels[name] = summarize(v, seeds)
            if key[2] != 298 or key[:2]+(0,) not in pool:
                continue
            use = sorted(set(records) & set(pool[key[:2]+(0,)]))
            if not use:
                continue
            d = delta(*key[:2], use)
            title = "/".join(key[:2])
            changes[title] = dict(summarize(d, use), switch=switch(ci(len(use)), d))
            if cat == "disagree":
                print(env, title, len(use), len(g), "minus,plus,slope,equal",
                      [round(100*d[q].mean(), 3) for q in ("minus", "plus", "slope", "V50")], flush=True)
        for mode in ("both", "one"):
            keys = [(m,mode,dose) for m in MODELS for dose in (0,298)]
            if not all(k in pool for k in keys):
                continue
            seeds = sorted(set.intersection(*(set(pool[k]) for k in keys)))
            if not seeds:
                continue
            a,b = [delta(m,mode,seeds) for m in ("qwen3","o37")]
            diff = {k:a[k]-b[k] for k in a}
            differences[mode] = summarize(diff, seeds)
        groups[f"{env}/{cat}"] = dict(info, levels=levels, changes=changes, student_difference=differences)
    end = [groups.get(f"{c}/disagree",{}).get("changes",{}).get(f"{m}/both") for c in CORPORA for m in MODELS]
    joint = None if not all(end) else all(v["estimates"]["slope"]["interval"][1] < 0 for v in end)
    return groups, joint


def test():
    good = np.array([[1,0],[0,1],[1,0],[0,1]])
    y = np.zeros((4,3,2),int)
    y[:,1:,0] = good
    y[:,1:,1] = 1
    z = np.zeros_like(y)
    z[0:3,:,0] = 1
    p = {("toy","disagree"):dict(gold=good, groups=[1,1,2,2], omitted=0)}
    grid = {("toy","disagree","qwen3","both",n):{119301:r} for n,r in [(0,y),(298,z)]}
    results,_ = analyze(p, grid)
    item = results["toy/disagree"]["changes"]["qwen3/both"]
    assert item["switch"]["point"] == .75
    assert item["estimates"]["V50"]["mean"] == 25 and item["estimates"]["slope"]["mean"] == -100
    assert item["routing"]["qwen3"]["residual"]["mean"] == 0
    print("Routing control passed.")


def report(num, name, dest):
    path = ROOT / "results/program" / num / (name+".json")
    data = load(path)
    groups, joint = analyze(*setup(num, data))
    if num == "1209":
        assert name == "registered"
        assert data["registered"] == sha(path.parent/"amended.json")
        assert joint is not None
    else:
        for k, row in data["changes"].items():
            if not k.endswith("_vs_both0") and not k.endswith("_vs_one0"):
                continue
            c, m, mode, rest = k.split("/")
            if not rest.startswith("298_") or mode not in ("both", "one"):
                continue
            for cat in ("disagree", "executable"):
                results = groups[f"{c}/{cat}"]["changes"][m+"/"+mode]["estimates"]
                for target, key in [("follow","follow_grade"),("invert","invert_grade"),("copy_both","copy_both"),
                                    ("solve","solve_both"),("fail","fail_both")]:
                    np.testing.assert_allclose(results[target]["mean"], row[cat][key]["mean"], atol=1e-8)
    files = [path, PLAN, Path(__file__), ROOT/"src/intervals1168.py"]
    freeze(OUT/(dest+".json"),dict(groups=groups, joint=joint,
        sources={str(v.relative_to(ROOT)):sha(v) for v in files}))


if __name__ == "__main__":
    test()
    if len(sys.argv) > 1:
        report(*sys.argv[1:])
