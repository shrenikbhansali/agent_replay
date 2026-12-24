"""Two paths for a label swap, plus direct interventions with a third label fixed."""
from collections import defaultdict
from pathlib import Path
import os
import sqlite3
import sys

import numpy as np

import report1209 as r
import split1222 as w
from bxproof import tasks
from intervals1168 import Paired
from split1222 import ROOT, OUT, p, e, a, l, v, VIEWS, NAMES, ORDERS, hx, sha, load, freeze

COLUMNS = ("pass", "copy_first", "copy_second", "other", "valid", "truncated")
RECHECK = ("tokens_changed", "parsed_changed", "success_changed", "original_pass")
SEEDS = (119301, 119302, 119303)


def collect(tags):
    panels, offers, drafts, _ = r.draft_stats()
    focus = p.check()
    assert p.cohort(panels) == focus
    anchors = {}
    for t in tasks(tags, "choose1217"):
        key = v.parse(t["args"])
        assert key not in anchors
        anchors[key] = t
    results, priors, fixed, tokenizers, grid = {}, {}, {}, {}, defaultdict(dict)
    for t in tasks(tags, "split1222"):
        info, meta, raw = w.verified(t)
        model, seed, role = w.parse(t["args"])
        node = OUT/t["job"]

        def same(key, x):
            assert fixed.setdefault((model, key), x) == x

        same((seed, "start"), info["state"]["before"])
        same("device", info["device"])
        same("population", info["population"])
        if model not in tokenizers:
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        size = len(tk)
        outcomes, checks = {}, {}
        for env in e.N:
            donor = anchors[env, model, seed, role]
            old, evidence, previous = v.verified(donor)
            assert old["training"] == info["training"] and old["state"] == info["state"]
            assert old["digests"].get("bill.json") == info["digests"].get("bill.json")
            assert old["device"] == info["device"] and info["population"][env]["original"] == old["population"]
            priors[donor["job"]] = evidence
            oldnode = v.OUT/donor["job"]
            full = e.N[env]
            keep = v.prepare(env, tk)[0] if old["population"]["missing"] else list(range(full))
            assert hx(keep) == old["population"]["retained"]
            locs = {i: j for j, i in enumerate(keep)}
            ids = focus[env]["selected"]
            assert hx(ids) == info["population"][env]["retained"]
            stats, comparisons = [], []
            for view in VIEWS:
                key = env+"_"+view
                order, labels = view[:2], view[2:]
                suppliers = v.MODELS if order == "oq" else v.MODELS[::-1]
                metric = info["metrics"][key]
                same((env, view, "prompts"), metric["inputs"])
                ys = a.read(node/(key+".jsonl.gz"))
                assert len(ys) == metric["n"] == len(ids) and sum(map(len, ys)) == metric["out"]
                parsed = [a.parse(tk, y, size) for y in ys]
                assert hx(parsed) == metric["output"]
                values = []
                for i, text, y in zip(ids, parsed, ys, strict=True):
                    grade = raw[env][view][i]
                    match = [int(bool(text) and text == offers[env][name][i]) for name in suppliers]
                    assert sum(match) <= 1
                    if any(match):
                        src = suppliers[match.index(1)]
                        assert grade["success"] == panels[env]["proposals"][src]["correct"][i]
                    values.append([int(grade["success"]), *match, int(bool(text) and not any(match)),
                                   int(grade["valid"]), int(y[-1] != tk.eos_token_id)])
                stats.append(values)
                if labels in ("AB", "BA"):
                    previous_key = order+labels[int(order == "qo")]
                    prev_y = a.read(oldnode/(previous_key+".jsonl.gz"))
                    assert len(prev_y) == len(keep)
                    cmp = []
                    for i, z, text in zip(ids, ys, parsed, strict=True):
                        y = prev_y[locs[i]]
                        old_pass = int(previous[previous_key][i]["success"])
                        new_pass = int(raw[env][view][i]["success"])
                        old_text = a.parse(tk, y, size)
                        assert abs(new_pass-old_pass) <= int(text != old_text) <= int(z != y)
                        cmp.append([int(z != y), int(text != old_text), int(new_pass != old_pass), old_pass])
                    comparisons.append(cmp)
            x, z = [np.stack(z, axis=1) for z in (stats, comparisons)]
            assert x.shape == (len(ids), 16, len(COLUMNS)) and z.shape == (len(ids), 4, len(RECHECK))
            assert seed not in grid[env, model, role]
            grid[env, model, role][seed] = (x, z)
            outcomes[env], checks[env] = x.tolist(), z.tolist()
        assert t["job"] not in results
        results[t["job"]] = dict(meta, outcomes=outcomes, repeat=checks, population=info["population"])
        print("checked", t["job"], model, seed, role, flush=True)
    assert results
    return panels, drafts, priors, grid, results


def split(y, z, first_right, high):
    assert y.shape[:2] == z.shape[:2] and y.shape[2:] == (16, len(COLUMNS))
    a0 = y.reshape(*y.shape[:2], 2, 8, -1)
    b0 = z.reshape(*z.shape[:2], 2, 2, -1)
    other = "A" if high == "B" else "B"
    table = str.maketrans({"H": high, "L": other})
    val = lambda name: a0[:, :, :, NAMES.index(name.translate(table)), :]
    ok = lambda name: val(name)[:, :, :, 0]
    hh, hl, lh, ll, hc, lc, ch, cl = [ok(s) for s in ("HH", "HL", "LH", "LL", "HC", "LC", "CH", "CL")]
    s = (2*first_right-1)[None, :, None]*np.array([1, -1])[None, None, :]
    assert np.all(np.abs(s) == 1)
    d = (hl-lh)*s
    first = (hl-ll+hh-lh)*s/2
    second = (hl-hh+ll-lh)*s/2
    promote = np.where(s == 1, first, second)
    demote = np.where(s == 1, second, first)
    cf, cs = s*(hc-lc), s*(cl-ch)
    assert np.array_equal(first+second, d) and np.array_equal(promote+demote, d)
    c = int(high == "B")
    old = s*(b0[:, :, :, c, 3]-b0[:, :, :, 1-c, 3])
    effects = dict(joint=d, first=first, second=second, promote=promote, demote=demote,
                   first_minus_second=first-second, first_C=cf, second_C=cs, difference_C=cf-cs,
                   first_change=(np.abs(hh-lh)+np.abs(hl-ll))/2,
                   second_change=(np.abs(hh-hl)+np.abs(lh-ll))/2,
                   first_change_C=np.abs(hc-lc), second_change_C=np.abs(ch-cl),
                   interaction=hh+ll-hl-lh, repeated=old, drift=d-old)
    out = {k: x.mean(2) for k, x in effects.items()}
    out.update({k: b0[:, :, :, :, j].mean((2, 3)) for j, k in enumerate(RECHECK[:3])})
    for name in ("HH", "HL", "LH", "LL", "HC", "LC", "CH", "CL"):
        x = val(name).mean(2)
        for i, k in enumerate(COLUMNS):
            out[name+"_"+k] = x[:, :, i]
    return out


def analyze(panels, ids, grid):
    cells, effects = {}, {}
    for env, panel in panels.items():
        idx = np.asarray(ids[env])
        g = np.asarray(panel["groups"])[idx]
        gold, masks, _ = r.enrollment(panel)
        assert idx.tolist() == list(masks["disagree"].nonzero()[0])
        good = gold[idx, 0].astype(int)
        valid = masks["executable"][idx]
        memo = {}
        def estimates(data):
            out = {}
            for name, mask in [("all", np.ones(len(idx), bool)), ("executable", valid)]:
                group = g[mask]
                q = len(data["joint"])
                key = name, q
                if key not in memo:
                    memo[key] = Paired(group, q, 1222)
                out[name] = {k: memo[key].effect(z[:, mask]) for k, z in data.items()}
            return out
        for model in v.MODELS:
            part = {k[2]: trials for k, trials in grid.items() if k[:2] == (env, model)}
            if not part:
                continue
            name = env+"/"+model
            fits = {}
            for role, trials in part.items():
                seeds = sorted(trials)
                x, z = [np.stack(values) for values in zip(*(trials[i] for i in seeds), strict=True)]
                fit = split(x, z, good, "B" if role == "B" else "A")
                fits[role] = fit
                cells[name+"/"+role] = dict(seeds=seeds, **estimates(fit))
            assert "A" in part and "B" in part and sorted(part["A"]) == sorted(part["B"])
            avg = {k: (x+fits["B"][k])/2 for k, x in fits["A"].items()}
            out = estimates(avg)
            effects[name] = dict(seeds=sorted(part["A"]), n=len(g), both_valid=int(valid.sum()), **out)
            print(name, {k: round(out["all"][k]["mean"], 3) for k in
                         ("joint", "first", "second", "first_C", "second_C", "parsed_changed")}, flush=True)
    assert effects
    full = len(effects) == 4 and all(v0["seeds"] == list(SEEDS) for v0 in effects.values())
    passed = all(bit["all"][k]["interval"][0] > 0 for bit in effects.values()
                 for k in ("first_C", "second_C")) if full else None
    return dict(cells=cells, effects=effects, full=full, both_slots=passed)


def test():
    g = np.array([0, 1]*4)
    for position, key in enumerate(("first", "second")):
        for h in ("A", "B"):
            x = np.zeros((2, len(g), len(VIEWS), len(COLUMNS)))
            z = np.zeros((2, len(g), 4, len(RECHECK)))
            for j, view in enumerate(VIEWS):
                keep = view[2+position] == h
                select_first = (position == 0) == keep
                good = g if view[:2] == "oq" else 1-g
                x[:, :, j, 0] = good if select_first else 1-good
                if view[2:] in ("AB", "BA"):
                    k = 2*int(view[:2] == "qo")+int(view[2:] == "BA")
                    z[:, :, k, 3] = x[:, :, j, 0]
            out = split(x, z, g, h)
            for name in ("joint", key, key+"_C", "repeated"):
                assert np.all(out[name] == 1), (name, out[name])
            assert np.all(out["drift"] == 0)
            assert np.all(out["promote"] == .5) and np.all(out["demote"] == .5)
    print("Validated both single-position policies, both assignments and both paths.")


def report(name, tags):
    panels, drafts, anchor, grid, runs = collect(tags)
    ids = {env: q["selected"] for env, q in p.check().items()}
    data = analyze(panels, ids, grid)
    if name == "all":
        assert data["full"]
    files = [Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py", Path(r.__file__)]
    freeze(OUT/(name+".json"), dict(**data, panels=panels, drafts=drafts, views=VIEWS, ids=ids,
           columns=COLUMNS, repeat=RECHECK, anchors=anchor, runs=runs, job=os.environ["SLURM_JOB_ID"],
           sources={**w.pins(), **{e.localpath(k): sha(k) for k in files}}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
