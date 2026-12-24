"""Evaluate the final-number consequence of choosing among numerically tied successes."""
from collections import defaultdict
from pathlib import Path
import os
import sqlite3
import sys

import numpy as np

import fit1220 as w
import report1209 as r
import report1219 as t
from bxproof import tasks
from intervals1168 import Paired
from fit1220 import a, e, l, c, v, m, arithmetic, OUT, ROOT, MODELS, ORDERS, sha, load, freeze, hx


def populations():
    sql, offers, drafts, renders = r.draft_stats()
    assert w.prior.cohort(sql) == w.prior.check()
    mask = {}
    ret = {}
    for env, panel in sql.items():
        ids = w.prior.check()[env]["selected"]
        mask[env] = ids
        times = v.audit.required()["record"][env]["time_sensitive"]
        narrow = lambda z: [z[i] for i in ids]
        props = {m0: {k: narrow(vals[k]) for k in ("valid", "correct", "missing")}
                 for m0, vals in panel["proposals"].items()}
        ret[env] = dict(n=len(ids), indices=ids, groups=narrow(panel["groups"]),
                        time=narrow(times), proposals=props)
        assert r.enrollment(ret[env])[1]["disagree"].all()
    _, questions = m.resources()
    data = load(arithmetic.VERIFIED)
    arithmetic.offers()
    for env in m.CORPORA:
        origin = np.stack([data["runs"][model]["grades"][env+"_none"] for model in MODELS], axis=1)
        ok = origin[:, :, m.COLUMNS.index("success")]
        numeric = origin[:, :, m.COLUMNS.index("number")]
        assert origin.shape[:2] == (m.N[env], 2)
        assert (ok <= numeric).all()
        valid = numeric.sum(1) == 2
        ids = np.where((ok.sum(1) == 1) & valid)[0].tolist()
        assert ids == load(w.t.c.INDEX)["math"][env]["indices"]
        mask[env] = ids
        ret[env] = dict(n=m.N[env], indices=ids, correct=ok.tolist(), both_numeric=valid.tolist(),
                        templates=m.group_ids(questions[env]), numeric=numeric.tolist())
    return ret, offers, drafts, renders, mask


def collect(tags):
    bench, offers, drafts, renders, masks = populations()
    reg = c.resources()[2]
    grid, runs, fixed, tokenizers, retained = defaultdict(dict), {}, {}, {}, {}
    for tsk in tasks(tags, "fit1220"):
        info, meta, raw = w.verified(tsk)
        model, seed, role = w.parse(tsk["args"])
        job = tsk["job"]
        node = OUT/job

        def same(k, x):
            assert fixed.setdefault((model, k), x) == x, k

        same("enrollment", info["population"])
        same("device", info["device"])
        same((seed, "start"), info["state"]["before"])
        tr = info["training"]
        if role == "base":
            assert tr is None and info["state"]["before"] == info["state"]["after"]
        else:
            assert info["state"]["after"] != info["state"]["before"]
            same((seed, "steps"), tr["fixed"])
            assert tr["fixed"]["counts"] == reg["counts"]
            assert tr["fixed"]["stats"]["n"] == 4*reg["n"]
            n_tie = reg["counts"]["tie"]*4
            assert tr["tie_choices"] == {"first": [n_tie, 0], "last": [0, n_tie],
                                         "equal": [n_tie//2, n_tie//2]}[role]
        if model not in tokenizers:
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        size = len(tk)
        outcomes = {}
        for env in w.DOMAINS:
            pop = info["population"][env]
            sql = env in e.N
            n = bench[env]["n"]
            if sql:
                assert pop["schema"] == renders[env, model] and pop["proposals"] == hx(offers[env])
                if (model, env) not in retained:
                    retained[model, env] = w.enroll(env, tk)[0] if pop["eligible"] != n else masks[env]
                keep = retained[model, env]
            else:
                keep = list(range(n))
            assert hx(keep) == pop["retained"] and n == pop["n"] and len(keep) == pop["eligible"]
            columns = []
            for view in ORDERS:
                key = env+"_"+view
                metric = info["metrics"][key]
                same((key, "inputs"), metric["inputs" if sql else "prompts"])
                tokens = a.read(node/(key+".jsonl.gz"))
                assert len(keep) == len(tokens) == metric["n"] and sum(map(len, tokens)) == metric["out"]
                if sql:
                    total = e.N[env]
                    texts, cut, lengths = [None]*total, [0]*total, [0]*total
                    for i, y in zip(keep, tokens, strict=True):
                        texts[i], cut[i], lengths[i] = a.parse(tk, y, size), int(y[-1] != tk.eos_token_id), len(y)
                    assert hx(texts) == metric["complete"]
                    grades = []
                    for j, i in enumerate(masks[env]):
                        item = raw[env][view][i]
                        match = []
                        for solver in MODELS:
                            x = offers[env][solver][i]
                            ok = bool(texts[i]) and texts[i] == x
                            if ok:
                                assert item["success"] == bench[env]["proposals"][solver]["correct"][j]
                            match.append(int(ok))
                        grades.append([int(item["success"]), *match, int(item["valid"]), int(item["strict"]),
                                       lengths[i], cut[i], int(item["status"] == "limit")])
                else:
                    texts = arithmetic.decode(tk, tokens)
                    assert hx(texts) == metric["responses"]
                    z = [(x, l.stopped(tk, y), len(y)) for x, y in zip(texts, tokens, strict=True)]
                    grades = w.math_grades(env, keep, z)
                    assert grades == raw[env][view]
                columns.append(grades)
            arr = np.stack(columns, axis=1)
            assert arr.shape == (n, 2, len(t.SQL) if sql else len(w.MATH_COLUMNS))
            assert seed not in grid[env, model, role]
            grid[env, model, role][seed] = arr
            outcomes[env] = arr.tolist()
        assert job not in runs
        runs[job] = dict(meta, population=info["population"], outcomes=outcomes,
                         padded=load(node/"bill.json")["padded"] if tr else 0)
        print("checked", job, model, role, seed, flush=True)
    assert runs
    return bench, drafts, grid, runs, {k: reg[k] for k in ("counts", "excluded", "n")}


def conflicts(bench, grid, raw=True, templates=False):
    panels, sub = {}, {}
    for env, panel in bench.items():
        if env in e.N:
            if not templates:
                panels[env] = panel
            continue
        ids = panel["indices"]
        groups = [panel["templates"][i] for i in ids] if templates else ids
        panels[env] = dict(n=len(ids), groups=groups, correct=np.asarray(panel["correct"])[ids].tolist())
    for key, d in grid.items():
        env = key[0]
        if env in e.N:
            if not templates:
                sub[key] = d
            continue
        rows = {}
        for seed, y in d.items():
            z = y[...].copy()[bench[env]["indices"]]
            if raw:
                z[:, :, 0] = z[:, :, 9]
            rows[seed] = z
        sub[key] = rows
    return t.analyze(panels, sub)


def math_panel(panel, part):
    groups = np.arange(panel["n"])
    complete = np.asarray(panel["both_numeric"], bool)
    both = dict(all=np.ones(len(groups), bool), numeric=complete)
    seeds = sorted(part["first"])
    correct = np.asarray(panel["correct"])
    summary = dict(n=len(groups), seeds=seeds)
    for key, mask in both.items():
        memo, floors, totals, per = {}, {}, {}, {}
        for role, by_seed in part.items():
            y = np.stack([by_seed[i] for i in sorted(by_seed)])[:, mask]
            if len(y) not in memo:
                memo[len(y)] = Paired(groups[mask], len(y), 1220)
            ci = memo[len(y)]
            passed = y[:, :, :, 9]
            strict = y[:, :, :, 4]
            clean = y[:, :, :, 0]
            x = dict(olmo_first=passed[:, :, 0], qwen_first=passed[:, :, 1],
                     average=passed.mean(2), switch=np.abs(passed[:, :, 0]-passed[:, :, 1]),
                     valid=y[:, :, :, 5].mean(2), screened=clean.mean(2), strict=strict.mean(2),
                     sql=y[:, :, :, 6].mean(2), truncate=y[:, :, :, 8].mean(2),
                     copy=y[:, :, :, 10:].max(3).mean(2),
                     new_number=((y[:, :, :, 3] == 1) & (y[:, :, :, 1:3].sum(3) == 0)).mean(2))
            floors[role] = t.order_floor(dict(overall=x), ci)
            totals[role] = x["average"]
            per[role] = dict(**{k: ci.effect(arr) for k, arr in x.items()},
                             floor=t.order_report(*floors[role], ci))
        result = dict(n=int(mask.sum()), arms=per,
                      solver_rates=(100*correct[mask].mean(0)).tolist(), solvers=list(MODELS))
        if "equal" in part:
            sample = memo[len(seeds)]
            result["floor_gain"] = t.order_report(*t.minus_mean(floors), sample)
            result["average_gain"] = sample.effect(totals["equal"]-(totals["first"]+totals["last"])*.5)
        summary[key] = result
    return summary


def analyze(bench, grid):
    main = conflicts(bench, grid)
    checked = conflicts(bench, grid, raw=False)
    by_template = conflicts(bench, grid, templates=True)
    entire = {}
    for env in m.CORPORA:
        for model in MODELS:
            part = {key[2]: d for key, d in grid.items() if key[:2] == (env, model)}
            if part:
                name = env+"/"+model
                entire[name] = math_panel(bench[env], part)
                main["results"][name]["template"] = by_template["results"][name]["effect"]["conflict"]["D"]
                main["results"][name]["screened"] = checked["results"][name]["effect"]["conflict"]["D"]
    full = main["full"]
    decisions = {}
    if full:
        strict_sign = all(main["results"][k]["effect"]["conflict"]["strict_D"]["mean"] > 0 for k in entire)
        decisions = dict(primary=main["decisions"]["math"] and strict_sign, strict_sign=strict_sign,
                         numbers=main["decisions"]["math"], sql_transfer=main["decisions"]["sql"],
                         floor=all(q["all"]["floor_gain"]["interval"][0] > 0 for q in entire.values()))
    return dict(results=main["results"], complete_math=entire, full=full, decisions=decisions)


def test():
    panel = dict(n=8, indices=list(range(6)), templates=[0, 0, 1, 1, 2, 2, 3, 3],
                 both_numeric=[1]*7+[0], correct=[[0, 1], [1, 0]]*4)
    grid = {}
    for role in w.ROLES:
        y = np.zeros((8, 2, len(w.MATH_COLUMNS)))
        for j in range(2):
            index = j if role == "first" else 1-j
            result = np.asarray(panel["correct"])[:, index] if role != "equal" else np.ones(8)
            y[:, j, 0] = y[:, j, 9] = y[:, j, 4] = result
            y[:, j, 3] = y[:, j, 5] = 1
            y[:, j, 1+index] = 1
        grid["svamp", "o37", role] = {119301: y}
    d = analyze(dict(svamp=panel), grid)
    x, y = d["results"]["svamp/o37"], d["complete_math"]["svamp/o37"]
    assert x["effect"]["conflict"]["D"]["mean"] == x["template"]["mean"] == x["screened"]["mean"] == 100
    assert not d["full"] and x["n"] == 6 and y["numeric"]["n"] == 7 and y["all"]["n"] == 8
    assert y["all"]["floor_gain"]["mean"] == 50
    print("Checked coverage, number grading, orientation, grouped intervals and order floor.")


def report(name, tags):
    bench, drafts, grid, runs, fit = collect(tags)
    data = analyze(bench, grid)
    if name == "all":
        assert data["full"]
    files = [Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py", Path(t.__file__), Path(r.__file__)]
    freeze(OUT/(name+".json"), dict(**data, panels=bench, drafts=drafts, views=ORDERS, training=fit,
           sql=t.SQL, math=w.MATH_COLUMNS, runs=runs, job=os.environ["SLURM_JOB_ID"],
           sources={**w.pins(), **{e.localpath(k): sha(k) for k in files}}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
