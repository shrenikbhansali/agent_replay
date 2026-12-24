"""Effects of tie selection on deployment disagreements and ordinary performance."""
from collections import defaultdict
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

import report1209 as r
import ties1219 as w
from bxproof import tasks
from intervals1168 import Paired
from ties1219 import a, e, l, v, c, arithmetic, OUT, ROOT, MODELS, ORDERS, sha, load, freeze, hx

SQL = ("success", "match_o", "match_q", "valid", "strict", "tokens", "truncated", "limit")
SEEDS = (119301, 119302, 119303)


def panels():
    sql, offers, drafts, renders = r.draft_stats()
    reg = c.resources()[-1]
    assert c.cohort1218.cohort(sql) == c.cohort1218.check()
    for env, panel in sql.items():
        panel["time"] = v.audit.required()["record"][env]["time_sensitive"]
    ret = dict(sql)
    ids = {}
    _, problems = arithmetic.m.resources()
    bank = arithmetic.offers()
    for env, sub in reg["math"].items():
        tasks0 = problems[env]
        ids[env] = sub["indices"]
        flags = [[int(arithmetic.m.score_number(bank[env][m][i]) == tasks0[i]["gold"])
                  for m in MODELS] for i in ids[env]]
        assert all(sum(z) == 1 for z in flags)
        assert hx([z[0] for z in flags]) == sub["directions"]
        ret[env] = dict(indices=ids[env], groups=list(range(len(flags))), correct=flags, n=len(flags))
    return ret, offers, drafts, renders, ids, reg


def collect(tags):
    bench, offers, drafts, renders, ids, reg = panels()
    grid, runs, fixed, tokenizers, retained = defaultdict(dict), {}, {}, {}, {}
    for t in tasks(tags, "ties1219"):
        info, meta, raw = w.verified(t)
        model, seed, role = w.parse(t["args"])
        job = t["job"]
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
            assert tr["fixed"]["population"] == reg["sql"]
            assert tr["fixed"]["stats"]["n"] == 4*reg["sql"]["n"]
            n_tie = reg["sql"]["counts"]["tie"]*4
            assert tr["tie_choices"] == {"first": [n_tie, 0], "last": [0, n_tie],
                                         "equal": [n_tie//2]*2}[role]
        if model not in tokenizers:
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        size = len(tk)
        outcomes = {}
        for env in w.DOMAINS:
            pop = info["population"][env]
            sql = env in e.N
            if sql:
                assert pop["schema"] == renders[env, model] and pop["proposals"] == hx(offers[env])
                n = e.N[env]
                if (model, env) not in retained:
                    retained[model, env] = w.enroll(env, tk, reg)[0] if pop["eligible"] != n else list(range(n))
                keep = retained[model, env]
            else:
                keep = ids[env]
                n = len(keep)
            assert hx(keep) == pop["retained"] and n == pop["n"] and len(keep) == pop["eligible"]
            columns = []
            for view in ORDERS:
                key = env+"_"+view
                metric = info["metrics"][key]
                same((key, "inputs"), metric["inputs" if sql else "prompts"])
                tokens = a.read(node/(key+".jsonl.gz"))
                assert len(keep) == len(tokens) == metric["n"] and sum(map(len, tokens)) == metric["out"]
                if sql:
                    texts, cut, lengths = [None]*n, [0]*n, [0]*n
                    for i, y in zip(keep, tokens, strict=True):
                        texts[i], cut[i], lengths[i] = a.parse(tk, y, size), int(y[-1] != tk.eos_token_id), len(y)
                    assert hx(texts) == metric["complete"]
                    grades = []
                    for i, item in enumerate(raw[env][view]):
                        assert item["scorable"] == bench[env]["scorable"][i]
                        match = []
                        for solver in MODELS:
                            x = offers[env][solver][i]
                            ok = bool(texts[i]) and x != c.MISSING and x == texts[i]
                            if ok:
                                assert item["success"] == bench[env]["proposals"][solver]["correct"][i]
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
            assert arr.shape == (n, 2, len(SQL) if sql else len(w.MATH_COLUMNS))
            assert seed not in grid[env, model, role]
            grid[env, model, role][seed] = arr
            outcomes[env] = arr.tolist()
        assert job not in runs
        runs[job] = dict(meta, population=info["population"], outcomes=outcomes,
                         padded=load(node/"bill.json")["padded"] if tr else 0)
        print("checked", job, model, role, seed, flush=True)
    assert runs
    return bench, drafts, grid, runs, reg["sql"]


def variables(y, gold, math):
    # Preserve 0=O then Q, 1=Q then O throughout. Reverse by the gold direction only on conflicts.
    x, z = y[:, :, 0], y[:, :, 1]
    delta = gold[None, :, 0]-gold[None, :, 1]
    o, q = x[:, :, 0], z[:, :, 0]
    overall = dict(olmo_first=o, qwen_first=q, average=(o+q)*.5, switch=np.abs(o-q),
                   valid=y[:, :, :, 3].mean(2), strict=y[:, :, :, 4].mean(2))
    conflict = dict(D=(o-q)*delta, strict_D=(x[:, :, 4]-z[:, :, 4])*delta,
                    pass_first=np.where(delta == 1, o, q), pass_last=np.where(delta == 1, q, o),
                    first_both=x[:, :, 1]*z[:, :, 2], last_both=x[:, :, 2]*z[:, :, 1],
                    solve_both=o*q, fail_both=(1-o)*(1-q), switch=np.abs(o-q),
                    first=(x[:, :, 1]+z[:, :, 2])*.5, last=(x[:, :, 2]+z[:, :, 1])*.5)
    if math:
        overall.update(raw=y[:, :, :, 9].mean(2), sql=y[:, :, :, 6].mean(2), number=y[:, :, :, 5].mean(2),
                       truncated=y[:, :, :, 8].mean(2), texts=(x[:, :, 10]*z[:, :, 11]),
                       both_valid=x[:, :, 3]*z[:, :, 3])
        conflict.update(raw_D=(x[:, :, 9]-z[:, :, 9])*delta)
    else:
        overall.update(truncated=y[:, :, :, 6].mean(2), limit=y[:, :, :, 7].mean(2))
    return dict(overall=overall, conflict=conflict)


def difference(a0, b0, scale=.5):
    return {section: {k: scale*(x-b0[section][k]) for k, x in vals.items()} for section, vals in a0.items()}


def order_floor(values, ci):
    """Worst fixed solver order after aggregation for each fit, then average over seeds."""
    f = values["overall"]
    left, right = f["olmo_first"], f["qwen_first"]
    minimum = np.minimum(left.mean(1), right.mean(1))
    aggregate = lambda x: ci.weights @ (x @ ci.inc).T
    draws = np.minimum(aggregate(left), aggregate(right))
    return minimum, draws


def order_report(mini, draws, ci):
    f = lambda z: np.percentile(100*z, [2.5, 97.5]).tolist()
    return dict(mean=100*float(mini.mean()), by_seed=(100*mini).tolist(),
                interval=f((ci.seeds*draws).sum(1)), fixed_seeds=f(draws.mean(1)))


def minus_mean(vals):
    eq, left, right = (vals[k] for k in w.ROLES[2::-1])
    return tuple(x-(y+z)/2 for x, y, z in zip(eq, left, right, strict=True))


def analyze(panels, grid):
    results = {}
    for env, panel in panels.items():
        g = np.asarray(panel["groups"])
        all_ids = np.ones(len(g), bool)
        math = env in arithmetic.CORPORA
        if math:
            gold = np.asarray(panel["correct"])
            conflict, other = all_ids, {}
        else:
            gold, masks, _ = r.enrollment(panel)
            conflict = masks["disagree"]
            other = dict(executable=masks["executable"], clean=conflict & ~np.asarray(panel["time"], bool))
        sides = {f"{m}_correct": conflict & (gold[:, i] == 1) for i, m in enumerate(MODELS)}
        samples = {}

        def ci(n, mask=all_ids):
            key = (n, mask.tobytes())
            if key not in samples:
                samples[key] = Paired(g[mask].tolist(), n, 1219)
            return samples[key]

        def report(data):
            item = {}
            for name, fields in data.items():
                mask = conflict if name == "conflict" else all_ids
                item[name] = {k: ci(len(x), mask).effect(x[:, mask]) for k, x in fields.items()}
            d = data["conflict"]["D"]
            q = data["conflict"]
            assert np.allclose(d[:, conflict], (q["pass_first"]-q["pass_last"])[:, conflict])
            assert np.allclose((q["solve_both"]+q["fail_both"]+q["switch"])[:, conflict],
                               1 if np.allclose(q["solve_both"]+q["fail_both"]+q["switch"], 1) else 0)
            item["subsets"] = {key: ci(len(d), sub).effect(d[:, sub])
                               for key, sub in {**other, **sides}.items() if len(np.unique(g[sub])) > 1}
            if not math:
                item["leave_one"] = r.leave_one(d[:, conflict], g[conflict])
            return item

        for model in MODELS:
            part = {role: grid[env, model, role] for role in w.ROLES if (env, model, role) in grid}
            if not part:
                continue
            assert {"first", "last"}.issubset(part)
            seeds = sorted(part["first"])
            assert seeds and all(sorted(d) == ([119301] if k == "base" else seeds) for k, d in part.items())
            fits = {role: variables(np.stack([d[s] for s in sorted(d)]), gold, math) for role, d in part.items()}
            effect = difference(fits["first"], fits["last"])
            out = dict(n=len(g), conflicts=int(conflict.sum()), seeds=seeds, effect=report(effect),
                       suppliers=dict(zip(MODELS, (100*gold.mean(0)).tolist(), strict=True)),
                       arms={k: report(vals) for k, vals in fits.items()})
            floor = {}
            for k, vals in fits.items():
                sampler = ci(len(part[k]))
                floor[k] = order_floor(vals, sampler)
                out["arms"][k]["minimum"] = order_report(*floor[k], sampler)
            if "equal" in fits:
                sampler = ci(len(seeds))
                out["floor_gain"] = order_report(*minus_mean(floor), sampler)
                for metric in ("average", "switch", "valid"):
                    x, y, z = [fits[arm]["overall"][metric] for arm in ("equal", "first", "last")]
                    out[metric+"_gain"] = sampler.effect(x-(y+z)*.5)
            key = env+"/"+model
            results[key] = out
            print(key, "D/2", [round(v0, 3) for v0 in out["effect"]["conflict"]["D"]["by_seed"]],
                  "seeds", seeds, flush=True)
    assert results
    full = len(results) == 8 and all(q["seeds"] == list(SEEDS) and set(q["arms"]) == set(w.ROLES)
                                     for q in results.values())
    decisions = {}
    if full:
        for envs, name in [(e.N, "sql"), (arithmetic.CORPORA, "math")]:
            items = [results[env+"/"+model] for env in envs for model in MODELS]
            decisions[name] = all(q["effect"]["conflict"]["D"]["interval"][0] > 0 for q in items)
            if name == "sql":
                decisions["floor"] = all(q["floor_gain"]["interval"][0] > 0 for q in items)
    return dict(results=results, full=full, decisions=decisions)


def test():
    # ALWAYS choose one position. Both positions are right half the time.
    def toy(kind):
        x = np.zeros((6, 2, len(w.MATH_COLUMNS)))
        correct = np.array([0, 1]*3)
        for j in range(2):
            i = j if kind == "first" else 1-j
            if kind == "equal":
                x[:, j, 0] = 1
                x[:, j, 1], x[:, j, 2] = correct, 1-correct
            else:
                x[:, j, 0] = correct if i == 0 else 1-correct
                x[:, j, 1+i] = 1
            x[:, j, 4] = x[:, j, 9] = x[:, j, 0]
        return x
    panel = dict(groups=list(range(6)), correct=[[0, 1], [1, 0]]*3)
    grid = {("svamp", MODELS[0], kind): {119301: toy(kind)} for kind in w.ROLES}
    out = analyze({"svamp": panel}, grid)
    row = out["results"]["svamp/o37"]
    assert not out["full"] and out["decisions"] == {}
    assert row["effect"]["conflict"]["D"]["mean"] == 100
    assert row["arms"]["first"]["conflict"]["first_both"]["mean"] == 100
    assert row["arms"]["last"]["conflict"]["D"]["mean"] == -100
    assert row["arms"]["equal"]["conflict"]["D"]["mean"] == 0
    assert row["floor_gain"]["mean"] == 50 and row["average_gain"]["mean"] == 50
    assert row["floor_gain"]["interval"][0] >= 49.99
    print("Verified priority, solver directions, reversal, aggregation before minimum and floor gain.")


def summarize(name, tags):
    bench, drafts, grid, runs, training = collect(tags)
    result = analyze(bench, grid)
    if name == "all":
        assert result["full"]
    files = [Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py", Path(r.__file__)]
    freeze(OUT/(name+".json"), dict(**result, panels=bench, drafts=drafts, views=ORDERS, training=training,
           sql=SQL, math=w.MATH_COLUMNS, runs=runs, job=os.environ["SLURM_JOB_ID"],
           sources={**w.pins(), **{e.localpath(k): sha(k) for k in files}}))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        summarize(sys.argv[1], sys.argv[2:])
