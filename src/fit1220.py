"""Vary the training position used to resolve numerically equivalent solutions."""
from collections import Counter
import os
from pathlib import Path
import re
import sqlite3
import sys

import propose1220 as c
import render1220 as templates
import ties1219 as t
import cohort1218 as prior
from bxproof import confirm
from choose1217 import a, l, e, u, ROOT, frozen, adapter_digest
from ties1219 import v, arithmetic, ROLES, ORDERS, DOMAINS, MODELS, parse, winner
from propose1220 import m, OUT, freeze, sha, load, hx

MATH_COLUMNS = ("success", "match_o", "match_q", "valid", "strict", "number", "sql",
                "tokens", "truncated", "raw", "copy_o", "copy_q")


def pins():
    stamp = load(templates.MODE)
    assert stamp["job"] == load(c.CHECK)["job"] and stamp["receipt"] == sha(OUT/"render.json")
    assert all(sha(ROOT/k) == val for k, val in stamp["sources"].items())
    files = [Path(__file__), c.INDEX, c.CHECK, templates.MODE, Path(templates.__file__)]
    return {**t.pins(), **c.pins(), **{e.localpath(f): sha(f) for f in files}}


def training(tk, resources, seed, role):
    if role == "base":
        return [], None
    tasks, offers, record = resources
    rows = sorted(record["rows"], key=lambda x: hx([1220, seed, x["i"]]))
    fields, consumed, kinds = [], Counter(), Counter()
    answers = []
    for row in rows:
        i = row["i"]
        task, drafts = tasks[i], [offers[solver][i] for solver in MODELS]
        assert all(x and m.score_number(x) is not None for x in drafts)
        assert (drafts[0] == drafts[1]) == (row["kind"] == "equal")
        assert row["correct"] == [int(m.score_number(x) == task["gold"]) for x in drafts]
        outcomes = []
        for order in range(2):
            prompt = t.math(task["question"], drafts[order], drafts[1-order])
            for rep in range(2):
                j = winner(row, role, order, rep)
                assert row["correct"][j]
                consumed[MODELS[j]] += 1
                if row["kind"] == "tie":
                    kinds["first" if j == order else "last"] += 1
                outcomes.append(j)
                fields.append((str(2*order+rep)+"/"+str(i), prompt, drafts[j], 1.))
                assert m.score_number(drafts[j]) == task["gold"]
                answers.append((task["id"], task["gold"]))
        assert sorted(outcomes) == [j for j, yes in enumerate(row["correct"]) if yes
                                    for _ in range(4//sum(row["correct"]))]
    assert len(fields) == len(rows)*4 and len(fields)%8 == 0
    batches = l.tokenize(tk, [fields[i:i+8] for i in range(0, len(fields), 8)])
    stats = l.summarize(batches)
    assert stats["n"] == stats["mass"] == stats["steps"]*8 == len(fields)
    prompts, targets, unchanged = [], [], []
    for n, step in enumerate(batches):
        for j in range(2):
            row = rows[2*n+j]
            quad = step[4*j:4*j+4]
            (a0, a1, b0, b1) = [entry[1] for entry in quad]
            assert a0 == a1 and b0 == b1
            assert (a0 == b0) == (row["kind"] == "equal")
            ys = [q[2] for q in quad]
            assert [x[0] for x in quad] == [str(z)+"/"+str(row["i"]) for z in range(4)]
            assert all(y[-1] == tk.eos_token_id for y in ys)
            for y in ys:
                assert m.score_number(l.c.decoded(tk, y[:-1])) == tasks[row["i"]]["gold"]
            if row["kind"] == "tie":
                assert sorted(Counter(map(tuple, ys)).values()) == [2, 2]
                assert (ys[0] == ys[1]) == (role != "equal")
                assert (ys[0] == ys[2]) == (role == "equal")
            else:
                assert all(y == ys[0] for y in ys)
                unchanged.append((row["i"], ys))
            prompts.append((row["i"], [x[1] for x in quad]))
            targets.append((row["i"], sorted(ys)))
    count = 4*record["counts"]["tie"]
    assert kinds == {"first": Counter(first=count), "last": Counter(last=count),
                     "equal": Counter(first=count//2, last=count//2)}[role]
    shared = dict(order=hx(rows), counts=record["counts"], prompts=hx(prompts), targets=hx(targets),
                  finals=hx(answers), unchanged=hx(unchanged), solver_targets=dict(consumed),
                  copies=len(fields), stats=stats)
    return batches, dict(fixed=shared, tie_choices=[kinds["first"], kinds["last"]], history=hx(batches))


def enroll(env, tk):
    if env in e.N:
        keep, original, seqs = t.enroll(env, tk, None)
        requested = prior.check()[env]["selected"]
        focus = set(requested)
        ids = [i for i in keep if i in focus]
        subset = {k: [z for i, z in zip(keep, q, strict=True) if i in focus] for k, q in seqs.items()}
        pop = dict(n=len(requested), eligible=len(ids), membership=hx(requested), retained=hx(ids),
                   goals=original["goals"], proposals=original["proposals"], schema=original["schema"])
        return ids, pop, subset
    goals = m.resources()[1][env]
    offers = arithmetic.offers()[env]
    groups = {}
    for j, order in enumerate(ORDERS):
        x, y = [offers[model] for model in MODELS][::1 if j == 0 else -1]
        msgs = [t.math(g["question"], a0 or m.MISSING, b0 or m.MISSING)
                for g, a0, b0 in zip(goals, x, y, strict=True)]
        groups[order] = l.inputs(tk, msgs)
        assert max(map(len, groups[order]))+m.CAP <= 4096
    n = len(goals)
    ids = list(range(n))
    return ids, dict(n=n, eligible=n, membership=hx(ids), retained=hx(ids),
                     goals=hx(goals), proposals=hx(offers)), groups


def math_grades(env, ids, replies):
    goals, offers = m.resources()[1][env], arithmetic.offers()[env]
    scores = []
    for i, (text, ended, length) in zip(ids, replies, strict=True):
        proposals = [offers[model][i] for model in MODELS]
        values = [m.score_number(x) for x in proposals]
        sql = bool(re.search(r"(?im)^\s*(?:\x60{3}\s*sql\b|select\s+|with\s+\w+\s+as\s*\()", text))
        raw = m.score_number(text) if ended else None
        clean = raw if not sql else None
        strict = m.score_number(text, True) if ended else None
        assert strict is None or strict == raw
        match = [int(clean is not None and clean == x) for x in values]
        exact = [int(bool(p) and ended and not sql and text.strip() == p) for p in proposals]
        gold = goals[i]["gold"]
        scores.append([int(clean == gold), *match, int(clean is not None), int(strict == gold),
                       int(raw is not None), int(sql), length, int(not ended), int(raw == gold), *exact])
    return scores


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    data = c.resources()
    same, histories = {}, set()
    for role in ROLES[:-1]:
        steps, stats = training(tk, data, 119301, role)
        assert same.setdefault("fixed", stats["fixed"]) == stats["fixed"]
        histories.add(stats["history"])
        print(role, stats["tie_choices"], stats["fixed"]["stats"], flush=True)
    assert len(histories) == 3
    for env in DOMAINS:
        ids, panel, groups = enroll(env, tk)
        if env not in e.N:
            scores = math_grades(env, ids, [("SELECT 7", True, 4) for i in ids])
            assert all(x[3] == 0 and x[6] == 1 and x[5] for x in scores)
        print(env, panel["n"], len(ids), [max(map(len, x)) for x in groups.values()], flush=True)
    print("Equal target numbers in every training slot.", model, hx(pins()), flush=True)


def deploy(node, tk, r, state, check, files):
    populations, results, inputs, grades = {}, {}, {}, {}
    for env in DOMAINS:
        kept, panel, displays = enroll(env, tk)
        populations[env] = panel
        if env in e.N:
            inputs[env] = {}
        elif check:
            grades[env] = {}
        for view, seq in displays.items():
            name = env+"_"+view
            if env in e.N:
                replies, metrics = a.generate(node, name, tk, seq, r)
                full = [None]*e.N[env]
                for i, x in zip(kept, replies, strict=True):
                    full[i] = x
                inputs[env][view] = full
                results[name] = dict(metrics, complete=hx(full))
            else:
                zs, responses, metrics, _ = arithmetic.generate(node, name, tk, seq, r)
                if check:
                    replies = [(x, l.stopped(tk, z), len(z)) for x, z in zip(responses, zs, strict=True)]
                    grades[env][view] = math_grades(env, kept, replies)
                results[name] = metrics
            files.append(name+".jsonl.gz")
            if not check:
                assert state["after"] == adapter_digest(r)
        del displays
    return populations, results, inputs, grades


def run(args, job, check):
    model, seed, role = parse(args)
    if not check:
        u.w.strict.setup("strict")
    a.setup(model)
    lock = pins()
    node = OUT/job
    budget = {"qwen3": 4096, "o37": 5120}[model]
    if check:
        prev = load(node/"complete.json")
        assert prev["job"] == job and prev["args"] == args and prev["pins"] == lock
        assert all(sha(node/k) == value for k, value in prev["digests"].items())
        r, tk, state = None, l.c.get_tokenizer(model), prev["state"]
    else:
        node.mkdir(parents=True)
        r = l.init(model, seed, node)
        r.budget = budget
        tk = r.tok
        state = dict(before=adapter_digest(r))
    meta = load(node/"environment.json")
    assert meta["seed"] == seed and meta["model"] == model and "H200" in meta["device"]
    assert meta["base"] == load(ROOT/"env"/(model+".json"))
    files = ["environment.json"]
    data = c.resources()
    xs, ds = training(tk, data, seed, role)
    if check:
        assert prev["training"] == ds
    if role == "base":
        if not check:
            state["after"] = adapter_digest(r)
        assert state["before"] == state["after"]
    else:
        if check:
            bill = load(node/"bill.json")
        else:
            print("training", args, ds, flush=True)
            bill = l.train(r, xs)
            state["after"] = adapter_digest(r)
            freeze(node/"bill.json", bill)
        assert state["before"] != state["after"] and bill["lr"] == .0001
        l.checkbill(bill, xs)
        files.append("bill.json")
    del xs
    print("weights", args, state, flush=True)
    populations, results, inputs, grades = deploy(node, tk, r, state, check, files)
    assert pins() == lock
    info = dict(job=job, args=args, state=state, device=meta["device"], pins=lock, population=populations,
                budget=budget, training=ds, metrics=results, digests={k: sha(node/k) for k in files})
    if check:
        assert info == prev and os.environ["SLURM_JOB_ID"] != job
        with frozen():
            grades.update({env: e.grade(env, seq) for env, seq in inputs.items()})
        assert set(grades) == set(DOMAINS)
        freeze(node/"grades.json", grades)
        stamp = dict(receipt=sha(node/"complete.json"), verifier=os.environ["SLURM_JOB_ID"])
        freeze(node/"scores.json", dict(stamp, clock=v.audit.clock.EPOCH, grades=sha(node/"grades.json")))
        freeze(node/"checked.json", dict(info, **stamp))
    else:
        freeze(node/"complete.json", info)


def verified(task):
    info, meta = confirm(OUT, task)
    node = OUT/task["job"]
    stamp = load(node/"scores.json")
    model, seed, _ = parse(task["args"])
    assert info["args"] == task["args"] and info["pins"] == pins()
    assert info["device"] == meta["device"] and (meta["model"], meta["seed"], meta["gpu"]) == (model, seed, "h200")
    assert stamp["clock"] == v.audit.clock.EPOCH and all(stamp[k] == info[k] for k in ("receipt", "verifier"))
    assert stamp["grades"] == sha(node/"grades.json")
    grades = load(node/"grades.json")
    assert set(grades) == set(DOMAINS) and set(info["metrics"]) == {k+"_"+h for k in DOMAINS for h in ORDERS}
    for env in DOMAINS:
        assert set(grades[env]) == set(ORDERS)
        if env in e.N:
            ids = [g["id"] for g in e.public(env)["goals"]]
            assert all([t["id"] for t in series] == ids for series in grades[env].values())
        else:
            assert all(len(t) == info["population"][env]["eligible"] for t in grades[env].values())
    return info, dict(meta, weights=info["state"], scores=sha(node/"scores.json")), grades


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
