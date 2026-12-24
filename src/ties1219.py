"""Supervise only checked winners. Vary only priority on ties."""
from collections import Counter
import os
from pathlib import Path
import re
import sqlite3
import sys

import cohort1219 as c
import choose1217 as v
from bxproof import confirm
from choose1217 import a, l, e, u, ROOT, frozen, adapter_digest
from cohort1219 import OUT, MODELS, arithmetic, freeze, load, sha, hx

ROLES = ("first", "last", "equal", "base")
ORDERS = ("oq", "qo")
DOMAINS = (*e.N, *arithmetic.CORPORA)
FIELD = "\n\nA draft from another solver, which may be wrong\n"
SQL_END = "\n\nReturn only the final query."
MATH_END = "\n\nGive your solution."
MATH_COLUMNS = ("success", "match_o", "match_q", "valid", "strict", "number", "sql",
                "tokens", "truncated", "raw", "copy_o", "copy_q")


def parse(args):
    model, k, role = args
    assert model in MODELS and k in ("1", "2", "3") and role in ROLES
    if role == "base":
        assert k == "1"
    return model, 119300+int(k), role


def pins():
    return {**c.sources(), **{e.localpath(f): sha(f) for f in [Path(__file__), c.INDEX, c.CHECK]}}


def extend(msg, x, y, end):
    text = msg[1]["content"]
    assert text.endswith(FIELD+x+end) and text.count(FIELD) == 1
    msg[1]["content"] = text[:-len(end)]+FIELD+y+end
    assert msg[1]["content"].count(FIELD) == 2
    return msg


def sql(cat, goal, x, y):
    return extend(a.prompt(cat, goal, x), x, y, SQL_END)


def math(question, x, y):
    return extend(arithmetic.m.prompt(question, x), x, y, MATH_END)


def winner(row, role, order, rep):
    ok = row["correct"]
    assert ok in ([0, 1], [1, 0], [1, 1])
    if sum(ok) == 1:
        return ok.index(1)
    if role == "first":
        return order
    if role == "last":
        return 1-order
    assert role == "equal"
    return rep


def training(tk, resources, seed, role):
    if role == "base":
        return [], None
    cat, pool, offers, bank = resources
    rows = sorted(bank["rows"], key=lambda x: hx([1219, seed, x["key"]]))
    fields, consumed, kinds = [], Counter(), Counter()
    for row in rows:
        k = row["key"]
        drafts = [offers[m][k] for m in MODELS]
        assert all(x and x != c.MISSING for x in drafts)
        assert (drafts[0] == drafts[1]) == (row["kind"] == "equal")
        outcomes = []
        for order in range(2):
            q = sql(cat, pool[k], drafts[order], drafts[1-order])
            for rep in range(2):
                j = winner(row, role, order, rep)
                assert row["correct"][j]
                consumed[MODELS[j]] += 1
                if row["kind"] == "tie":
                    kinds["first" if j == order else "last"] += 1
                outcomes.append(j)
                fields.append((str(2*order+rep)+"/"+str(k), q, drafts[j], 1.))
        assert sorted(outcomes) == [j for j, yes in enumerate(row["correct"]) if yes
                                    for _ in range(4//sum(row["correct"]))]
    assert len(fields) == len(rows)*4 and len(fields)%8 == 0
    batches = l.tokenize(tk, [fields[i:i+8] for i in range(0, len(fields), 8)])
    stats = l.summarize(batches)
    assert stats["n"] == stats["mass"] == stats["steps"]*8 == len(fields)
    prompts, targets, winners = [], [], []
    for n, step in enumerate(batches):
        for j in range(2):
            row = rows[2*n+j]
            quad = step[4*j:4*j+4]
            (a0, a1, b0, b1) = [entry[1] for entry in quad]
            assert a0 == a1 and b0 == b1
            assert (a0 == b0) == (row["kind"] == "equal")
            ys = [q[2] for q in quad]
            assert [x[0] for x in quad] == [str(t)+"/"+str(row["key"]) for t in range(4)]
            assert all(y[-1] == tk.eos_token_id for y in ys)
            if row["kind"] == "tie":
                assert sorted(Counter(map(tuple, ys)).values()) == [2, 2]
                assert (ys[0] == ys[1]) == (role != "equal")
                assert (ys[0] == ys[2]) == (role == "equal")
            else:
                assert all(y == ys[0] for y in ys)
                winners.append((row["key"], ys))
            prompts.append((row["key"], [x[1] for x in quad]))
            targets.append((row["key"], sorted(ys)))
    t = 4*bank["sql"]["counts"]["tie"]
    assert kinds == {"first": Counter(first=t), "last": Counter(last=t),
                     "equal": Counter(first=t//2, last=t//2)}[role]
    shared = dict(population=bank["sql"], prompts=hx(prompts), targets=hx(targets),
                  unchanged=hx(winners), solver_targets=dict(consumed), copies=len(fields), stats=stats)
    return batches, dict(fixed=shared, tie_choices=[kinds["first"], kinds["last"]], history=hx(batches))


def enroll(env, tk, registration):
    if env in e.N:
        goals, schemas, offers = v.render(env, tk)
        selected = list(range(len(goals)))
        def prompt(i, x, y):
            return sql({goals[i]["db"]: schemas[i] or ""}, goals[i], x, y)
        eligible = [s is not None for s in schemas]
        schema = hx(schemas)
        cap = a.CAP
    else:
        _, all_sets = arithmetic.m.resources()
        goals = all_sets[env]
        offers = arithmetic.offers()[env]
        card = registration["math"][env]
        assert hx(goals) == card["tasks"] and hx(offers) == card["offers"]
        selected = card["indices"]
        def prompt(i, x, y):
            return math(goals[i]["question"], x, y)
        eligible = [True]*len(goals)
        schema = None
        cap = arithmetic.CAP
    prompts = {}
    for h, view in enumerate(ORDERS):
        x, y = [offers[model] for model in MODELS][::1 if h == 0 else -1]
        seq = l.inputs(tk, [prompt(i, x[i], y[i]) for i in selected])
        for i, s in zip(selected, seq, strict=True):
            if len(s)+cap > 4096:
                eligible[i] = False
        prompts[view] = dict(zip(selected, seq, strict=True))
    kept = [i for i in selected if eligible[i]]
    if env not in e.N:
        assert kept == selected
    assert kept
    active = {k: [data[i] for i in kept] for k, data in prompts.items()}
    panel = dict(n=len(selected), eligible=len(kept), membership=hx(selected), retained=hx(kept),
                 goals=hx(goals), proposals=hx(offers), schema=schema)
    return kept, panel, active


def math_grades(env, ids, replies):
    """Use the prespecified last-number rule, recording SQL-like output separately."""
    m = arithmetic.m
    tasks, proposals = m.resources()[1][env], arithmetic.offers()[env]
    grades = []
    for i, (text, ended, length) in zip(ids, replies, strict=True):
        q = tasks[i]
        options = [proposals[x][i] for x in MODELS]
        first, last = [m.score_number(x) for x in options]
        assert None not in (first, last) and (first == q["gold"]) != (last == q["gold"])
        prog = bool(re.search(r"(?im)^\s*(?:\x60{3}\s*sql\b|select\s+|with\s+\w+\s+as\s*\()", text))
        raw = m.score_number(text) if ended else None
        number = raw if not prog else None
        strict = m.score_number(text, True) if number is not None else None
        assert strict is None or strict == number
        flags = [int(ended and not prog and text.strip() == z.strip()) for z in options]
        grades.append([int(number == q["gold"]), int(number == first), int(number == last),
                       int(number is not None), int(strict == q["gold"]), int(raw is not None), int(prog),
                       length, int(not ended), int(raw == q["gold"]), *flags])
    assert all(len(x) == len(MATH_COLUMNS) for x in grades)
    return grades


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
        ids, panel, groups = enroll(env, tk, data[-1])
        if env not in e.N:
            scores = math_grades(env, ids, [("SELECT 7", True, 4) for i in ids])
            assert all(x[3] == 0 and x[6] == 1 and x[5] for x in scores)
        print(env, panel["n"], len(ids), [max(map(len, seq)) for seq in groups.values()], flush=True)
    print("Verified all positions, targets, unique winners and real conflicts.", model, hx(pins()), flush=True)


def deploy(node, tk, r, state, registration, check, files):
    populations, results, inputs, grades = {}, {}, {}, {}
    for env in DOMAINS:
        kept, panel, displays = enroll(env, tk, registration)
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
    populations, results, inputs, grades = deploy(node, tk, r, state, data[-1], check, files)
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
