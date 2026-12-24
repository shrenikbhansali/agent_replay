"""Can students from other families acquire the same source and position preferences?"""
from contextlib import contextmanager
from pathlib import Path
import os
import sqlite3
import sys

import choose1217 as v
import cohort1218 as p
import propose1205 as solver
import ties1219 as t
from choose1217 import a, f, l, e, u, ROOT, hx, sha, load, freeze, adapter_digest, confirm, frozen
from ties1219 import arithmetic, math_grades, MATH_COLUMNS

OUT = ROOT/"results/program/1223"
PLAN = ROOT/"notes/1223_pre.md"
NEW = ("gemma412", "ms24")
MODELS = (*v.MODELS, *NEW)
SOURCE = ("A", "B", "balanced")
POSITION = ("first", "last", "equal")
DUAL = ("oqA", "oqB", "qoA", "qoB")
SINGLES = ("o37A", "o37B")
PLAIN = ("oq", "qo")
BUDGET = dict(o37=5120, qwen3=4096, gemma412=2620, ms24=2560)
SQL = ("success", "match_o", "match_q", "valid", "strict", "tokens", "cut", "limit")


def parse(args):
    model, k, role = args
    assert model in MODELS and k in ("1", "2", "3")
    assert role in (*SOURCE, *POSITION, "base")
    if role in POSITION:
        assert model in NEW
    if role in ("base", "balanced"):
        assert k == "1"
    return model, 119300+int(k), role


def pins(model):
    extra = [PLAN, Path(__file__), p.INDEX, Path(solver.__file__), Path(solver.gem.__file__),
             ROOT/"env"/(model+".json"), solver.gem.PKG/"SHA256SUMS"]
    return {**t.pins(), **{e.localpath(k): sha(k) for k in extra}}


@contextmanager
def setup(model):
    if model in NEW:
        with solver.setup(model):
            yield
    else:
        a.setup(model)
        yield


def views(env, role):
    which = ()
    if role in SOURCE or role == "base":
        which += DUAL+(SINGLES if env in e.N else ())
    if role in POSITION or role == "base":
        which += PLAIN
    assert which
    return which


def preparation(env, tk, role):
    labels = views(env, role)
    flag = role in SOURCE or role == "base"
    plain = role in POSITION or role == "base"
    data = load(t.c.INDEX)
    seqs = {}
    if env in e.N:
        ids = p.check()[env]["selected"]
        if flag:
            kept, record, prompts = v.prepare(env, tk)
            assert set(ids).issubset(kept)
            for name in (*DUAL, *SINGLES):
                seqs[name] = [prompts[name][i] for i in ids]
            del prompts
        if plain:
            kept, other, prompts = t.enroll(env, tk, data)
            assert set(ids).issubset(kept)
            if flag:
                assert record["render"] == other["schema"] and record["drafts"] == other["proposals"]
            select = {i: j for j, i in enumerate(kept)}
            for name in PLAIN:
                seqs[name] = [prompts[name][select[i]] for i in ids]
            del prompts
        cap = a.CAP
    else:
        ids = data["math"][env]["indices"]
        if flag:
            items = arithmetic.m.resources()[1][env]
            bank = arithmetic.offers()[env]
            for name in DUAL:
                labels_orig = (name[-1], "B" if name[-1] == "A" else "A")
                direction = 1 if name.startswith("oq") else -1
                group = []
                for i in ids:
                    first, second = [bank[model][i] for model in v.MODELS][::direction]
                    assert first and second
                    msg = t.math(items[i]["question"], first, second)
                    q, x, y = msg[1]["content"].split(t.FIELD)
                    l1, l2 = labels_orig[::direction]
                    field = lambda tag: t.FIELD.replace("another solver", "solver "+tag)
                    msg[1]["content"] = q+field(l1)+x+field(l2)+y
                    group.append(msg)
                seqs[name] = l.inputs(tk, group)
        if plain:
            kept, _, prompts = t.enroll(env, tk, data)
            assert kept == ids
            seqs.update(prompts)
        cap = arithmetic.CAP
    if flag:
        for name in ("oq", "qo", *(("o37",) if env in e.N else ())):
            for left, right in zip(seqs[name+"A"], seqs[name+"B"], strict=True):
                assert len(left) == len(right) and sum(x != y for x, y in zip(left, right, strict=True)) == (
                    1 if name == "o37" else 2)
    assert tuple(seqs) == labels
    assert all(len(z) == len(ids) and max(map(len, z))+cap <= 4096 for z in seqs.values())
    return ids, seqs


def training(tk, seed, role):
    if role in SOURCE:
        return f.dataset(tk, e.amended.resources(), seed, role)
    if role in POSITION:
        return t.training(tk, t.c.resources(), seed, role)
    assert role == "base"
    return [], None


def test(model):
    with setup(model):
        tk = l.c.get_tokenizer(model)
        same = {}
        for k in (*SOURCE, *(POSITION if model in NEW else ())):
            rows, ds = training(tk, 119301, k)
            if k in SOURCE:
                for field in ("inputs", "fixed", "stats"):
                    assert same.setdefault(field, ds[field]) == ds[field]
            else:
                assert same.setdefault("tie", ds["fixed"]) == ds["fixed"]
            print(k, len(rows), sum(len(x[2]) for batch in rows for x in batch), flush=True)
        for env in t.DOMAINS:
            ids, seqs = preparation(env, tk, "base")
            print(env, len(ids), len(seqs), max(max(map(len, s)) for s in seqs.values()), flush=True)
    print("Verified label and target contrasts in both domains.", model, hx(pins(model)), flush=True)


def deploy(node, r, tk, role, state, files, check):
    metrics, grades, ids_by_env, sql = {}, {}, {}, {}
    for env in t.DOMAINS:
        ids, seqs = preparation(env, tk, role)
        ids_by_env[env] = ids
        if env in e.N:
            sql[env] = {}
        elif check:
            grades[env] = {}
        for name, prompts in seqs.items():
            key = env+"_"+name
            if env in e.N:
                replies, info = a.generate(node, key, tk, prompts, r)
                metrics[key] = info
                full = [None]*e.N[env]
                for i, answer in zip(ids, replies, strict=True):
                    full[i] = answer
                sql[env][name] = full
            else:
                ys, answers, info, _ = arithmetic.generate(node, key, tk, prompts, r)
                if check:
                    replies = [(x, l.stopped(tk, z), len(z)) for x, z in zip(answers, ys, strict=True)]
                    grades[env][name] = math_grades(env, ids, replies)
                metrics[key] = info
            files.append(key+".jsonl.gz")
            if not check:
                assert adapter_digest(r) == state["after"]
        del seqs
    if check:
        offers = u.bank()
        with frozen():
            for env, stream in sql.items():
                raw = e.grade(env, stream)
                grades[env] = {}
                for name in stream:
                    ys = a.read(node/(env+"_"+name+".jsonl.gz"))
                    values = []
                    for i, ids in zip(ids_by_env[env], ys, strict=True):
                        actual = stream[name][i]
                        mark = [int(bool(actual) and actual == offers[key][env][i]) for key in v.MODELS]
                        assert sum(mark) <= 1
                        row = raw[name][i]
                        values.append([int(row["success"]), *mark, int(row["valid"]), int(row["strict"]),
                                       len(ids), int(ids[-1] != tk.eos_token_id), int(row["status"] == "limit")])
                    grades[env][name] = values
    return metrics, grades, ids_by_env


def run(args, job, check):
    model, seed, role = parse(args)
    with setup(model):
        if not check:
            u.w.strict.setup("strict")
        lock = pins(model)
        node = OUT/job
        if check:
            prev = load(node/"complete.json")
            assert prev["job"] == job and prev["args"] == args and prev["pins"] == lock
            assert all(sha(node/k) == value for k, value in prev["digests"].items())
            r, tk, state = None, l.c.get_tokenizer(model), prev["state"]
        else:
            node.mkdir(parents=True)
            r = l.init(model, seed, node)
            r.budget = BUDGET[model]
            tk = r.tok
            state = dict(before=adapter_digest(r))
        meta = load(node/"environment.json")
        assert meta["seed"] == seed and meta["model"] == model and "H200" in meta["device"]
        assert meta["base"] == load(ROOT/"env"/(model+".json"))
        assert meta["rank"] == 8 and meta["max_logit_diff"] < .25
        files = ["environment.json"]
        xs, ds = training(tk, seed, role)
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
        metrics, grades, ids = deploy(node, r, tk, role, state, files, check)
        assert pins(model) == lock
        info = dict(job=job, args=args, state=state, device=meta["device"], pins=lock, membership=ids,
                    budget=BUDGET[model], training=ds, metrics=metrics, digests={k: sha(node/k) for k in files})
        if check:
            assert info == prev and os.environ["SLURM_JOB_ID"] != job
            assert set(grades) == set(t.DOMAINS)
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
    model, seed, role = parse(task["args"])
    assert info["args"] == task["args"] and info["pins"] == pins(model)
    assert info["device"] == meta["device"] and (meta["model"], meta["seed"], meta["gpu"]) == (model, seed, "h200")
    assert stamp["clock"] == v.audit.clock.EPOCH and all(stamp[k] == info[k] for k in ("receipt", "verifier"))
    assert stamp["grades"] == sha(node/"grades.json")
    grades = load(node/"grades.json")
    assert set(grades) == set(t.DOMAINS)
    assert set(info["metrics"]) == {k+"_"+h for k in t.DOMAINS for h in views(k, role)}
    registration = load(t.c.INDEX)
    sql = p.check()
    for env in t.DOMAINS:
        ids = sql[env]["selected"] if env in e.N else registration["math"][env]["indices"]
        assert ids == info["membership"][env]
        assert set(grades[env]) == set(views(env, role))
        assert all(len(z) == len(ids) for z in grades[env].values())
    environment = load(node/"environment.json")
    return info, dict(meta, weights=info["state"], scores=sha(node/"scores.json"),
                      logits=environment["max_logit_diff"], trainable=environment["trainable"]), grades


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
