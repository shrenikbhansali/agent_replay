"""Arbitration between competing real programs after balanced training with one labeled draft."""
import os
from pathlib import Path
import sqlite3
import sys

import assess1209 as u
import clockaudit1209 as audit
import source1212 as f
from assess1209 import a, l, e, hx, sha, load, freeze, adapter_digest, ROOT
from bxproof import confirm
from sqlite_clock1209 import frozen

OUT = ROOT / "results/program/1217"
PLAN = ROOT / "notes/1217_pre.md"
MODELS = u.MODELS
SINGLES = ("o37", "gemma412")
TAGS = ("A", "B")
POLICY = ("A", "B", "balanced", "base")
VIEWS = ("oqA", "oqB", "qoA", "qoB", "o37A", "o37B", "gemma412A", "gemma412B")


def parse(args):
    corpus, model, k, role = args
    assert corpus in e.N and model in MODELS and k in ("1", "2", "3") and role in POLICY
    if role == "base":
        assert k == "1"
    return corpus, model, 119300 + int(k), role


def pins():
    audit.required()
    more = [PLAN, Path(__file__), f.PLAN, Path(f.__file__), audit.AUDIT]
    return {**u.pins("both"), **audit.sources(), **{e.localpath(k): sha(k) for k in more}}


def dual(catalog, goal, x, y, label_o, o_first):
    """The last character of a dual view is OLMo's assigned letter, independent of position."""
    label_q = "B" if label_o == "A" else "A"
    first, second = [(label_o, x), (label_q, y)][::1 if o_first else -1]
    msg = f.prompt(catalog, goal, first[1], first[0])
    end = "\n\nReturn only the final query."
    body = msg[1]["content"]
    assert body.endswith(end)
    field = "\n\nA draft from solver " + second[0] + ", which may be wrong\n" + second[1]
    msg[1]["content"] = body[:-len(end)] + field + end
    return msg


def render(corpus, tk):
    data = e.public(corpus)
    offers = u.bank()
    catalog, goals = data["catalog"], data["goals"]
    initial = l.inputs(tk, [a.prompt(catalog, g) for g in goals])
    schemas = [catalog[g["db"]] if len(x) <= u.MAX-u.RESERVE else u.schema(tk, catalog, g)
               for g, x in zip(goals, initial, strict=True)]
    return goals, schemas, {k: offers[k][corpus] for k in u.PROPOSERS}


def prepare(corpus, tk):
    goals, schemas, offers = render(corpus, tk)
    groups = {}
    catalog = e.public(corpus)["catalog"]
    rows = dict(shortened=sum(s != catalog[g["db"]] for s, g in zip(schemas, goals, strict=True)),
                render=hx(schemas), n=len(goals), drafts=hx(offers), questions=hx(goals))
    eligible = [s is not None for s in schemas]
    for mode in ("oq", "qo", *SINGLES):
        prompts = {v: [] for v in TAGS}
        for i, (goal, schema) in enumerate(zip(goals, schemas, strict=True)):
            cat = {goal["db"]: schema or ""}
            for label in TAGS:
                if mode in SINGLES:
                    prompt = f.prompt(cat, goal, offers[mode][i], label)
                else:
                    prompt = dual(cat, goal, offers["o37"][i], offers["qwen3"][i], label, mode == "oq")
                prompts[label].append(prompt)
            x, y = (prompts[v][-1] for v in TAGS)
            assert x[0] == y[0]
            key = lambda t: "\n\nA draft from solver " + t + ", which may be wrong\n"
            left, right = x[1]["content"], y[1]["content"]
            assert left.count(key("A")) == 1
            assert left.count(key("B")) == int(mode not in SINGLES)
            assert left.replace(key("A"), key("_")).replace(key("B"), key("A")).replace(key("_"), key("B")) == right
        for label in TAGS:
            groups[mode+label] = l.inputs(tk, prompts[label])
        steps = 1 if mode in SINGLES else 2
        for i, (x, y) in enumerate(zip(groups[mode+"A"], groups[mode+"B"], strict=True)):
            assert len(x) == len(y) and sum(a0 != b0 for a0, b0 in zip(x, y, strict=True)) == steps
            if len(x) > u.MAX:
                eligible[i] = False
    assert tuple(groups) == VIEWS and len(goals) == e.N[corpus]
    keep = [i for i, flag in enumerate(eligible) if flag]
    assert keep
    return keep, dict(rows, missing=len(goals)-len(keep), retained=hx(keep)), groups


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    data = e.amended.resources()
    identical = {}
    for role in POLICY[:-1]:
        steps, ds = f.dataset(tk, data, 119301, role)
        for key in ("fixed", "inputs", "stats"):
            assert identical.setdefault(key, ds[key]) == ds[key]
        assert ds["fixed"]["copies"] == 1882 and len(steps) == 384
        print(model, role, ds["by_label"], ds["maxima"], flush=True)
    for corpus in e.N:
        ids, pop, texts = prepare(corpus, tk)
        print(corpus, model, len(ids), pop["shortened"], pop["missing"],
              {view: max(map(len, rows)) for view, rows in texts.items()}, flush=True)
        del texts
    print("Exact display and label checks passed.", model, hx(pins()), flush=True)


def run(args, job, check):
    corpus, model, seed, role = parse(args)
    if not check:
        u.w.strict.setup("strict")
    a.setup(model)
    node = OUT / job
    lock = pins()
    budget = {"qwen3": 4096, "o37": 5120}[model]
    if check:
        prev = load(node / "complete.json")
        assert prev["job"] == job and prev["args"] == args and prev["pins"] == lock
        assert all(sha(node/k) == v for k, v in prev["digests"].items())
        tk = l.c.get_tokenizer(model)
        r, state = None, prev["state"]
    else:
        node.mkdir(parents=True)
        r = l.init(model, seed, node)
        r.budget = budget
        tk = r.tok
        state = dict(before=adapter_digest(r))
    meta = load(node / "environment.json")
    assert meta["seed"] == seed and meta["model"] == model and "H200" in meta["device"]
    assert meta["base"] == load(ROOT / "env" / (model+".json"))
    files = ["environment.json"]
    ds = None
    if role != "base":
        xs, ds = f.dataset(tk, e.amended.resources(), seed, role)
        if check:
            assert ds == prev["training"]
            bill = load(node / "bill.json")
        else:
            print("fit", args, ds, flush=True)
            bill = l.train(r, xs)
            state["after"] = adapter_digest(r)
            freeze(node / "bill.json", bill)
        assert state["before"] != state["after"] and bill["lr"] == .0001
        l.checkbill(bill, xs)
        files.append("bill.json")
    elif check:
        assert state["before"] == state["after"] and prev["training"] is None
    else:
        state["after"] = adapter_digest(r)
        assert state["before"] == state["after"]
    print("model", args, state["after"], flush=True)
    kept, population, texts = prepare(corpus, tk)
    print("membership", population, flush=True)
    stats, decoded = {}, {}
    for view in VIEWS:
        outputs, metrics = a.generate(node, view, tk, [texts[view][i] for i in kept], r)
        if not check:
            assert adapter_digest(r) == state["after"]
        full = [None]*e.N[corpus]
        for i, x in zip(kept, outputs, strict=True):
            full[i] = x
        decoded[view] = full
        stats[view] = dict(metrics, all_outputs=hx(full))
        files.append(view+".jsonl.gz")
    assert pins() == lock
    record = dict(job=job, args=args, state=state, pins=lock, population=population, budget=budget,
                  training=ds, device=meta["device"], digests={k: sha(node/k) for k in files}, metrics=stats)
    if check:
        assert record == prev and os.environ["SLURM_JOB_ID"] != job
        with frozen():
            grades = e.grade(corpus, decoded)
        freeze(node/"grades.json", grades)
        index = dict(receipt=sha(node/"complete.json"), verifier=os.environ["SLURM_JOB_ID"])
        freeze(node/"scores.json", dict(index, clock=audit.clock.EPOCH, grades=sha(node/"grades.json")))
        freeze(node/"checked.json", dict(record, **index))
    else:
        freeze(node/"complete.json", record)


def verified(t):
    info, meta = confirm(OUT, t)
    path = OUT/t["job"]
    stamp = load(path / "scores.json")
    corpus, model, seed, _ = parse(t["args"])
    assert info["args"] == t["args"] and info["pins"] == pins()
    assert info["device"] == meta["device"] and (meta["model"], meta["seed"], meta["gpu"]) == (model, seed, "h200")
    assert stamp["clock"] == audit.clock.EPOCH and all(stamp[k] == info[k] for k in ("receipt", "verifier"))
    assert stamp["grades"] == sha(path / "grades.json")
    grades = load(path / "grades.json")
    assert set(info["metrics"]) == set(grades) == set(VIEWS)
    ids = [g["id"] for g in e.public(corpus)["goals"]]
    assert all([t["id"] for t in row] == ids for row in grades.values())
    return info, dict(meta, weights=info["state"], scores=sha(path/"scores.json")), grades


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
