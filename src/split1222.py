"""Separate each label's contribution to a joint swap, keeping the programs fixed."""
import os
from pathlib import Path
import sqlite3
import sys

import cohort1218 as p
import choose1217 as v
from choose1217 import a, l, e, u, f, ROOT, frozen, adapter_digest, confirm, sha, load, freeze, hx

OUT = ROOT/"results/program/1222"
PLAN = ROOT/"notes/1222_pre.md"
ORDERS = ("oq", "qo")
NAMES = ("AA", "AB", "BA", "BB", "AC", "BC", "CA", "CB")
VIEWS = tuple(k+q for k in ORDERS for q in NAMES)
HEADER = "\n\nA draft from solver "
END = ", which may be wrong\n"


def pins():
    files = [Path(__file__), PLAN, p.INDEX]
    return {**p.pins(), **{e.localpath(k): sha(k) for k in files}}


def parse(args):
    model, k, policy = args
    _, m, seed, arm = v.parse(["spider", model, k, policy])
    return m, seed, arm


def replace(body, name):
    x, y, z = body.split(HEADER)
    assert y.startswith("A"+END) and z.startswith("B"+END) and name in NAMES
    return x+HEADER+name[0]+y[1:]+HEADER+name[1]+z[1:]


def prepare(env, tk, ids):
    keep, pop, old = v.prepare(env, tk)
    goals, schemas, offers = v.render(env, tk)
    chosen = [i for i in keep if i in set(ids)]
    assert chosen == ids and len(ids) == len(set(ids))
    panel = dict(original=pop, n=len(ids), retained=hx(chosen))
    displays = {}
    for order in ORDERS:
        x, y = offers["o37"], offers["qwen3"]
        ref = "A" if order == "oq" else "B"
        opp = "B" if order == "oq" else "A"
        messages = [v.dual({goals[i]["db"]: schemas[i]}, goals[i], x[i], y[i], ref, order == "oq")
                    for i in chosen]
        for name in NAMES:
            trial = [[left, dict(right, content=replace(right["content"], name))]
                     for left, right in messages]
            displays[order+name] = l.inputs(tk, trial)
        assert displays[order+"AB"] == [old[order+ref][i] for i in chosen]
        assert displays[order+"BA"] == [old[order+opp][i] for i in chosen]
        # Every label occupies one token at a stable slot, independent of its value.
        for i in range(len(chosen)):
            aa = displays[order+"AA"][i]
            def offset(candidate):
                assert len(candidate) == len(aa) <= u.MAX
                return tuple(x for x, (j, k) in enumerate(zip(candidate, aa, strict=True)) if j != k)
            one, = offset(displays[order+"BA"][i])
            two, = offset(displays[order+"AB"][i])
            assert one < two
            signatures = {one: {}, two: {}}
            for name in NAMES:
                seq = displays[order+name][i]
                positions = tuple(z for z, letter in zip((one, two), name, strict=True) if letter != "A")
                assert offset(seq) == positions
                for slot, label in zip((one, two), name, strict=True):
                    assert signatures[slot].setdefault(label, seq[slot]) == seq[slot]
            assert all(len(set(vals.values())) == 3 for vals in signatures.values())
    assert tuple(displays) == VIEWS
    return panel, displays


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    for env, d in p.check().items():
        pop, prompts = prepare(env, tk, d["selected"])
        print(env, pop["n"], len(prompts), max(max(map(len, x)) for x in prompts.values()), flush=True)
        del prompts
    print("Checked all label substitutions against both recorded orders.", model, hx(pins()), flush=True)


def deploy(node, r, tk, state, files, check):
    results, testsets, decoded = {}, {}, {}
    for env, data in p.check().items():
        ids = data["selected"]
        testsets[env], prompts = prepare(env, tk, ids)
        decoded[env] = {}
        for view in VIEWS:
            key = env+"_"+view
            texts, metrics = a.generate(node, key, tk, prompts[view], r)
            if not check:
                assert adapter_digest(r) == state["after"]
            full = [None]*e.N[env]
            for j, answer in zip(ids, texts, strict=True):
                full[j] = answer
            decoded[env][view] = full
            results[key] = dict(metrics, all_outputs=hx(full))
            files.append(key+".jsonl.gz")
        del prompts
    return results, testsets, decoded


def run(args, job, check):
    model, seed, role = parse(args)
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
    results, testsets, decoded = deploy(node, r, tk, state, files, check)
    assert pins() == lock
    info = dict(job=job, args=args, state=state, device=meta["device"], pins=lock, population=testsets,
                budget=budget, training=ds, metrics=results, digests={k: sha(node/k) for k in files})
    if check:
        assert info == prev and os.environ["SLURM_JOB_ID"] != job
        with frozen():
            grades = {env: e.grade(env, seq) for env, seq in decoded.items()}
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
    assert set(grades) == set(e.N) and set(info["metrics"]) == {k+"_"+h for k in e.N for h in VIEWS}
    for env in e.N:
        ids = [g["id"] for g in e.public(env)["goals"]]
        assert set(grades[env]) == set(VIEWS)
        assert all([t["id"] for t in series] == ids for series in grades[env].values())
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
