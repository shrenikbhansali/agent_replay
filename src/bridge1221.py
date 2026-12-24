"""Compare advice uptake with one or two visible programs and sparse or dense role changes."""
import os
from pathlib import Path
import sqlite3
import sys

import choose1217 as v
from choose1217 import a, l, e, u, ROOT, f, frozen, adapter_digest, confirm, sha, load, freeze, hx

OUT = ROOT/"results/program/1221"
PLAN = ROOT/"notes/1221_pre.md"
VIEWS = v.VIEWS[4:]
DESIGNS = ("one48", "two48", "one595", "two595")
TAGS = v.TAGS
MISSING = "[no complete query]"


def pins():
    extra = [Path(__file__), PLAN, v.PLAN, Path(v.__file__)]
    return {**v.pins(), **{e.localpath(k): sha(k) for k in extra}}


def parse(args):
    model, k, design, role = args
    assert model in v.MODELS and k in ("1", "2", "3") and design in DESIGNS[:-1] and role in TAGS
    return model, 119300+int(k), design, role


def training(tk, resources, seed, design, role):
    ids, selector, ranks, _ = f.w.condition(resources, seed)
    catalog, pool, _, advice, _ = resources
    dose, visible = int(design[3:]), (1 if design.startswith("one") else 2)
    assert len(ids) == 768 and len(ranks) == 595 and dose in (48, 595)
    entries, active, copied, displayed = [], [], [0, 0], []
    for key in ids:
        xy = [advice[f.w.MODELS[selector[key]^j]][key] for j in range(2)]
        assert all(x and x != MISSING for x in xy)
        assert (xy[0] != xy[1]) == (key in ranks)
        use = ranks.get(key, 9999) < dose
        if use:
            active.append(key)
        for t, tag in enumerate(TAGS):
            swap = (tag != role) and use
            for j in range(2):
                text = xy[j] if j < visible else MISSING
                target = xy[j ^ int(swap)]
                assert (text == target) == (j < visible and not swap)
                copied[t] += int(text == target)
                displayed.append((text, target == text))
                entries.append((tag+str(j)+"/"+key, f.prompt(catalog, pool[key], text, tag), target, 1.))
    assert len(active) == dose and sum(copied) == (1536-dose)*visible
    assert copied[TAGS.index(role)] == 768*visible
    rows = l.tokenize(tk, [entries[j:j+8] for j in range(0, len(entries), 8)])
    inputs, targets, margins, rest = [], [], [], []
    selected = set(active)
    for n, step in enumerate(rows):
        for j in range(2):
            key = ids[2*n+j]
            z = step[4*j:4*j+4]
            assert [x[0] for x in z] == [t+str(i)+"/"+key for t in TAGS for i in (0, 1)]
            assert z[0][1] != z[2][1] and z[1][1] != z[3][1]
            assert (z[0][1] != z[1][1]) == (key in ranks or visible == 1)
            x = [x0[2] for x0 in z]
            assert all(a0[-1] == tk.eos_token_id for a0 in x)
            assert sorted(x[:2]) == sorted(x[2:])
            if key in selected:
                assert x[0] == x[3] and x[1] == x[2] and x[0] != x[1]
            else:
                assert x[0] == x[2] and x[1] == x[3]
                rest.append(z)
            inputs.append((key, [a0[1] for a0 in z]))
            targets.append((key, sorted(x)))
            margins.append((key, sorted(x[:2]), sorted(x[2:]), sorted(x[::2]), sorted(x[1::2])))
    stats = l.summarize(rows)
    assert stats["n"] == stats["mass"] == 3072 and stats["steps"] == 384
    if design == "two595":
        official, verified = f.dataset(tk, resources, seed, role)
        assert rows == official and hx(rows) == verified["history"]
    fixed = dict(stats=stats, inputs=hx(inputs), targets=hx(targets), order=hx(ids), margins=hx(margins),
                 untouched=hx(rest), active=hx(active), total=sum(copied), dose=dose, visible=visible)
    return rows, dict(fixed=fixed, copies=copied, history=hx(rows), matches=hx(displayed))


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    data = e.amended.resources()
    fixed = {}
    for design in DESIGNS:
        for role in TAGS:
            _, tr = training(tk, data, 119301, design, role)
            info = tr["fixed"]
            assert fixed.setdefault(design, info) == info
            for k in ("order", "targets"):
                assert fixed.setdefault(k, info[k]) == info[k]
            assert fixed.setdefault(("inputs", info["visible"]), info["inputs"]) == info["inputs"]
            print(design, role, tr["copies"], tr["history"], flush=True)
    for env in e.N:
        keep, _, _ = v.prepare(env, tk)
        print(env, len(keep), flush=True)
    print("Matched published anchor, both visibility levels and all paired margins.", model, flush=True)


def deploy(node, r, tk, state, files, check):
    results, testsets, decoded = {}, {}, {}
    for env, n in e.N.items():
        keep, pop, prompts = v.prepare(env, tk)
        testsets[env] = pop
        decoded[env] = {}
        for view in VIEWS:
            key = env+"_"+view
            texts, metrics = a.generate(node, key, tk, [prompts[view][i] for i in keep], r)
            if not check:
                assert adapter_digest(r) == state["after"]
            full = [None]*n
            for j, answer in zip(keep, texts, strict=True):
                full[j] = answer
            decoded[env][view] = full
            results[key] = dict(metrics, all_outputs=hx(full))
            files.append(key+".jsonl.gz")
        del prompts
    return results, testsets, decoded


def run(args, job, check):
    model, seed, design, role = parse(args)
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
    files = ["environment.json", "bill.json"]
    xs, ds = training(tk, e.amended.resources(), seed, design, role)
    if check:
        assert prev["training"] == ds
        bill = load(node/"bill.json")
    else:
        print("training", args, ds, flush=True)
        bill = l.train(r, xs)
        state["after"] = adapter_digest(r)
        freeze(node/"bill.json", bill)
    assert state["before"] != state["after"]
    l.checkbill(bill, xs)
    assert bill['lr'] == .0001
    del xs
    print("weights", args, state["after"], flush=True)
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
    model, seed, _, _ = parse(task["args"])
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
