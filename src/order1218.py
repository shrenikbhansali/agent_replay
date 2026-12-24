"""Replay one balanced set in four orders. Only presentation times of targets vary."""
import os
from pathlib import Path
import sqlite3
import sys

import cohort1218 as p
import choose1217 as v
from choose1217 import ROOT, e, u, a, f, l, sha, hx, load, freeze, adapter_digest, confirm, frozen
from cohort1218 import OUT

ORDERS = ("blockA", "blockB", "mixA", "mixB")
VIEWS = ("gemma412A", "gemma412B", "oqA", "oqB", "qoA", "qoB")
LR = .0001


def parse(args):
    model, k, order = args
    assert model in v.MODELS and k in ("1", "2", "3") and order in ORDERS
    return model, 119300+int(k), order


def pins():
    return {**p.pins(), e.localpath(p.INDEX): sha(p.INDEX), e.localpath(Path(__file__)): sha(Path(__file__))}


def basis(tk, seed):
    data = e.amended.resources()
    first, second = [f.dataset(tk, data, seed, tag) for tag in v.TAGS]
    for k in ("inputs", "stats", "fixed", "maxima"):
        assert first[1][k] == second[1][k]
    assert first[1]["by_label"] == second[1]["by_label"][::-1] == [1536, 346]
    return first[0], second[0], {k: first[1][k] for k in ("fixed", "inputs", "stats")}


def schedule(pair, order):
    """At the same position of both passes combine the two legal joint assignments."""
    a0, b0, info = pair
    assert order in ORDERS and len(a0) == len(b0) == 384
    orientation = int(order.endswith("B"))
    seq, how = [[], []], []
    copies = [[0]*2 for _ in range(2)]
    for a1, b1 in zip(a0, b0, strict=True):
        assert len(a1) == len(b1) == 8
        for part in seq:
            part.append([])
        for j in (0, 4):
            aa, bb = a1[j:j+4], b1[j:j+4]
            assert all((x[0], x[1], x[3]) == (y[0], y[1], y[3]) for x, y in zip(aa, bb, strict=True))
            active = aa[0][2] != aa[1][2]
            assert all((a2[2] != b2[2]) == active for a2, b2 in zip(aa, bb, strict=True))
            for subset in [(0, 1), (2, 3), (0, 2), (1, 3)]:
                assert sorted(aa[i][2] for i in subset) == sorted(bb[i][2] for i in subset)
            late = (orientation ^ (len(how) % 2 if order.startswith("mix") else 0)) if active else 0
            if active:
                how.append(late)
            for h, pick in enumerate((1-late, late)):
                seq[h][-1].extend((aa, bb)[pick])
                for g in range(2):
                    copies[h][g] += 2*int(not active or g == pick)
    assert len(how) == 595
    assert how.count(orientation) == (595 if order.startswith("block") else 298)
    assert [sum(x) for x in copies] == [1882, 1882] and copies[0] == copies[1][::-1]
    rows = seq[0] + seq[1]
    stats = l.summarize(rows)
    assert stats == {k: 2*z for k, z in info["stats"].items()}
    assert stats["n"] == 6144 and stats["mass"] == 6144 and stats["steps"] == 768
    # Compare the complete multiset per input slot over its two visits, including all tokens.
    def pooled(x, y):
        units = []
        for left, right in zip(x, y, strict=True):
            for (k, prompt, t, w), (k2, prompt2, t2, w2) in zip(left, right, strict=True):
                assert k == k2 and prompt == prompt2 and w == w2 == 1
                units.append((k, prompt, w, sorted((t, t2))))
        return hx(units)
    archive = pooled(*seq)
    assert archive == pooled(a0, b0)
    return rows, dict(archive=archive, basis=info, stats=stats, history=hx(rows), copies=copies,
                      late=hx(how), late_counts=[how.count(i) for i in range(2)],
                      changes=sum(x != y for x, y in zip(how, how[1:])))


def train(r, xs):
    # Record and verify every nominal step size. Never reset the optimizer between passes.
    core = l.ap.core
    previous = core.adjust
    sizes = []

    def constant(j, n, lr):
        assert j == len(sizes) and n == 768 and lr == LR
        sizes.append(lr)
        return lr

    try:
        core.adjust = constant
        bill = l.train(r, xs, lr=LR)
    finally:
        core.adjust = previous
    return dict(bill, sizes=sizes)


def checks(bill, rows):
    l.checkbill(bill, rows)
    assert bill["sizes"] == [LR]*768


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    pair = basis(tk, 119301)
    seen = set()
    matched = {}
    for order in ORDERS:
        _, ds = schedule(pair, order)
        for k in ("archive", "stats", "basis"):
            assert matched.setdefault(k, ds[k]) == ds[k]
        assert ds["history"] not in seen
        seen.add(ds["history"])
        assert ds["changes"] == (594 if order.startswith("mix") else 0)
        print(order, ds["copies"], ds["archive"], flush=True)
    index = p.check()
    for env in e.N:
        keep, pop, prompts = v.prepare(env, tk)
        eligible = set(keep).intersection(index[env]["selected"])
        assert len(eligible) > 100 and set(VIEWS).issubset(prompts)
        print(env, len(keep), pop["missing"], len(eligible), flush=True)
    print("Four orders share all records and all ordered inputs.", model, hx(pins()), flush=True)


def deploy(node, r, tk, state, files, check):
    index = p.check()
    results, testsets, decoded = {}, {}, {}
    for env, n in e.N.items():
        keep, pop, prompts = v.prepare(env, tk)
        condition = set(index[env]["selected"])
        selected = [i for i in keep if i in condition]
        testsets[env] = dict(pop, dual=len(selected), chosen=hx(selected))
        decoded[env] = {}
        for view in VIEWS:
            key = env+"_"+view
            ids = keep if view.startswith("gemma") else selected
            texts, metrics = a.generate(node, key, tk, [prompts[view][i] for i in ids], r)
            if not check:
                assert adapter_digest(r) == state["after"]
            full = [None]*n
            for j, answer in zip(ids, texts, strict=True):
                full[j] = answer
            decoded[env][view] = full
            results[key] = dict(metrics, ids=hx(ids), complete=hx(full))
            files.append(key+".jsonl.gz")
        del prompts
    return results, testsets, decoded


def run(args, job, check):
    model, seed, order = parse(args)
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
    xs, ds = schedule(basis(tk, seed), order)
    if check:
        assert prev["training"] == ds
        bill = load(node/"bill.json")
    else:
        print("training", args, ds, flush=True)
        bill = train(r, xs)
        state["after"] = adapter_digest(r)
        freeze(node/"bill.json", bill)
    assert state["before"] != state["after"]
    checks(bill, xs)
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
