"""Give the same advice and same successful commands under two arbitrary names."""
import contextlib
import os
from pathlib import Path
import sqlite3
import sys

import pair1207 as p
from bxproof import ROOT, load, freeze, sha
from pair1207 import probe, w, l, hx
from same1198 import a, b, adapter_digest

PLAN = ROOT / "notes/1216_pre.md"
OUT = ROOT / "results/program/1216"
TAGS = ("A", "B")
ARMS = (*TAGS, "balanced")
ANCHOR = {"alf": "\nTask: ", "shop": "\n\nActions left "}


def parse(args):
    env, model, index, policy = args
    assert policy in ARMS
    seed = p.parse([env, model, index, "o37", "A", "factual"])[2]
    return env, model, seed, policy


def pins(env, model):
    return {**p.pins(env, model, "o37"), **{str(f.relative_to(ROOT)): sha(f) for f in (PLAN, Path(__file__))}}


@contextlib.contextmanager
def labeled(env, tag):
    """Add a single source field, at a fixed delimiter even when no offer is present."""
    assert tag in TAGS
    render = l.chat
    anchor = ANCHOR[env]
    field = "\nAdvice source: " + tag + "."
    def chat(tk, messages):
        assert [x["role"] for x in messages] == ["system", "user"]
        old = messages[1]["content"]
        assert old.count(anchor) == 1 and "Advice source:" not in old
        new = old.replace(anchor, field+anchor)
        assert new.replace(field, "") == old
        return render(tk, [messages[0], dict(messages[1], content=new)])
    l.chat = chat
    try:
        yield
    finally:
        l.chat = render


def collect(tk, env, model, seed):
    k = str(seed - p.SEED[env])
    eligible, both, info = p.f.choose(env, "o37", "A", "cue", seed, "swap")
    states = {name: both["cue"][name]["state"] for name in eligible}
    ids = sorted(set(states.values()), key=lambda name: hx([1216, seed, name]))
    assert (len(states), len(ids)) == {"alf": (53, 48), "shop": (56, 56)}[env]
    halves = {v: i % 2 for i, v in enumerate(ids)}
    first = {}
    for tag in TAGS:
        with labeled(env, tag):
            rows, summary = p.pack(tk, [env, model, k, "o37", "A", "factual"])
        first[tag] = p.flat(rows)
        assert summary["exchanges"] == 0 and summary["fixed"]["eligible"] == len(eligible)
    data = []
    assert len(first["A"]) == len(first["B"])
    for i in range(0, len(first["A"]), 2):
        left, right = (first[tag][i:i+2] for tag in TAGS)
        assert len(left) == len(right) == 2
        k = left[0][0][2:]
        for j, (x, y) in enumerate(zip(left, right, strict=True)):
            assert x[0] == y[0] == ("A/", "I/")[j]+k
            assert x[2:] == y[2:] and x[3] == 1 and x[1] != y[1]
            text_a, text_b = (l.c.decoded(tk, q[1]) for q in (x, y))
            assert text_a.count("Advice source: A.") == 1
            assert text_a.replace("Advice source: A.", "Advice source: B.") == text_b
        if k in eligible:
            assert left[0][2] != left[1][2]
            assert both["cue"][k]["agreement"] and not both["none"][k]["agreement"]
        data.append((k, halves[states[k]] if k in states else None, left, right))
    assert len({k for k, *_ in data}) == len(data) and eligible <= {k for k, *_ in data}
    return data, states


def assign(data, states, policy):
    flat, chosen, rest, targets, active = [], [], [], [], []
    for k, half, left, right in data:
        role = TAGS.index(policy) if policy in TAGS else half
        labels = []
        for i, pair in enumerate((left, right)):
            flip = half is not None and role != i
            if flip:
                chosen.append((k, TAGS[i]))
            local = []
            for j, (key, x, _, mass) in enumerate(pair):
                y = pair[j ^ int(flip)][2]
                flat.append((TAGS[i]+"/"+key, x, y, mass))
                local.append(y)
            assert sorted(local) == sorted(v[2] for v in left)
            labels.append(local)
        if half is None:
            assert labels[0] == labels[1]
            rest.extend(flat[-4:])
        else:
            assert labels[0] == labels[1][::-1]
            assert labels[0][0] != labels[0][1]
            by_display = [sorted([labels[0][j], labels[1][j]]) for j in range(2)]
            assert by_display[0] == by_display[1] == sorted(labels[0])
            active.append((k, by_display))
        targets.append((k, [sorted(row) for row in labels]))
    assert len(chosen) == len(states) == len(active)
    rows = [flat[i:i+8] for i in range(0, len(flat), 8)]
    assert all(len(row) == 8 for row in rows)
    stats = l.summarize(rows)
    assert stats["n"] == stats["mass"] == 4*len(data)
    fixed = dict(stats=stats, targets=hx(targets), display=hx(active), rest=hx(rest),
                 prompts=hx([[(name, x) for name, x, _, _ in step] for step in rows]),
                 decisions=len(set(states.values())), presentations=len(states), followed=len(active))
    revised = {tag: [k for k, t in chosen if t == tag] for tag in TAGS}
    return rows, dict(fixed=fixed, history=hx(rows), assignment=hx(chosen), policy=policy,
                      swapped=[len(revised[t]) for t in TAGS],
                      distinct=[len({states[k] for k in revised[t]}) for t in TAGS])


def test(env, model):
    w.configure(env, model)
    tk = l.c.get_tokenizer(model)
    data, ids = collect(tk, env, model, p.SEED[env]+1)
    fixed, results = {}, set()
    for policy in ARMS:
        rows, t = assign(data, ids, policy)
        assert fixed.setdefault("invariant", t["fixed"]) == t["fixed"]
        assert sum(t["distinct"]) == t["fixed"]["decisions"]
        assert max(len(x)+len(y) for step in rows for _, x, y, _ in step) <= 4096
        results.add(t["history"])
        print(env, model, policy, t["swapped"], t["distinct"], t["fixed"]["stats"], flush=True)
    assert len(results) == 3
    for tag in TAGS:
        with labeled(env, tag):
            population = probe.e.payload(env)
            for view in probe.VIEWS:
                seq, targets, cap = probe.prompts(env, tk, population, view)
                assert len(seq) == len(population) and max(map(len, seq))+cap <= 4096
                assert all(f"Advice source: {tag}." in l.c.decoded(tk, x) for x in seq)
    print("Verified pairwise constraints and probes", env, model, hx(pins(env, model)), flush=True)


def score(node, env, tk, r, state):
    if env == "alf":
        games, _ = a.u.panels()
        metric = a.u.deploy(node, "cue", games, "cue", r, tk)
        filename = "cue.jsonl"
    else:
        goals = b.target()
        with b.w.shop() as client:
            metric = b.b.evaluate(node, client, goals, "cue", r, tk)
        assert client.summary["n"] == len(goals)
        assert client.summary.get("settled", 0) == metric["checkout"]
        assert client.summary["actions"] == metric["actions"]
        filename = "cue.jsonl.gz"
    if r is not None:
        assert adapter_digest(r) == state
    return metric, filename


def run(args, job, check):
    env, model, seed, policy = parse(args)
    if not check:
        w.r97.setup("strict")
    w.configure(env, model)
    node = OUT / job
    lock = pins(env, model)
    budget = probe.h.budget(env, model)
    r, tk, state = w.init(node, model, seed, budget, check)
    meta = load(node / "environment.json")
    assert (meta["model"], meta["seed"]) == (model, seed)
    assert "H200" in meta["device"] and meta["base"] == load(ROOT / "env" / (model+".json"))
    data, ids = collect(tk, env, model, seed)
    rows, training = assign(data, ids, policy)
    print("tagged", args, training, flush=True)
    w.learn(r, node, rows, state)
    print("trained", state["after"], flush=True)
    files = ["environment.json", "bill.json"]
    results, tests = {}, {}
    for tag in TAGS:
        path = node / tag
        if not check:
            path.mkdir()
        with labeled(env, tag):
            tests[tag], probes = probe.evaluate(path, env, tk, r, state["after"])
            results[tag], trace = score(path, env, tk, r, state["after"])
        files.extend(tag+"/"+v for v in [*probes, trace])
    assert pins(env, model) == lock
    record = dict(job=job, args=args, training=training, pins=lock, state=state, budget=budget,
                  device=meta["device"], metrics=results, probe=tests, digests={q: sha(node/q) for q in files})
    if check:
        assert record == load(node / "complete.json") and job != os.environ["SLURM_JOB_ID"]
        freeze(node / "checked.json", dict(record, verifier=os.environ["SLURM_JOB_ID"],
                                            receipt=sha(node / "complete.json")))
    else:
        freeze(node / "complete.json", record)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(*sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
