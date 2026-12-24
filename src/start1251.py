"""Donate one existing first token. Only the continuer and first token can vary."""
import gzip
import json
import os
from pathlib import Path
import sys
import time

import withdraw1240 as w
from withdraw1240 import a, arithmetic as ar, l, e, hx, ROOT, g, load, sha
from bxproof import tasks

OUT = ROOT/"results/program/1251"
PLAN = ROOT/"notes/1251_pre.md"
BASE = g.OUT/"first.json"
VIEWS = ("own", "other", "shift")


def parse(args):
    model, sn, role, tag = args
    assert model in ar.MODELS and role in ("equal", "base") and sn in ("1", "2", "3")
    assert tag.startswith("bx") and tag[2:].isdigit()
    return g.parse((model, sn if role == "equal" else "1", role))


def parents(args):
    model, sn, role, tag = args
    wanted = [model, sn, "math", "equal"]
    entry, = [r for r in tasks([tag], "withdraw1240") if r["args"] == wanted]
    proof, info, _ = w.engine("math", model).verified(entry)
    before, = [q for q in load(BASE)["runs"].values() if q["args"] == [model, "1", "base"]]
    solver = w.solver("math", model)
    assert solver["model"] == model and before["model"] == model
    original = ar.OUT/solver["job"]
    trained = w.OUT/entry["job"]
    assert sha(original/"checked.json") == solver["check"]
    assert sha(trained/"checked.json") == info["check"]
    src = {"base": (original, load(original/"checked.json")), "equal": (trained, proof)}
    meta = before if role == "base" else info
    return src, meta


def pins(args):
    src, _ = parents(args)
    files = [Path(__file__), PLAN, ar.VERIFIED, BASE, Path(w.__file__), ROOT/"jobs"/(args[-1]+".json")]
    return {**g.pins(), **{e.localpath(f): sha(f) for f in files},
            **{"donor_"+k: sha(p/"checked.json") for k, (p, _) in src.items()}}


def rotation(ds, questions):
    order = sorted(range(len(questions)), key=lambda i: hx([1251, ds, questions[i]["id"]]))
    out = [None]*len(order)
    for i, j in zip(order, order[1:]+order[:1], strict=True):
        assert i != j
        out[i] = j
    assert sorted(out) == list(range(len(out)))
    return out


def enroll(tk, args, sources, ds):
    model, _, role, _ = args
    rows = ar.m.resources()[1][ds]
    use, pop, inputs = w.enroll(model, ds, tk)
    assert use == list(range(len(rows))) and len(rows) == pop["n"]
    key = ds+"_none"
    prompts = inputs["none"]
    initial = {}
    for donor, (path, stamp) in sources.items():
        original = path/(key+".jsonl.gz")
        assert sha(original) == stamp["digests"][original.name]
        assert hx(prompts) == stamp["metrics"][key]["prompts"]
        ids = a.read(original)
        texts = ar.decode(tk, ids)
        assert len(ids) == len(rows) and hx(texts) == stamp["metrics"][key]["responses"]
        initial[donor] = ids
    starts = {m: [y[0] for y in v] for m, v in initial.items()}
    next_id = rotation(ds, rows)
    donor = "base" if role == "equal" else "equal"
    prefixes = dict(own=starts[role], other=starts[donor], shift=[starts[donor][i] for i in next_id])
    assert sorted(prefixes["other"]) == sorted(prefixes["shift"])
    pop.update(original=hx(prompts), tasks=hx(rows), first=hx(starts), order=hx(next_id),
               donor={k: t["job"] for k, (_, t) in sources.items()}, seed=119300+int(args[1]))
    return prompts, prefixes, pop, initial


def stream(node, name, tk, prompts, tokens, memo, reader):
    """Deduplicate equal starts by question across views. Reassemble the entire output."""
    file = node/(name+".jsonl.gz")
    n = len(prompts)
    eos = tk.eos_token_id
    missing = [i for i, token in enumerate(tokens) if token != eos and token not in memo[i]]
    batches = [prompts[i]+[tokens[i]] for i in missing]
    if reader is None:
        full = a.read(file)
        assert len(full) == n
    else:
        then = time.monotonic()
        full = [None]*n
        for j in range(0, len(missing), 256):
            ys = l.c.greedy(reader, batches[j:j+256], bs=56, cap=ar.CAP-1, budget=24576)
            for i, suffix in zip(missing[j:j+256], ys, strict=True):
                full[i] = [tokens[i]]+suffix
            print(name, min(j+256, len(missing)), len(missing), round(time.monotonic()-then, 1), flush=True)
    for i, t in enumerate(tokens):
        if t == eos:
            memo[i][t] = [eos]
        if t in memo[i] and reader is not None:
            assert full[i] is None
            full[i] = memo[i][t]
        assert full[i] and full[i][0] == t and memo[i].setdefault(t, full[i]) == full[i]
    messages = ar.decode(tk, full)
    if reader is not None:
        with gzip.open(file, "xt", compresslevel=3) as f:
            for y in full:
                print(json.dumps(y, separators=(",", ":")), file=f)
    stat = dict(n=n, prompts=hx(prompts), token=hx(tokens), decoded=len(missing), generated_inputs=hx(batches),
                responses=hx(messages), end=sum(t == eos for t in tokens),
                generated=sum(len(full[i])-1 for i in missing), output=sum(map(len, full)))
    return full, messages, stat, file.name


def deploy(args, node, tk, reader, state, check, files):
    sources, ref = parents(args)
    assert state == ref["weights"] if args[2] == "base" else state == sources["equal"][1]["state"]
    if args[2] == "equal":
        assert sha(node/"bill.json") == sources["equal"][1]["digests"]["bill.json"]
    panels, metrics, grades = {}, {}, {}
    for ds in ar.CORPORA:
        prompts, prefixes, pop, _ = enroll(tk, args, sources, ds)
        panels[ds] = pop
        memo = [{} for _ in prompts]
        if check:
            grades[ds] = {}
        for name, seq in prefixes.items():
            key = ds+"_"+name
            ids, texts, stats, filename = stream(node, key, tk, prompts, seq, memo, reader)
            metrics[key] = stats
            files.append(filename)
            if check:
                replies = [(z, l.stopped(tk, y), len(y)) for z, y in zip(texts, ids, strict=True)]
                grades[ds][name] = g.math_grades(ds, range(len(ids)), replies)
            else:
                assert state["after"] == g.adapter_digest(reader)
    return panels, metrics, {}, grades


def engine(args):
    obj = w.isolated("math", "donation")
    obj.OUT, obj.parse, obj.ORDERS = OUT, parse, VIEWS
    obj.pins = lambda: pins(args)
    obj.deploy = lambda *rest: deploy(args, *rest)
    return obj


def test(args):
    model, seed, role = parse(args)
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    src, ref = parents(args)
    assert seed == ref["seed"]
    plan = engine(args)
    _, history = plan.training(tk, g.c.resources(), seed, role)
    assert history == ref["inputs"]
    for ds in ar.CORPORA:
        prompts, prefs, pop, initial = enroll(tk, args, src, ds)
        assert len(prompts) == pop["eligible"] and tuple(prefs) == VIEWS
        assert all(x[0] == t for x, t in zip(initial[role], prefs["own"], strict=True))
        assert all(len(p)+ar.CAP <= 4096 for p in prompts)
        print("verified anchors", args, ds, len(prompts), pop["first"], flush=True)
    print("matched first-token history and training", hx(plan.pins()))


if __name__ == "__main__":
    os.umask(0o077)
    mode = sys.argv[1]
    if mode == "test":
        model, tag, sn = sys.argv[2:]
        for policy in ("base", "equal"):
            test([model, sn, policy, tag])
    else:
        assert mode in ("run", "check")
        checking = mode == "check"
        args = sys.argv[3 if checking else 2:]
        engine(args).run(args, sys.argv[2] if checking else os.environ["SLURM_JOB_ID"], checking)
