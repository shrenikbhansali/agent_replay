"""Identical arithmetic across advice assignments. Model outputs and solutions stay private."""
import gzip
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import draft1193 as a
import math1215 as m
import repro1197 as strict
from bxproof import ROOT, confirm, freeze, load, sha, tasks
from draft1193 import adapter_digest, l
from math1215 import CAP, CORPORA, INDEX, MODELS, OUT, hx

VIEWS = ("none", *MODELS, "correct", "shift")
BANK = OUT / "drafts.json"
VERIFIED = OUT / "drafts_checked.json"
TEXTS = OUT / "advice.json.gz"
MODES = ("draft", "base", "both", "none", "one")


def parse(args):
    env, model, k, mode, dose = args
    assert model in (*MODELS, "phi14") and k in ("1", "2", "3") and mode in MODES
    assert (env == "joint" and model in MODELS) if mode == "draft" else env in CORPORA
    assert dose in ("0", "192", "384", "768")
    if mode in ("base", "draft"):
        assert k == "1" and dose == "0"
    if mode == "none":
        assert dose in ("0", "768")
    return env, model, 121500 + int(k), mode, int(dose)


def pins(model, draft=False):
    refs = [Path(__file__), Path(strict.__file__), Path(a.__file__), Path(l.__file__), INDEX,
            ROOT / "src/cx937.py", ROOT / "src/lmcore.py", ROOT / "src/successor1168.py",
            ROOT / "env" / (model + ".json")]
    if model == "qwen3":
        refs.append(ROOT / "src/qwen_panel.py")
    if not draft:
        refs.extend((BANK, VERIFIED))
    return {**m.sources(), **{str(k.relative_to(ROOT)): sha(k) for k in refs}}


def training(tk, lessons, seed, mode, dose):
    if mode in ("base", "draft"):
        return [], None
    order = sorted(lessons, key=lambda x: hx([1215, seed, "order", x["id"]]))
    keys = [x["id"] for x in order]
    selected = set(sorted(keys, key=lambda k: hx([1215, seed, "flip", k]))[:dose])
    assert len(selected) == dose and len(keys) == len(set(keys)) == 768
    records, keep, finals = [], [], []
    for x in order:
        key = x["id"]
        variants = [x["solution"], x["socratic"]]
        if int(hx([1215, seed, "first", key]), 16) % 2:
            variants.reverse()
        for j, text in enumerate(variants):
            target = variants[j ^ int(key in selected)]
            show = mode == "both" or (mode == "one" and j == 0)
            question = m.prompt(x["question"], text if show else None)
            assert text.rsplit("#### ", 1)[1] == target.rsplit("#### ", 1)[1]
            assert m.score_number(text, True) == m.score_number(target, True) == x["gold"]
            finals.append((key, target.rsplit("#### ", 1)[1]))
            keep.append(int(show and text == target))
            records.append((f"{j}/{key}", question, target, 1.))
    steps = l.tokenize(tk, [records[i:i+8] for i in range(0, len(records), 8)])
    stats = l.summarize(steps)
    assert stats["steps"] == 192 and stats["mass"] == stats["n"] == 1536
    prompts, labels = [], []
    for i, step in enumerate(steps):
        prompts.append([(key, x) for key, x, y, mass in step])
        pairs = []
        for j in range(4):
            (u, x, y, g), (v, z, t, h) = step[2*j:2*j+2]
            key = keys[4*i+j]
            assert u == f"0/{key}" and v == f"1/{key}" and g == h == 1
            assert y != t and (x == z) == (mode == "none")
            assert y[-1] == t[-1] == tk.eos_token_id
            # Both target suffixes are legal on either input, including at token boundaries.
            for prefix in (x, z):
                for delta, suffix in enumerate((y, t)):
                    assert l.c.decoded(tk, prefix + suffix[:-1]).endswith(records[8*i+2*j+delta][2])
            pairs.append((key, sorted((y, t))))
        labels.append(pairs)
    assert sum(keep) == {"both": 2, "one": 1, "none": 0}[mode]*(768-dose)
    fixed = dict(order=hx(keys), targets=hx(labels), final_numbers=hx(finals),
                 steps=stats["steps"], n=stats["n"], supervised=stats["out"])
    return steps, dict(fixed=fixed, prompts=hx(prompts), stats=stats, copied=sum(keep),
                       assignment=hx(sorted(selected)), history=hx(steps), dose=dose, mode=mode)


def offers():
    card = load(BANK)
    proof = load(VERIFIED)
    assert proof.pop("receipt") == sha(BANK) and proof.pop("job") != card.pop("job")
    assert proof == card and card["data"] == sha(TEXTS) and card["index"] == sha(INDEX)
    with gzip.open(TEXTS, "rt") as stream:
        texts = json.load(stream)
    assert hx(texts) == card["signature"]
    return texts


def messages(rows, view, advice=None):
    if view == "none":
        drafts = [None] * len(rows)
    elif view in MODELS:
        drafts = advice[view]
        assert all(type(x) is str for x in drafts)
    elif view == "correct":
        drafts = [x["solution"] for x in rows]
    else:
        assert view == "shift"
        drafts = [m.foil(x) for x in rows]
    return [m.prompt(r["question"], x) for r, x in zip(rows, drafts, strict=True)], drafts


def decode(tk, ys):
    size = len(tk)
    outputs = []
    for y in ys:
        assert 0 < len(y) <= CAP and all(type(k) is int and 0 <= k < size for k in y)
        assert tk.eos_token_id not in y[:-1]
        ended = y[-1] == tk.eos_token_id
        assert ended or len(y) == CAP
        outputs.append(l.c.decoded(tk, y[:-1] if ended else y))
    return outputs


def generate(node, name, tk, seqs, r):
    path = node / (name + ".jsonl.gz")
    assert min(map(len, seqs)) and max(map(len, seqs))+CAP <= 4096
    if r is None:
        outputs = a.read(path)
    else:
        start = time.monotonic()
        outputs = []
        with gzip.open(path, "xt", compresslevel=3) as stream:
            for i in range(0, len(seqs), 256):
                batch = l.c.greedy(r, seqs[i:i+256], bs=56, cap=CAP, budget=24576)
                for y in batch:
                    print(json.dumps(y, separators=(",", ":")), file=stream)
                outputs.extend(batch)
                stream.flush()
                print(name, len(outputs), sum(map(len, outputs)), round(time.monotonic()-start, 1), flush=True)
    assert len(outputs) == len(seqs)
    texts = decode(tk, outputs)
    stat = dict(n=len(seqs), prompts=hx(seqs), responses=hx(texts), inp=sum(map(len, seqs)),
                out=sum(map(len, outputs)), truncated=sum(not l.stopped(tk, y) for y in outputs),
                max_prompt=max(map(len, seqs)), max_output=max(map(len, outputs)))
    return outputs, texts, stat, path.name


def test(model):
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    lessons, tasks = m.resources()
    known = {}
    for mode in ("both", "one", "none"):
        for dose in (0, 384 if mode != "none" else 768):
            items, ds = training(tk, lessons, 121501, mode, dose)
            assert known.setdefault("fixed", ds["fixed"]) == ds["fixed"]
            for k in ("prompts", "stats"):
                assert known.setdefault((mode, k), ds[k]) == ds[k]
            print(model, mode, dose, ds["copied"], ds["stats"], flush=True)
    for env, rows in tasks.items():
        for view in ("none", "correct", "shift"):
            msgs, _ = messages(rows, view)
            xs = l.inputs(tk, msgs)
            assert len(xs) == m.N[env] and max(map(len, xs))+CAP <= 4096
            print(env, view, len(xs), max(map(len, xs)), flush=True)
    print("Token and numeric controls passed.", model, hx(pins(model, True)), flush=True)


def run(args, job, check):
    env, model, seed, mode, dose = parse(args)
    draft = mode == "draft"
    if not check:
        strict.setup("strict")
    a.setup(model)
    node = OUT / job
    lock = pins(model, draft)
    lessons, populations = m.resources()
    bank = None if draft else offers()
    budget = {"o37": 5120, "qwen3": 4096, "phi14": 3072}[model]
    if check:
        prev = load(node / "complete.json")
        assert prev["args"] == args and prev["job"] == job and prev["pins"] == lock
        assert all(sha(node / f) == v for f, v in prev["digests"].items())
        r = None
        tk = l.c.get_tokenizer(model)
        state = prev["state"]
    else:
        node.mkdir(parents=True)
        r = l.init(model, seed, node)
        r.budget = budget
        tk = r.tok
        state = dict(before=adapter_digest(r))
    files = ["environment.json"]
    meta = load(node / files[0])
    assert (meta["model"], meta["seed"]) == (model, seed) and "H200" in meta["device"]
    assert meta["base"] == load(ROOT / "env" / (model + ".json"))
    xs, ds = training(tk, lessons, seed, mode, dose)
    if check:
        assert prev["training"] == ds
    if xs:
        print("practice", args, ds, flush=True)
        if check:
            bill = load(node / "bill.json")
        else:
            bill = l.train(r, xs)
            state["after"] = adapter_digest(r)
            freeze(node / "bill.json", bill)
        assert state["before"] != state["after"] and bill["lr"] == .0001
        l.checkbill(bill, xs)
        files.append("bill.json")
    else:
        if not check:
            state["after"] = adapter_digest(r)
        assert state["before"] == state["after"]
    print("verified model", model, state["after"], flush=True)
    metrics, grades = {}, {}
    for dataset in CORPORA if draft else (env,):
        rows = populations[dataset]
        for v in ("none",) if draft else VIEWS:
            messages_in, adv = messages(rows, v, None if draft else bank[dataset])
            seqs = l.inputs(tk, messages_in)
            name = dataset + "_" + v
            ys, texts, metrics[name], path = generate(node, name, tk, seqs, r)
            files.append(path)
            if check:
                grades[name] = [m.metrics(z, not l.stopped(tk, y), len(y), row["gold"], offer)
                                for z, y, row, offer in zip(texts, ys, rows, adv, strict=True)]
            else:
                assert state["after"] == adapter_digest(r)
    assert lock == pins(model, draft)
    record = dict(job=job, args=args, pins=lock, training=ds, state=state, device=meta["device"],
                  metrics=metrics, budget=budget, digests={f: sha(node/f) for f in files})
    if check:
        verifier = os.environ["SLURM_JOB_ID"]
        assert job != verifier and record == prev
        freeze(node / "grades.json", grades)
        freeze(node / "validation.json", dict(job=verifier, source=sha(node / "complete.json"),
                                               grades=sha(node / "grades.json"), columns=m.COLUMNS))
        freeze(node / "checked.json", dict(record, receipt=sha(node / "complete.json"), verifier=verifier))
    else:
        freeze(node / "complete.json", record)


def validated(task):
    info, meta = confirm(OUT, task)
    node = OUT / meta["job"]
    link = load(node / "validation.json")
    assert link["job"] == meta["verifier"] and link["source"] == info["receipt"]
    assert link["grades"] == sha(node / "grades.json") and tuple(link["columns"]) == m.COLUMNS
    env, model, seed, mode, _ = parse(task["args"])
    assert info["args"] == task["args"] and (meta["seed"], meta["model"]) == (seed, model)
    assert meta["device"] == info["device"] and info["pins"] == pins(model, mode == "draft")
    return info, meta, load(node / "grades.json")


def bank(tags):
    _, tests, _ = m.population()
    records = {}
    drafts = {key: {} for key in CORPORA}
    for task in tasks(tags, "arith1215"):
        src, meta, grades = validated(task)
        env, model, _, mode, _ = parse(task["args"])
        assert (env, mode) == ("joint", "draft") and model not in records
        node = OUT / meta["job"]
        # Decoding token IDs does not use a model or its chat formatting.
        tk = l.c.get_tokenizer(model)
        for d in CORPORA:
            name = d + "_none"
            ys = a.read(node / (name + ".jsonl.gz"))
            texts = decode(tk, ys)
            assert len(ys) == len(tests[d]) and hx(texts) == src["metrics"][name]["responses"]
            counts = [m.metrics(z, not l.stopped(tk, y), len(y), r["gold"])
                      for z, y, r in zip(texts, ys, tests[d], strict=True)]
            assert counts == grades[name]
            drafts[d][model] = [x.strip() if l.stopped(tk, y) else "" for x, y in zip(texts, ys, strict=True)]
            print("bank", model, d, sum(a[0] for a in counts), sum(a[3] for a in counts), flush=True)
        records[model] = dict(meta, grades=grades, state=src["state"], validation=sha(node/"validation.json"))
    assert set(records) == set(MODELS)
    if TEXTS.exists():
        with gzip.open(TEXTS, "rt") as stream:
            assert json.load(stream) == drafts
    else:
        with gzip.open(TEXTS, "xt", compresslevel=3) as stream:
            json.dump(drafts, stream, separators=(",", ":"), ensure_ascii=False)
    record = dict(data=sha(TEXTS), signature=hx(drafts), runs=records, index=sha(INDEX),
                  columns=m.COLUMNS, worker=sha(Path(__file__)))
    job = os.environ["SLURM_JOB_ID"]
    if BANK.exists():
        prev = load(BANK)
        assert prev.pop("job") != job and prev == {**record, "columns": list(m.COLUMNS)}
        freeze(VERIFIED, dict(**record, job=job, receipt=sha(BANK)))
    else:
        freeze(BANK, dict(**record, job=job))


if __name__ == "__main__":
    os.umask(0o077)
    mode = sys.argv[1]
    if mode == "test":
        test(sys.argv[2])
    elif mode == "run":
        run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif mode == "check":
        run(sys.argv[3:], sys.argv[2], True)
    elif mode == "bank":
        bank(sys.argv[2:])
    else:
        raise ValueError(mode)
