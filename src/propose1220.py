"""Generate two real candidate solutions for each of 768 training questions and check them twice."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sqlite3
import sys

import arith1215 as u
from arith1215 import m, a, l, ROOT, hx, freeze, load, sha, tasks, confirm, adapter_digest, MODELS

OUT = ROOT/"results/program/1220"
PLAN = ROOT/"notes/1220_pre.md"
INDEX = OUT/"collection.json"
CHECK = OUT/"collection_checked.json"
PRIVATE = OUT/"practice.json.gz"


def pins():
    refs = [PLAN, Path(__file__), ROOT/"notes/1219_pre.md"]
    return {**u.pins("o37", True), **u.pins("qwen3", True), **{str(k.relative_to(ROOT)): sha(k) for k in refs}}


def parse(args):
    model, = args
    assert model in MODELS
    return model, 121501


def marks(tk, lessons, tokens, texts):
    return [m.metrics(text, not l.stopped(tk, z), len(z), x["gold"])
            for x, z, text in zip(lessons, tokens, texts, strict=True)]


def run(args, job, check):
    model, seed = parse(args)
    if not check:
        u.strict.setup("strict")
    a.setup(model)
    lock = pins()
    node = OUT/job
    if check:
        prev = load(node/"complete.json")
        assert prev["job"] == job and prev["args"] == args and prev["pins"] == lock
        assert all(sha(node/k) == value for k, value in prev["digests"].items())
        r, tk, weights = None, l.c.get_tokenizer(model), prev["state"]
    else:
        node.mkdir(parents=True)
        r = l.init(model, seed, node)
        tk = r.tok
        weights = adapter_digest(r)
    meta = load(node/"environment.json")
    assert meta["seed"] == seed and meta["model"] == model and "H200" in meta["device"]
    assert meta["base"] == load(ROOT/"env"/(model+".json"))
    lessons = m.resources()[0]
    prompts = l.inputs(tk, [m.prompt(row["question"]) for row in lessons])
    assert len(prompts) == 768 and max(map(len, prompts))+m.CAP <= 4096
    ys, texts, metrics, file = u.generate(node, "proposals", tk, prompts, r)
    digests = {k: sha(node/k) for k in ("environment.json", file)}
    info = dict(job=job, args=args, device=meta["device"], pins=lock, state=weights, training=None,
                goals=hx(lessons), metrics=metrics, digests=digests)
    assert pins() == lock
    if check:
        assert info == prev
        mark = marks(tk, lessons, ys, texts)
        verify = os.environ["SLURM_JOB_ID"]
        assert verify != job
        freeze(node/"grades.json", mark)
        freeze(node/"checked.json", dict(info, receipt=sha(node/"complete.json"), verifier=verify))
        freeze(node/"validation.json", dict(job=verify, check=sha(node/"checked.json"),
                                            grades=sha(node/"grades.json"), columns=m.COLUMNS))
    else:
        assert weights == adapter_digest(r)
        freeze(node/"complete.json", info)


def bank(tags):
    lessons = m.resources()[0]
    trials, drafts = {}, {}
    for t in tasks(tags, "propose1220"):
        model, seed = parse(t["args"])
        assert model not in trials
        node = OUT/t["job"]
        info, meta = confirm(OUT, t)
        proof = load(node/"validation.json")
        assert meta["model"] == model and meta["seed"] == seed and meta["gpu"] == "h200"
        assert proof["check"] == meta["check"] and proof["job"] == meta["verifier"]
        assert proof["grades"] == sha(node/"grades.json") and tuple(proof["columns"]) == m.COLUMNS
        assert info["args"] == [model] and info["pins"] == pins() and info["goals"] == hx(lessons)
        tk = l.c.get_tokenizer(model)
        ys = a.read(node/"proposals.jsonl.gz")
        texts = u.decode(tk, ys)
        assert hx(texts) == info["metrics"]["responses"]
        assert hx(l.inputs(tk, [m.prompt(row["question"]) for row in lessons])) == info["metrics"]["prompts"]
        scores = marks(tk, lessons, ys, texts)
        assert scores == load(node/"grades.json")
        trials[model] = dict(meta, scores=scores, validation=sha(node/"validation.json"))
        drafts[model] = [text.strip() if l.stopped(tk, z) else "" for z, text in zip(ys, texts, strict=True)]
    assert set(trials) == set(MODELS)
    excluded = Counter()
    rows = []
    for i, task in enumerate(lessons):
        proposals = [drafts[s][i] for s in MODELS]
        values = [m.score_number(x) for x in proposals]
        good = [int(x == task["gold"]) for x in values]
        assert good == [trials[s]["scores"][i][0] for s in MODELS]
        if None in values:
            excluded["missing_number"] += 1
            continue
        if not any(good):
            excluded["both_failed"] += 1
            continue
        label = ("equal" if proposals[0] == proposals[1] else "tie") if all(good) else MODELS[good.index(1)]
        rows.append(dict(i=i, kind=label, correct=good))
    rows.sort(key=lambda x: hx([1220, "bank", x["i"]]))
    if len(rows) % 2:
        rows.pop()
        excluded["even"] += 1
    stats = Counter(row["kind"] for row in rows)
    assert len(rows)+sum(excluded.values()) == len(lessons) == 768
    assert len({r["i"] for r in rows}) == len(rows) and stats["tie"] > 0
    if INDEX.exists():
        with gzip.open(PRIVATE, "rt") as stream:
            assert json.load(stream) == drafts
    else:
        with gzip.open(PRIVATE, "xt", compresslevel=3) as stream:
            json.dump(drafts, stream, separators=(",", ":"), ensure_ascii=False)
    record = dict(pins=pins(), inventory=sha(PRIVATE), signature=hx(drafts), training=hx(lessons),
                  counts=dict(stats), excluded=dict(excluded), n=len(rows), rows=rows,
                  columns=list(m.COLUMNS), runs=trials)
    print("enrolled", len(rows), stats, excluded, flush=True)
    job = os.environ["SLURM_JOB_ID"]
    if INDEX.exists():
        original = load(INDEX)
        assert original.pop("job") != job and original == record
        freeze(CHECK, dict(job=job, receipt=sha(INDEX), digest=hx(record)))
        assert resources()[2]["rows"] == rows
    else:
        freeze(INDEX, dict(record, job=job))


def resources():
    lessons = m.resources()[0]
    data, stamp = load(INDEX), load(CHECK)
    assert stamp["receipt"] == sha(INDEX) and stamp["job"] != data["job"]
    assert stamp["digest"] == hx({k: v for k, v in data.items() if k != "job"})
    assert data["pins"] == pins() and data["inventory"] == sha(PRIVATE) and hx(lessons) == data["training"]
    with gzip.open(PRIVATE, "rt") as stream:
        drafts = json.load(stream)
    assert hx(drafts) == data["signature"]
    return lessons, drafts, data


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "run":
        run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        run(sys.argv[3:], sys.argv[2], True)
    elif sys.argv[1] == "bank":
        bank(sys.argv[2:])
    else:
        raise ValueError(sys.argv[1])
