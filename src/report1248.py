"""Validate solver and reader identity, match original fits and recompute public outcomes."""
from pathlib import Path
import os
import sys

from bxproof import ROOT, sha, load, freeze, tasks
from ordered1248 import w
import contrast1248 as c
from ties1219 import a, e, l, hx


def gather(history, version, tags):
    e.cpu()
    parent = w.w.HISTORIES[history].OUT/(version+".json")
    prior = load(parent)
    ref = {(u["model"], u["seed"], u["args"][2]): u for u in prior["runs"].values()}
    bank = w.pair_data()
    assert w.system_data()["questions"] == hx(w.inputs())
    files = (parent, Path(__file__), Path(c.__file__), ROOT/"src/intervals1168.py", w.BANK_OK, w.BANK)
    inputs = {**w.stage(False), **{e.localpath(p): sha(p) for p in files}}
    assert tuple(bank["fields"]) == c.COLS == w.FIELDS
    questions, pairs = w.b.source(), load(w.OFFERS)
    assert hx(pairs) == bank["identity"]
    tokenizers, runs, checked = {}, {}, {}
    gen = w.generator()
    for task in tasks(tags, "ordered1248"):
        model, seed, family, role = w.parse(task["args"])
        if family not in (history, "reference"):
            continue
        worker = w.engine(model, family)
        info, meta, outcomes = worker.verified(task)
        job = task["job"]
        assert info["population"] == bank["shapes"][model] and job not in runs
        old = ref[model, seed, role]
        home = w.w.HISTORIES[history].OUT/old["job"]
        assert sha(home/"checked.json") == old["check"]
        assert info["state"] == old["weights"] and info["training"] == old["inputs"]
        assert info["device"] == old["device"]
        padded = 0
        if role != "base":
            assert info["digests"]["bill.json"] == sha(home/"bill.json")
            padded = load(w.OUT/job/"bill.json")["padded"]
        else:
            assert info["state"] == bank["runs"][model]["weights"]
        assert old["padded"] == padded
        if model not in tokenizers:
            a.setup(model)
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        for env, n in w.b.N.items():
            for view in w.VIEWS:
                label = env+"_"+view
                digest = info["metrics"][label]
                key = model, label
                assert checked.setdefault(key, digest["prompts"]) == digest["prompts"]
                ids = a.read(w.OUT/job/(label+".jsonl.gz"))
                texts = gen.decode(tk, ids)
                assert hx(texts) == digest["responses"]
                keep = info["population"][env]["kept"]
                grade = [[0]*len(c.COLS) for _ in range(n)]
                for i, text, y in zip(keep, texts, ids, strict=True):
                    grade[i] = w.mark(env, questions[env][i], text, l.stopped(tk, y), len(y), pairs[env][i])
                assert grade == outcomes[env][view]
        runs[job] = dict(meta, flags=outcomes, parent_job=old["job"], padded=padded)
        print("checked", model, role, seed, job, flush=True)
    assert runs
    return dict(parent=e.localpath(parent), population=e.localpath(w.DATA), bank=e.localpath(w.BANK),
                history=history, fields=list(w.FIELDS), views=list(w.VIEWS), runs=runs, sources=inputs)


if __name__ == "__main__":
    os.umask(0o077)
    history, version, name = sys.argv[1:4]
    c.test()
    card = gather(history, version, sys.argv[4:])
    result = c.analyze(card)
    if name == "all":
        assert result["passed"] is not None
    freeze(w.OUT/(history+"_"+name+".json"), dict(job=os.environ["SLURM_JOB_ID"], **card, **result))
