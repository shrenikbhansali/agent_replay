"""Check the original trained adapters and naked prompts before the withdrawal contrast."""
from pathlib import Path
import os
import sys

import numpy as np

import withdraw1240 as w
import score1240 as s
from bxproof import ROOT, sha, load, tasks, freeze
from ties1219 import a, l, e, hx, u, arithmetic, MODELS


def sql_flags(tk, env, node, grade, metric, keep):
    tokens = a.read(node/(env+"_none.jsonl.gz"))
    assert len(tokens) == len(keep) == metric["n"]
    size = len(tk)  # The vocabulary is fixed over the batch.
    answers = [a.parse(tk, seq, size) for seq in tokens]
    assert hx(answers) == metric["output"]
    missing = [0]*len(grade)
    for i, text in zip(keep, answers, strict=True):
        missing[i] = int(text is None)
    assert sum(missing) == metric["truncated"]
    return [[int(x["success"]), int(x["strict"]), int(x["valid"]), missing[i]] for i, x in enumerate(grade)]


def original(model, history, tk):
    row = w.solver(history, model)
    if history == "math":
        assert load(arithmetic.VERIFIED)["columns"][:4] == ["success", "strict", "number", "truncated"]
        return {env: [g[:4] for g in row["grades"][env+"_none"]] for env in w.DOMAINS[history]}
    task, = [t for t in tasks([row["tag"]], "assess1209") if t["job"] == row["job"]]
    info, meta, answers = u.verified(task)
    assert meta == row
    result = {}
    for env in w.DOMAINS[history]:
        use, pop, _ = w.enroll(model, env, tk)
        label = env+"_none"
        result[env] = sql_flags(tk, env, u.OUT/row["job"], answers[label], info["metrics"][label], use)
    return result


def gather(history, version, tags):
    origin = w.HISTORIES[history].OUT/(version+".json")
    prior = load(origin)
    ref = {(r["model"], r["seed"], r["args"][2]): r for r in prior["runs"].values()}
    solver, tokenizers, retained, runs = {}, {}, {}, {}
    for task in tasks(tags, "withdraw1240"):
        model, seed, family, role = w.parse(task["args"])
        if family != history:
            continue
        runner = w.engine(family, model)
        info, meta, scores = runner.verified(task)
        old = ref[model, seed, role]
        home = w.HISTORIES[family].OUT/old["job"]
        assert sha(home/"checked.json") == old["check"]
        assert info["state"] == old["weights"] and info["training"] == old["inputs"]
        assert info["digests"]["bill.json"] == sha(home/"bill.json")
        assert info["device"] == old["device"] and meta["seed"] == seed
        raw = w.solver(family, model)
        if model not in tokenizers:
            a.setup(model)
            tk = tokenizers[model] = l.c.get_tokenizer(model)
            solver[model] = original(model, family, tk)
        tk = tokenizers[model]
        fields = {}
        for env in runner.DOMAINS:
            label, n = env+"_none", s.r.N[env]
            metric, reference = info["metrics"][label], raw["score"][label]
            prompts = "inputs" if family == "sql" else "prompts"
            assert metric[prompts] == reference[prompts] and metric["n"] == reference["n"]
            obj = info["population"][env]
            assert obj["n"] == n
            if (model, env) not in retained:
                retained[model, env] = w.enroll(model, env, tk)[0]
            use = retained[model, env]
            assert obj["retained"] == hx(use)
            node = w.OUT/task["job"]
            if family == "sql":
                flags = sql_flags(tk, env, node, scores[env]["none"], metric, use)
            else:
                ids = a.read(node/(label+".jsonl.gz"))
                texts = arithmetic.decode(tk, ids)
                assert hx(texts) == metric["responses"]
                msgs = [(t, l.stopped(tk, y), len(y)) for t, y in zip(texts, ids, strict=True)]
                computed = runner.math_grades(env, use, msgs)
                assert computed == scores[env]["none"]
                flags = [[r[9], r[4], r[5], r[8]] for r in computed]
            assert np.shape(flags) == (n, 4)
            fields[env] = flags
        runs[task["job"]] = dict(meta, outcomes=fields, parent_job=old["job"],
                                padded=load(node/"bill.json")["padded"])
        print("matched", task["job"], old["job"], model, role, seed, flush=True)
    assert runs
    files = [origin, Path(__file__), Path(s.__file__), Path(s.r.__file__),
             ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py"]
    return dict(runs=runs, history=history, fields=s.FIELDS, solver=solver, parent=e.localpath(origin),
                sources={**runner.pins(), **{e.localpath(p): sha(p) for p in files}})


def controls():
    for model in MODELS:
        a.setup(model)
        tk = l.c.get_tokenizer(model)
        for hist in w.HISTORIES:
            truth = original(model, hist, tk)
            base = load(w.HISTORIES[hist].OUT/"first.json")
            for env, values in truth.items():
                _, _, data = s.r.population(env, base["panels"][env])
                np.testing.assert_array_equal(np.asarray(values)[:, 0], data["olmo" if model == "o37" else "qwen"])
                print("matched all", hist, model, env, len(values), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        s.test()
        controls()
    else:
        family, name, ref = sys.argv[1:4]
        d = gather(family, ref, sys.argv[4:])
        freeze(w.OUT/(family+"_"+name+".json"), dict(**d, **s.analyze(d), job=os.environ["SLURM_JOB_ID"]))
