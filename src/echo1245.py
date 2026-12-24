"""Measure verbatim returns of unaided arithmetic requests and accidental numeric credit."""
from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np

from bxproof import ROOT, sha, freeze, load
from intervals1168 import Paired
import withdraw1240 as w
from withdraw1240 import arithmetic as ar, l, a, hx

OUT = ROOT/"results/program/1245"
PLAN = ROOT/"notes/1245_pre.md"
COLUMNS = ["success", "strict", "number", "limit", "question", "suffix", "whole", "echo",
           "other_extract", "contains", "echo_correct", "adjusted", "last_input_correct", "has_delimiter"]


def labels(q, y, stopped):
    question = q["question"]
    request = ar.m.prompt(question)[1]["content"]
    assert request == "Problem\n"+question+"\n\nGive your solution."
    text = y.strip()
    tests = [text == z.strip() for z in (question, request[len("Problem\n"):], request)]
    echo = any(tests)
    extract = len(text) >= 24 and text in request
    contains = question.strip() in text
    raw = ar.m.score_number(y) if stopped else None
    strict = ar.m.score_number(y, True) if stopped else None
    current = raw == q["gold"]
    simple = ar.m.score_number(question) == q["gold"]
    if echo and stopped:
        assert current == simple and contains
    return list(map(int, [current, strict == q["gold"], raw is not None, not stopped, *tests, echo,
                          not echo and extract, contains, echo and current, current and not echo, simple, "####" in y]))


def collect(parent):
    card = load(parent)
    assert card["history"] == "math" and card["fields"] == ["success", "strict", "valid", "truncated"]
    refs = [parent, PLAN, Path(__file__), Path(ar.__file__), Path(ar.m.__file__), ar.VERIFIED,
            ROOT/"src/intervals1168.py", Path(w.__file__)]
    data = {"sources": {w.e.localpath(p): sha(p) for p in refs}, "runs": {},
            "columns": COLUMNS, "parent": w.e.localpath(parent)}
    tokenizers = {}
    tasks = ar.m.resources()[1]
    for name, run in [(key, w.solver("math", key)) for key in ("o37", "qwen3")]+list(card["runs"].items()):
        base = name in ("o37", "qwen3")
        model, job = run["model"], run["job"]
        if model not in tokenizers:
            tokenizers[model] = l.c.get_tokenizer(model)
        tk = tokenizers[model]
        expected = card["solver"][model] if base else run["outcomes"]
        where = (ar.OUT if base else w.OUT)/job
        assert sha(where/"checked.json") == run["check"]
        receipt = load(where/"checked.json")
        results = {}
        for env, cases in tasks.items():
            key = env+"_none"
            stream = where/(key+".jsonl.gz")
            assert sha(stream) == receipt["digests"][stream.name]
            ids = a.read(stream)
            replies = ar.decode(tk, ids)
            assert run["score"][key]["responses"] == hx(replies)
            flags = [labels(x, y, l.stopped(tk, z)) for x, y, z in zip(cases, replies, ids, strict=True)]
            assert [r[:4] for r in flags] == expected[env]
            assert len(flags) == ar.m.N[env]
            results[env] = flags
        data["runs"][job] = dict(model=model, role="base" if base else run["args"][-1], seed=run["seed"],
                                 verified=run["check"], flags=results)
    return data


def analyze(data, rep=10000):
    assert data["columns"] == COLUMNS
    rows = defaultdict(dict)
    for run in data["runs"].values():
        for ds, values in run["flags"].items():
            entry = rows[ds, run["model"], run["role"]]
            assert run["seed"] not in entry and len(values) == ar.m.N[ds]
            v = np.asarray(values)
            assert v.shape[1] == len(COLUMNS) and np.isin(v, (0, 1)).all()
            def col(k):
                return v[:, COLUMNS.index(k)]
            np.testing.assert_array_equal(col("echo"), col("whole")+col("suffix")+col("question"))
            np.testing.assert_array_equal(col("success"), col("adjusted")+col("echo_correct"))
            np.testing.assert_array_equal(col("echo_correct"), col("success")*col("echo"))
            np.testing.assert_array_equal(col("echo_correct"), col("last_input_correct")*col("echo")*(1-col("limit")))
            assert np.all(col("strict") <= col("success"))
            entry[run["seed"]] = v
    results = {}
    for (ds, m, role), entry in sorted(rows.items()):
        seeds = sorted(entry)
        group = np.stack([entry[s] for s in seeds])
        base, = rows[ds, m, "base"].values()
        n = len(base)
        ci = Paired(range(n), len(seeds), 1245, rep)
        counts = {field: group[..., j].sum(axis=1).tolist() for j, field in enumerate(COLUMNS)}
        effects = {key: ci.effect(group[..., COLUMNS.index(key)]) for key in
                   ("success", "strict", "echo", "echo_correct", "adjusted", "last_input_correct")}
        delta = {key: ci.effect((group-base)[..., COLUMNS.index(key)]) for key in ("success", "echo", "adjusted")}
        np.testing.assert_array_equal(group[..., COLUMNS.index("last_input_correct")],
                                      np.broadcast_to(base[:, COLUMNS.index("last_input_correct")], (len(seeds), n)))
        label = "/".join((ds, m, role))
        results[label] = dict(seeds=seeds, observations=n, counts=counts, estimates=effects, changes=delta)
        print(label, "echo", counts["echo"], "suffix", counts["suffix"], "credit", counts["echo_correct"],
              "original", counts["success"], "adjusted", counts["adjusted"], flush=True)
        del ci
    return results


if __name__ == "__main__":
    os.umask(0o077)
    cmd, name = sys.argv[1:]
    target = OUT/(name+".json")
    if cmd == "run":
        block = collect(w.OUT/(name+".json"))
        freeze(target, dict(**block, results=analyze(block), job=os.environ["SLURM_JOB_ID"]))
    elif cmd == "check":
        report = load(target)
        assert report.pop("job") != os.environ["SLURM_JOB_ID"]
        block = collect(w.OUT/(name+".json"))
        assert report == dict(**block, results=analyze(block))
        freeze(OUT/(name+"_checked.json"), dict(job=os.environ["SLURM_JOB_ID"], report=sha(target)))
    else:
        raise ValueError(cmd)
