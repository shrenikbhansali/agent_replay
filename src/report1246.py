"""Link the three views to exact unassisted parents and recompute every output label."""
from pathlib import Path
import os
import sys

import numpy as np

from bxproof import ROOT, load, sha, freeze, tasks
import front1246 as w
import echo1245 as ec
import restore1246 as s
from front1246 import g, a, l, hx, e, arithmetic


def copy_flags(task, name, text):
    user = w.prompt(task, name)[1]["content"]
    clean = {task["question"].strip(), user.strip(), user.removeprefix("Problem\n").strip()}
    value = (w.PREFIX if name == "start" else "")+text
    return value.strip() in clean, text.strip() in clean


def gather(controls, tags):
    f = ec.OUT/(controls+".json")
    check = ec.OUT/(controls+"_checked.json")
    assert load(check)["report"] == sha(f) and load(check)["job"] != load(f)["job"]
    target = ROOT/load(f)["parent"]
    assert load(f)["sources"][e.localpath(target)] == sha(target)
    receipt = load(target)
    src = ROOT/receipt["parent"]
    assert receipt["sources"][e.localpath(src)] == sha(src)
    refs = {(v["model"], v["seed"], v["args"][-1]): v for v in load(src)["runs"].values()}
    withdrawn = {(v["model"], v["seed"], v["args"][-1]): v for v in receipt["runs"].values()}
    files = (f, check, src, target, Path(__file__), Path(s.__file__), ROOT/"src/intervals1168.py",
             ROOT/"src/bxproof.py")
    pins = {**w.pins(), **{e.localpath(k): sha(k) for k in files}}
    cases = arithmetic.m.resources()[1]
    runs, tk, frozen = {}, {}, {}
    for q in tasks(tags, "front1246"):
        model, seed, role = w.parse(q["args"])
        reference = refs[model, seed, role]
        old = withdrawn[model, seed, role] if role != "base" else w.w.solver("math", model)
        info, md, graded = w.engine(model).verified(q)
        assert info["training"] == reference["inputs"] and info["state"] == reference["weights"]
        assert info["device"] == reference["device"]
        job = q["job"]
        node = w.OUT/job
        assert sha(g.OUT/reference["job"]/"checked.json") == reference["check"]
        if role != "base":
            assert old["weights"] == info["state"]
            assert info["digests"]["bill.json"] == sha(g.OUT/reference["job"]/"bill.json")
        if model not in tk:
            tk[model] = l.c.get_tokenizer(model)
        tokenizer = tk[model]
        values = {}
        for ds, group in cases.items():
            pop = info["population"][ds]
            assert pop["tasks"] == hx(group) and pop["original"] == old["score"][ds+"_none"]["prompts"]
            assert pop["original"] == w.w.solver("math", model)["score"][ds+"_none"]["prompts"]
            assert l.c.decoded(tokenizer, pop["prefill"]) == w.PREFIX
            stats = values[ds] = {}
            for name in w.VIEWS:
                label = ds+"_"+name
                observation = info["metrics"][label]
                digest = observation["prompts"]
                assert frozen.setdefault((model, label), digest) == digest
                ids = a.read(node/(label+".jsonl.gz"))
                replies = arithmetic.decode(tokenizer, ids)
                assert hx(replies) == observation["responses"] and len(ids) == len(group) == observation["n"]
                stream = []
                for task, y, z, flags in zip(group, replies, ids, graded[ds][name], strict=True):
                    original = ec.labels(task, y, l.stopped(tokenizer, z))[:4]
                    assert original == [flags[9], flags[4], flags[5], flags[8]]
                    echo, residual = copy_flags(task, name, y)
                    stream.append(original+[int(echo), int(not echo and original[0]), int(residual)])
                stats[name] = stream
        assert job not in runs
        runs[job] = dict(md, parent_job=reference["job"], values=values)
        print("verified", job, model, seed, role, flush=True)
    assert runs
    return dict(fields=list(s.FIELDS), views=list(w.VIEWS), runs=runs, sources=pins, anchor=e.localpath(f))


def test():
    task = dict(question="Find the sum of 1 and 2.")
    user = w.prompt(task, "none")[1]["content"]
    suffix = user.removeprefix("Problem\n")
    assert copy_flags(task, "bare", task["question"]) == (True, True)
    assert copy_flags(task, "article", suffix) == (False, False)
    assert copy_flags(task, "article", suffix.replace("your", "the")) == (True, True)
    assert copy_flags(task, "start", suffix) == (False, True)
    assert copy_flags(task, "bare", "#### 3") == (False, False)
    s.test()


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        card = gather(sys.argv[2], sys.argv[3:])
        results = s.analyze(card)
        for key, record in results["results"].items():
            print(key, {v: round(record["success"][v]["mean"], 3) for v in ("fit", "interaction", "gap")})
        freeze(w.OUT/(sys.argv[1]+".json"), dict(**card, **results, job=os.environ["SLURM_JOB_ID"]))
