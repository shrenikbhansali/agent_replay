"""Three interventions on the unaided interface after learning with two verified proposals."""
import os
from pathlib import Path
import sys

import withdraw1240 as w
from withdraw1240 import g, t, a, l, hx, e, arithmetic, sha, load, ROOT

PLAN = ROOT/"notes/1246_pre.md"
OUT = ROOT/"results/program/1246"
VIEWS = ("bare", "article", "start")
PREFIX = "We"


def parse(args):
    m, seed, role = t.parse(args)
    assert role == "equal" or (role == "base" and seed == 119301)
    return m, seed, role


def pins():
    return {**g.pins(), **{e.localpath(k): sha(k) for k in [PLAN, Path(__file__), Path(w.__file__),
                              Path(g.__file__), arithmetic.VERIFIED, ROOT/"src/echo1245.py"]}}


def prompt(task, name):
    messages = arithmetic.m.prompt(task["question"])
    user = messages[1]["content"]
    assert user == "Problem\n"+task["question"]+"\n\nGive your solution."
    if name == "bare":
        messages[1]["content"] = task["question"]
    elif name == "article":
        messages[1]["content"] = user.removesuffix("your solution.")+"the solution."
    else:
        assert name in ("start", "none")
    return messages


def enroll(tk, model, env):
    tasks = arithmetic.m.resources()[1][env]
    old, record, original = w.enroll(model, env, tk)
    plain = original["none"]
    assert plain == l.inputs(tk, [prompt(x, "none") for x in tasks])
    groups = {}
    for name in VIEWS:
        messages = [prompt(x, name) for x in tasks]
        if name == "start":
            seqs = tk([l.chat(tk, msg)+PREFIX for msg in messages], add_special_tokens=False).input_ids
            end = seqs[0][len(plain[0]):]
            assert l.c.decoded(tk, end) == PREFIX
            assert all(x == y+end for x, y in zip(seqs, plain, strict=True))
            record["prefill"] = end
        else:
            seqs = l.inputs(tk, messages)
        assert max(map(len, seqs))+arithmetic.CAP <= 4096
        groups[name] = seqs
    for i in old:
        assert len({tuple(x[i]) for x in (*groups.values(), plain)}) == 4
    record["original"] = hx(plain)
    record["tasks"] = hx(tasks)
    return old, record, groups


def engine(model):
    runner = w.isolated("math", "interface")
    runner.parse, runner.OUT, runner.pins, runner.ORDERS = parse, OUT, pins, VIEWS
    runner.enroll = lambda env, tk: enroll(tk, model, env)
    return runner


def test(model):
    e.cpu()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    for env in arithmetic.CORPORA:
        old, record, groups = enroll(tk, model, env)
        print(env, model, len(old), record["prefill"], hx(groups), flush=True)
    print("validated", model, hx(pins()), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine(sys.argv[2]).run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine(sys.argv[3]).run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
