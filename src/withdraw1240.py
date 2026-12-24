"""Evaluate exact 1219 or 1220 training fits with the proposal generators' unaided prompts."""
import importlib.util
import os
from pathlib import Path
import sys

from bxproof import ROOT, sha, load
import ties1219 as t
import fit1220 as g
from ties1219 import arithmetic, e, u, a, l, hx

OUT = ROOT/"results/program/1240"
PLAN = ROOT/"notes/1240_pre.md"
HISTORIES = {"sql": t, "math": g}
DOMAINS = dict(sql=tuple(e.N), math=tuple(arithmetic.CORPORA))


def solver(family, model):
    if family == "sql":
        return load(u.VERIFIED)["details"][model]
    return load(arithmetic.VERIFIED)["runs"][model]


def parse(args):
    model, k, family, policy = args
    assert family in HISTORIES and policy != "base"
    m, seed, role = t.parse((model, k, policy))
    return m, seed, family, role


def isolated(family, label):
    parent = HISTORIES[family]
    spec = importlib.util.spec_from_file_location(label+"_"+family, Path(parent.__file__))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    w.DOMAINS = DOMAINS[family]
    return w


def enroll(model, env, tk):
    family = "sql" if env in e.N else "math"
    label = env+"_none"
    saved = solver(family, model)["score"][label]
    if family == "sql":
        (key, seqs, keep, pop), = u.batches(e.public(env), env, tk, None)
        assert key == label and saved["panel"] == pop and hx(seqs) == saved["inputs"]
        obj = dict(pop, eligible=len(keep))
    else:
        tasks = arithmetic.m.resources()[1][env]
        messages, answers = arithmetic.messages(tasks, "none")
        assert all(z is None for z in answers)
        seqs = l.inputs(tk, messages)
        keep = list(range(len(tasks)))
        assert hx(seqs) == saved["prompts"] and max(map(len, seqs))+arithmetic.CAP <= 4096
        obj = dict(n=len(tasks), eligible=len(keep), retained=hx(keep))
    assert len(seqs) == len(keep) == saved["n"]
    return keep, obj, dict(none=seqs)


def engine(family, model):
    parent = HISTORIES[family]
    w = isolated(family, "without_drafts")
    def pins():
        files = (PLAN, Path(__file__), u.VERIFIED, arithmetic.VERIFIED, Path(u.__file__))
        return {**parent.pins(), **{e.localpath(k): sha(k) for k in files}}
    def unpack(args):
        m, seed, history, policy = parse(args)
        assert m == model and history == family
        return m, seed, policy
    w.parse, w.pins, w.OUT = unpack, pins, OUT
    w.ORDERS = ("none",)
    w.enroll = lambda env, tk, *unused: enroll(model, env, tk)
    return w


def test(model):
    e.cpu()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    for family, names in DOMAINS.items():
        runner = engine(family, model)
        assert runner.parse([model, "2", family, "equal"]) == (model, 119302, "equal")
        for env in names:
            ids, record, group = runner.enroll(env, tk)
            print(env, model, record["n"], len(ids), hx(group["none"]), flush=True)
        print("verified", family, hx(runner.pins()), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine(sys.argv[4], sys.argv[2]).run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine(sys.argv[5], sys.argv[3]).run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
