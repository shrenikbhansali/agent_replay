"""Vary the identity of one target token in equal, verified SQL programs."""
import importlib.util
from pathlib import Path
import os
import sqlite3
import sys

import casebank1230 as bank
import extra1223 as base
from extra1223 import a, l, t, e, v, ROOT, sha, hx, load, adapter_digest
from casebank1230 import OUT

ROLES = ("first", "last")
CAP_FIELDS = ("upper", "lower", "high_match", "low_match", "missing", "nonstandard")


def parse(args):
    m, seed, role = t.parse(args)
    assert role in ROLES
    return m, seed, role


def pins(m):
    return {**base.pins(m), **bank.sources(),
            **{e.localpath(k): sha(k) for k in [Path(__file__), bank.BANK, bank.VERIFIED]}}


def differences(x, y):
    assert len(x) == len(y)
    return [(i, a0, b0) for i, (a0, b0) in enumerate(zip(x, y, strict=True)) if a0 != b0]


def training(tk, seed, role):
    resources, changed = bank.resources()
    first, last = [t.training(tk, resources, seed, arm) for arm in ROLES]
    assert first[1]["fixed"] == last[1]["fixed"]
    keys = sorted(resources[-1]["rows"], key=lambda q: hx([1219, seed, q["key"]]))
    ids = [tk.encode(x, add_special_tokens=False) for x in ("SELECT", "select")]
    assert all(len(z) == 1 for z in ids)
    high, low = [z[0] for z in ids]
    total = 0
    sizes = []
    for j, (left, right) in enumerate(zip(first[0], last[0], strict=True)):
        for k, (x, y) in enumerate(zip(left, right, strict=True)):
            name = keys[2*j+k//4]["key"]
            assert x[0] == y[0] == str(k % 4)+"/"+str(name)
            assert x[1] == y[1] and x[3] == y[3] == 1
            sizes.append((len(x[1]), len(x[2])))
            if name in changed:
                upper_first = changed[name][1] == ((k//2) % 2)
                u, z = (x, y) if upper_first else (y, x)
                assert differences(u[2], z[2]) == [(0, high, low)]
                assert u[2][1:] == z[2][1:] and len(u[2]) == len(z[2])
                if k % 4 == 0:
                    diff = differences(x[1], left[k+2][1])
                    assert len(diff) == 2
                    assert {tuple(z0[1:]) for z0 in diff} == {(high, low), (low, high)}
                total += 1
            else:
                assert x == y
    assert total == 2812
    selected, ds = first if role == "first" else last
    checked = dict(changed_targets=total, location=0, keyword_ids=[high, low], lengths=hx(sizes),
                   retained=sum(p[1] for p in sizes)-total)
    return selected, dict(ds, verified=checked)


def initial(x):
    match = bank.START.match(x or "")
    return match[1] if match else ""


def plan(env):
    ids = base.p.check()[env]["selected"]
    banked = base.u.bank()
    proposals = [[banked[m][env][i] for m in v.MODELS] for i in ids]
    chosen, same, authors, examples = [], [], [], []
    for i, items in zip(ids, proposals, strict=True):
        z = [initial(x) for x in items]
        same.append(int(z[0] == z[1] and z[0] in ("SELECT", "WITH", "select", "with")))
        for j, cmd in enumerate(items):
            answers = bank.versions(cmd) if cmd else None
            if answers:
                chosen.append(i)
                authors.append(j)
                examples.append(answers)
                break
    return dict(selected=chosen, authors=authors, same=same, proposals=hx(examples)), examples


def capitalization(node, r, tk, state, files, env):
    spec, pairs = plan(env)
    goals, schemas, _ = v.render(env, tk)
    seqs = {}
    outcomes, metrics = {}, {}
    for key, pos in (("upper", 0), ("lower", 1)):
        inputs = [t.sql({goals[i]["db"]: schemas[i]}, goals[i], pair[pos], pair[1-pos])
                  for i, pair in zip(spec["selected"], pairs, strict=True)]
        seqs[key] = l.inputs(tk, inputs)
        assert max(map(len, seqs[key])) + a.CAP <= 4096
        label = env+"_case_"+key
        outputs, metrics[key] = a.generate(node, label, tk, seqs[key], r)
        if r is not None:
            assert adapter_digest(r) == state["after"]
        files.append(label+".jsonl.gz")
        records = []
        for text, (high, low) in zip(outputs, pairs, strict=True):
            word = initial(text)
            hi = int(word == initial(high))
            lo = int(word == initial(low))
            missing = int(not text)
            records.append([hi, lo, int(text == high), int(text == low), missing, 1-hi-lo-missing])
        outcomes[key] = records
    assert all(len(differences(x, y)) == 2 for x, y in zip(seqs["upper"], seqs["lower"], strict=True))
    return dict(spec=spec, outcomes=outcomes, metrics=metrics, fields=list(CAP_FIELDS))


def engine():
    spec = importlib.util.spec_from_file_location("case_students", Path(base.__file__))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.OUT, worker.parse, worker.pins, worker.training = OUT, parse, pins, training
    worker.POSITION = ROLES
    normal = worker.deploy
    def deploy(node, r, tk, role, state, files, check):
        stats, results, ids = normal(node, r, tk, role, state, files, check)
        for env in e.N:
            stats[env+"_oq"]["case"] = capitalization(node, r, tk, state, files, env)
        return stats, results, ids
    worker.deploy = deploy
    return worker


def test(m):
    worker = engine()
    with worker.setup(m):
        tk = l.c.get_tokenizer(m)
        rows, ds = training(tk, 119301, "first")
        print("One-token treatment", ds["verified"], len(rows), flush=True)
        del rows
        for env in t.DOMAINS:
            ids, _ = worker.preparation(env, tk, "first")
            if env in e.N:
                info, pairs = plan(env)
                goals, schemas, _ = v.render(env, tk)
                seqs = []
                for order in (0, 1):
                    prompts = [t.sql({goals[i]["db"]: schemas[i]}, goals[i], z[order], z[1-order])
                               for i, z in zip(info["selected"], pairs, strict=True)]
                    seqs.append(l.inputs(tk, prompts))
                assert all(len(differences(x, y)) == 2 for x, y in zip(*seqs, strict=True))
                assert max(map(len, seqs[0]))+a.CAP <= 4096
                print(env, len(ids), "probe", len(pairs), "ordinary same keyword", sum(info["same"]), flush=True)
            else:
                print(env, len(ids), flush=True)
        print("Verified unchanged lengths, shared suffix, training positions and benchmark renderings.", hx(pins(m)))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine().run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine().run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
