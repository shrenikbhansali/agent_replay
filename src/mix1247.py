"""The same actual teacher-forced streams with three different allocations of credit."""
import os
from pathlib import Path
import sys

import withdraw1240 as w
from withdraw1240 import ROOT, hx, e, a, g, t, l, arithmetic, sha, load

OUT = ROOT/"results/program/1247"
PLAN = ROOT/"notes/1247_pre.md"
CREDIT = {"shown": (1., 0.), "mix": (15/16, 1/16), "solo": (0., 1.)}
VIEWS = ("oq", "qo", "none")


def parse(args):
    model, k, family, policy = args
    assert family in w.HISTORIES and model in t.MODELS and k in ("1", "2", "3") and policy in CREDIT
    return model, 119300+int(k), family, policy


def paired(tk, resources, seed, family):
    parent = w.HISTORIES[family]
    batches, ds = parent.training(tk, resources, seed, "equal")
    if family == "math":
        pool, offers, data = resources
        rows = sorted(data["rows"], key=lambda x: hx([1220, seed, x["i"]]))
        def instruction(row):
            i = row["i"]
            return i, arithmetic.m.prompt(pool[i]["question"])
    else:
        catalog, pool, offers, data = resources
        rows = sorted(data["rows"], key=lambda x: hx([1219, seed, x["key"]]))
        def instruction(row):
            k = row["key"]
            return k, a.prompt(catalog, pool[k])
    fields = []
    for row in rows:
        key, prompt = instruction(row)
        texts = [offers[solver][key] for solver in t.MODELS]
        for d in (0, 1):
            for z in (0, 1):
                winner = t.winner(row, "equal", d, z)
                assert row["correct"][winner]
                fields.append((str(d*2+z)+"/"+str(key), prompt, texts[winner], 1.))
    standalone = l.tokenize(tk, [fields[j:j+8] for j in range(0, len(fields), 8)])
    steps, targets = [], []
    for joint, solo in zip(batches, standalone, strict=True):
        assert len(joint) == len(solo) == 8
        conditions = []
        for x, y in zip(joint, solo, strict=True):
            assert x[0] == y[0] and x[2:] == y[2:] and x[3] == 1.
            assert len(x[1]) > len(y[1]) > 0 and x[2][-1] == tk.eos_token_id
            conditions.append(("shown/"+x[0], x[1], x[2]))
            conditions.append(("alone/"+y[0], y[1], y[2]))
        for j in (0, 4):
            assert len({tuple(x[1]) for x in solo[j:j+4]}) == 1
        steps.append(conditions)
        targets.append([(v[0], v[2]) for v in joint])
    assert len(steps) == {"math": 360, "sql": 741}[family]
    return steps, dict(equal=ds, tokenized=hx(steps), targets=hx(targets), examples=len(rows),
                       joint=l.summarize(batches), standalone=l.summarize(standalone))


def weighted(steps, proof, policy):
    coeff = CREDIT[policy]
    assert sum(coeff) == 1 and min(coeff) >= 0
    data = [[(*record, coeff[i % 2]) for i, record in enumerate(step)] for step in steps]
    stats = l.summarize(data)
    assert stats["steps"] == len(steps) and stats["mass"] == 8*len(steps)
    assert stats["n"] == 16*len(steps)
    assert stats["nonzero"] == stats["n"]//(1 if policy == "mix" else 2)
    assert stats["out"] == 2*proof["joint"]["out"] == 2*proof["standalone"]["out"]
    assert stats["inp"] == proof["joint"]["inp"]+proof["standalone"]["inp"]
    for step in data:
        assert len(step) == 16
        for i in range(0, 16, 2):
            assert step[i][2] == step[i+1][2] and step[i][3]+step[i+1][3] == 1.
    return data, dict(fixed=proof, weights=list(coeff), bill=stats, history=hx(data))


def enroll(tk, env, model, family):
    if family == "math":
        ids, part, seqs = g.enroll(env, tk)
    else:
        ids, part, seqs = t.enroll(env, tk, None)
    unaided, record, separate = w.enroll(model, env, tk)
    assert ids == unaided == list(range(part["n"]))
    assert part["retained"] == record["retained"]
    assert set(seqs) == set(t.ORDERS) and set(separate) == {"none"}
    return ids, dict(part, plain=record), {**seqs, **separate}


def engine(model, family):
    runner = w.isolated(family, "independent_credit")
    parent = w.HISTORIES[family]

    def pins():
        files = (PLAN, Path(__file__), Path(w.__file__), Path(parent.__file__), w.u.VERIFIED,
                 arithmetic.VERIFIED, Path(w.u.__file__))
        return {**parent.pins(), **{e.localpath(k): sha(k) for k in files}}

    def unpack(args):
        m, seed, kind, role = parse(args)
        assert (m, kind) == (model, family)
        return m, seed, role

    runner.training = lambda tk, data, seed, role: weighted(*paired(tk, data, seed, family), role)
    runner.ORDERS, runner.parse, runner.pins, runner.OUT = VIEWS, unpack, pins, OUT
    runner.enroll = lambda env, tk, *args: enroll(tk, env, model, family)
    return runner


def test(model):
    e.cpu()
    a.setup(model)
    tk = l.c.get_tokenizer(model)
    for family, parent in w.HISTORIES.items():
        runner = engine(model, family)
        data = parent.c.resources()
        before = load(parent.OUT/"first.json")
        entry, = [r for r in before["runs"].values() if r["model"] == model and r["args"][-1] == "equal"]
        frozen = paired(tk, data, 119301, family)
        assert frozen[1]["equal"] == entry["inputs"]
        identities = set()
        for policy in CREDIT:
            steps, stats = weighted(*frozen, policy)
            assert stats["fixed"] == frozen[1]
            assert hx([[row[:3] for row in step] for step in steps]) == frozen[1]["tokenized"]
            identities.add(stats["history"])
            del steps
        assert len(identities) == 3
        del frozen
        for env in runner.DOMAINS:
            ids, record, seqs = runner.enroll(env, tk)
            field = "inputs" if family == "sql" else "prompts"
            assert all(hx(seqs[v]) == entry["score"][env+"_"+v][field] for v in t.ORDERS)
            print("verified", env, model, len(ids), hx(record), flush=True)
        print("locked", family, hx(runner.pins()), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine(sys.argv[2], sys.argv[4]).run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine(sys.argv[3], sys.argv[5]).run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
