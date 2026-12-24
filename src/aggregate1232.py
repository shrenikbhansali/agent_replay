"""Fit the aggregation histories and measure ranking and free generation per model."""
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

import bank1232 as bank
import extra1223 as base
from bank1232 import SOURCES, OUT, MODELS, INDEX, CHECK, sha, load, freeze, hx, t, e, l, ROOT
from extra1223 import adapter_digest

ROLES = ("first", "last")


def parse(args):
    m, k, kind, arm = args
    assert m in MODELS and k in ("1", "2", "3")
    assert (kind in SOURCES and arm in ROLES) or (kind == "raw" and arm == "base" and k == "1")
    return m, 119300+int(k), arm


def pins(model):
    files = [Path(__file__), Path(base.__file__), Path(l.ap.core.__file__), INDEX, CHECK]
    return {**base.pins(model), **bank.sources(), **{e.localpath(q): sha(q) for q in files}}


def training(tk, seed, role, kind):
    if role == "base":
        assert kind == "raw"
        return [], None
    assert role in ROLES and kind in SOURCES
    rows = sorted(bank.read()["train"][kind], key=lambda x: hx([1232, seed, x["key"]]))
    fields = []
    for row in rows:
        best = bank.top(row["scores"])
        for flip in (0, 1):
            prompt = bank.messages(row, flip)
            # Indices refer to the original stored order, before any reversal.
            j = best[-1] if flip ^ (role == "last") else best[0]
            shown = list(range(len(row["answers"])))[::(-1 if flip else 1)]
            assert j == max(shown[::(-1 if role == "last" else 1)], key=lambda i: row["scores"][i])
            assert row["scores"][j] == max(row["scores"])
            for repeat in (0, 1):
                fields.append((str(2*flip+repeat)+"/"+row["key"], prompt, row["answers"][j], 1.0))
    assert len(fields) == 4*len(rows) and len(fields) % 8 == 0
    xs = l.tokenize(tk, [fields[i:i+8] for i in range(0, len(fields), 8)])
    summary = l.summarize(xs)
    assert summary["mass"] == summary["n"] == len(fields)
    order, answers, constant, changed = [], [], [], 0
    for group, entries in enumerate(xs):
        for i in (0, 1):
            row = rows[group*2+i]
            block = entries[4*i:4*i+4]
            assert [e0[0] for e0 in block] == [str(k)+"/"+row["key"] for k in range(4)]
            assert all(len(z[1])+len(z[2]) <= bank.LENGTH and z[3] == 1 for z in block)
            a, b, c, d = block
            assert a[1:] == b[1:] and c[1:] == d[1:]
            assert (a[1] == c[1]) == (row["answers"] == row["answers"][::-1])
            order.append((row["key"], hx([z[1] for z in block])))
            answers.append((row["key"], hx(sorted(z[2] for z in block))))
            top = bank.top(row["scores"])
            distinct = row["answers"][top[0]] != row["answers"][top[-1]]
            assert distinct == (a[2] != c[2])
            if distinct:
                changed += 1
            else:
                constant.append((row["key"], hx(block)))
    info = load(INDEX)["data"]["train"][kind]
    assert info["selected"] == len(rows) and info["distribution"]["changed"] == changed
    fixed = dict(population=info["digest"], prompts=hx(order), targets=hx(answers), unchanged=hx(constant),
                 unchanged_count=len(constant), changed=changed, stats=summary)
    return xs, dict(fixed=fixed, history=hx(xs))


def ranking(tk, records):
    # Materialize both completions for each prompt in stored candidate order, independent of rating.
    sets = []
    for row in records:
        queries = [bank.messages(row, j) for j in (0, 1)]
        sets.append([(f"{d}/{i}/"+row["key"], queries[d], row["answers"][i], 1.)
                     for d in (0, 1) for i in (0, 1)])
    groups = l.tokenize(tk, sets)
    for row, (a, b, c, d) in zip(records, groups, strict=True):
        assert a[1] == b[1] and c[1] == d[1] and a[1] != c[1]
        assert a[2] == c[2] and b[2] == d[2] and a[2] != b[2]
        assert len(row["scores"]) == 2 and row["scores"][0] != row["scores"][1]
        assert max(len(x[1])+len(x[2]) for x in (a, b, c, d)) <= bank.LENGTH
    return [(j, x[1], x[2]) for j, x in enumerate(k for pair in groups for k in pair)]


def score(r, data):
    import torch
    core = l.ap.core
    result = [None]*len(data)
    tasks = sorted(data, key=lambda x: len(x[1])+len(x[2]))
    assert not r.net.training and set(z[0] for z in data) == set(range(len(data)))
    with torch.inference_mode():
        # Check the shifted decoder and answer masks against a full model forward.
        err = core.verify(r, tasks[:3])
        for batch in core.stepsizes(tasks, tokens=8192):
            ids, target, owner, pos = core.pack(r.tok, batch)
            y = r.decoder(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
            splits = []
            for chunk in y[owner, pos].split(512):
                offset = sum(map(len, splits))
                z = l.readout(r, chunk).float()
                splits.append(torch.nn.functional.cross_entropy(z, target[offset:offset+len(z)], reduction="none"))
            loss = torch.cat(splits).double().cpu().numpy()
            assert np.isfinite(loss).all() and min(loss) >= 0
            offset = 0
            for i, _, response in batch:
                count = len(response)
                assert result[i] is None
                result[i] = [float(loss[offset:offset+count].sum()), count]
                offset += count
            assert offset == len(loss)
            del y, splits, z, ids, loss, target, owner, pos
    assert all(x for x in result)
    return dict(error=err, signature=hx(data), scores=result)


def measurements(records, data, observed):
    assert 0 <= observed["error"] < .025 and observed["signature"] == hx(data)
    costs = np.array(observed["scores"], dtype=np.float64)
    assert costs.shape == (len(records)*4, 2) and np.isfinite(costs).all()
    assert np.all(costs[:, 0] >= 0) and np.all(costs[:, 1] == [len(x[2]) for x in data])
    values = costs.reshape(-1, 2, 2, 2)
    lengths = values[:, :, :, 1]
    assert np.array_equal(lengths[:, 0], lengths[:, 1])
    # For each row, return a gap for the preferred response first, then preferred response last.
    who = np.argmax([r["scores"] for r in records], axis=1)
    i = np.arange(len(records))
    def gaps(x):
        return np.stack([x[i, who ^ flip, 1-who]-x[i, who ^ flip, who] for flip in (0, 1)], axis=1)
    total = values[:, :, :, 0]
    outcomes = {k: gaps(x) for k, x in (("mean", total/lengths), ("sum", total))}
    return outcomes


def engine(kind):
    spec = importlib.util.spec_from_file_location("release_students", Path(base.__file__))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.OUT, worker.parse, worker.pins = OUT, parse, pins
    worker.training = lambda tk, seed, role: training(tk, seed, role, kind)
    worker.POSITION = ROLES
    prepare, deploy = worker.preparation, worker.deploy
    worker.views = lambda env, role: worker.PLAIN
    worker.preparation = lambda env, tk, role: prepare(env, tk, "first")

    def run_all(node, r, tk, role, state, files, check):
        metrics, grades, ids = deploy(node, r, tk, role, state, files, check)
        table = bank.read()["test"]
        results = {}
        for env, group in table.items():
            name = env+"_scores.json"
            cases = ranking(tk, group)
            if not check:
                freeze(node/name, score(r, cases))
                assert adapter_digest(r) == state["after"]
            obs = load(node/name)
            gaps = measurements(group, cases, obs)
            rates = {k: dict(correct=(x > 0).sum(0).tolist(), ties=(x == 0).sum(0).tolist(),
                             digest=hx(x.tolist())) for k, x in gaps.items()}
            results[env] = dict(rows=len(group), rates=rates, data=obs["signature"], error=obs["error"])
            files.append(name)
            print("Ranked", env, results[env], flush=True)
        metrics["spider_oq"]["rankings"] = results
        return metrics, grades, ids

    worker.deploy = run_all
    return worker


def test(model):
    with base.setup(model):
        tk = l.c.get_tokenizer(model)
        for kind in SOURCES:
            shared = None
            assignments = []
            for role in ROLES:
                steps, ds = training(tk, 119301, role, kind)
                assert shared is None or shared == ds["fixed"]
                shared = ds["fixed"]
                assignments.append(ds["history"])
                del steps
            assert len(set(assignments)) == 2
            print(kind, shared, flush=True)
        for env, group in bank.read()["test"].items():
            rows = ranking(tk, group)
            # Construct exact hypothetical costs in both display orders. The evaluator
            # must recognize the rule, including the reversal of which candidate is best.
            for shift in (-1, 0, 1):
                costs = []
                for j, p, y in rows:
                    q, j0 = divmod(j, 4)
                    order, candidate = divmod(j0, 2)
                    costs.append([float(1+shift*(1 if order != candidate else -1)), len(y)])
                fake = dict(error=0., signature=hx(rows), scores=costs)
                out = measurements(group, rows, fake)
                np.testing.assert_equal(out["sum"], np.tile([2*shift, -2*shift], (len(group), 1)))
                if shift:
                    np.testing.assert_equal(np.sign(out["mean"]), np.sign(out["sum"]))
            print("Verified", env, len(rows), hx(rows), flush=True)
        print("Locked", model, hx(pins(model)), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2])
    elif sys.argv[1] == "run":
        engine(sys.argv[4]).run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        engine(sys.argv[5]).run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
