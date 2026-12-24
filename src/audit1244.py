"""Score only the stored responses or the two ID tokens. Never run a proposed action."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import aggregate1232 as h
import bench1244 as p
import decide1224 as d
from bench1244 import b, l, e, ROOT, load, sha, freeze, hx, OUT


def pins(model):
    refs = [Path(__file__), Path(h.__file__), Path(d.__file__), p.INDEX, p.CHECK]
    return {**h.pins(model), **p.pins(), **{e.localpath(f): sha(f) for f in refs}}


def ranking(tk, records, name):
    fields = [[(f"{name}/{order}/{j}/"+row["key"], p.messages(row, name, order), row["answers"][j], 1.)
               for order in (0, 1) for j in (0, 1)] for row in records]
    groups = l.tokenize(tk, fields)
    for a, b0, c, v in groups:
        assert a[1] == b0[1] and c[1] == v[1] and a[1] != c[1]
        assert a[2] == c[2] and b0[2] == v[2] and a[2] != b0[2]
        assert all(len(y[1])+len(y[2]) <= b.LENGTH for y in (a, b0, c, v))
    return [(j, x[1], x[2]) for j, x in enumerate(k for pair in groups for k in pair)]


def judge_cases(tk, records):
    items = [p.messages(row, "judge", order, swap) for row in records for order in (0, 1) for swap in (0, 1)]
    prompts = l.inputs(tk, items)
    assert len(prompts) == 4*len(records)
    assert max(map(len, prompts))+1 <= b.LENGTH
    assert all(len(set(map(tuple, prompts[j:j+4]))) == 4 for j in range(0, len(prompts), 4))
    return prompts


def binary(records, prompts, obs, codes):
    # Record axes are direction of the display, assignment of IDs, ID. Put the
    # preferred (or arbitrarily designated) response on the left, then right,
    # with ID 1 then ID 2, in both cases.
    assert len(obs["rows"]) == len(prompts) == len(records)*4
    keys = sorted(k for k in {0, 1, 7, 24, 63, 127, len(prompts)//2, len(prompts)-1} if k < len(prompts))
    assert [a[0] for a in obs["checks"]] == keys
    allsize = sum(len(chunk)*max(len(prompts[i]) for i in chunk) for chunk in d.groups(prompts, [True]*len(prompts)))
    assert obs["padded"] == allsize + sum(len(prompts[i]) for i in keys)
    diff, changes = [], []
    for i, item in obs["checks"]:
        f = obs["rows"][i][0]
        diff.append(float(np.max(np.abs(np.subtract(f, item[0])))))
        changes.append(int(np.sign(f[0]-f[1]) != np.sign(item[0][0]-item[0][1])))
    y = np.asarray([v[0] for v in obs["rows"]], float).reshape(-1, 2, 2, 2)
    ok = np.asarray([int(v[1] in codes) for v in obs["rows"]], float).reshape(-1, 2, 2)
    assert y.shape[0] == len(records) and np.isfinite(y).all()
    who = np.argmax([x["scores"] for x in records], 1)[:, None, None]
    pos = np.arange(2)[None, :, None] ^ who
    digit = np.arange(2)[None, None, :]
    assignment = digit ^ who
    i = np.arange(len(records))[:, None, None]
    delta = y[i, pos, assignment, digit]-y[i, pos, assignment, 1-digit]
    values = dict(gap=delta.tolist(), legal=ok[i, pos, assignment].astype(int).tolist())
    summary = dict(prompts=hx(prompts), n=len(prompts), legal=int(ok.sum()), codes=codes, positions=hx(values),
                   checks=len(diff), max_difference=max(diff), classified_differently=sum(changes))
    return values, summary


def deploy(node, r, tk, role, state, files, check):
    metrics, grades, ids = {}, {}, {}
    for env, records in p.read().items():
        ids[env] = hx([x["key"] for x in records])
        grades[env] = {}
        for name in p.NAMES:
            label = env+"_"+name
            path = node/(label+".json")
            if name == "judge":
                z = judge_cases(tk, records)
                codes = p.codes(tk)
                if not check:
                    freeze(path, d.forward(r, z, [True]*len(z), codes))
                outcome, meta = binary(records, z, load(path), codes)
                del z
            else:
                data = ranking(tk, records, name)
                if not check:
                    freeze(path, h.score(r, data))
                obs = load(path)
                diff = h.measurements(records, data, obs)
                rates = {k: dict(correct=(x > 0).sum(0).tolist(), ties=(x == 0).sum(0).tolist(),
                                 digest=hx(x.tolist())) for k, x in diff.items()}
                outcome = {k: v.tolist() for k, v in diff.items()}
                meta = dict(rows=len(records), rates=rates, data=obs["signature"], error=obs["error"])
                del data
            files.append(path.name)
            if not check:
                assert h.adapter_digest(r) == state["after"]
            metrics[label], grades[env][name] = meta, outcome
            print("scored", label, len(records), hx(meta), flush=True)
    return metrics, grades, ids


def engine(kind):
    # Reuse the exact 1232 fit and accounting. Substitute just the external assessment.
    w = h.engine(kind)
    w.t = SimpleNamespace(DOMAINS=tuple(p.CAP))
    w.OUT, w.pins, w.deploy = OUT, pins, deploy
    return w


def verified(task):
    info, meta = h.base.confirm(OUT, task)
    node = OUT/task["job"]
    stamp = load(node/"scores.json")
    model, seed, role = h.parse(task["args"])
    assert info["args"] == task["args"] and info["pins"] == pins(model)
    assert info["device"] == meta["device"] and (meta["model"], meta["seed"], meta["gpu"]) == (model, seed, "h200")
    assert stamp["clock"] == h.base.v.audit.clock.EPOCH
    assert all(stamp[k] == info[k] for k in ("receipt", "verifier"))
    assert stamp["grades"] == sha(node/"grades.json")
    grades = load(node/"grades.json")
    assert set(grades) == set(p.CAP)
    assert set(info["metrics"]) == {k+"_"+s for k in p.CAP for s in p.NAMES}
    for env, rows in p.read().items():
        assert set(grades[env]) == set(p.NAMES) and info["membership"][env] == hx([x["key"] for x in rows])
        for name in p.NAMES:
            y = grades[env][name]
            size = (len(rows), 2, 2) if name == "judge" else (len(rows), 2)
            assert len(y) == 2 and all(np.shape(x) == size for x in y.values())
    return info, dict(meta, weights=info["state"], scores=sha(node/"scores.json")), grades


def test(model):
    with h.base.setup(model):
        tk = l.c.get_tokenizer(model)
        for env, rows in p.read().items():
            codes = p.codes(tk)
            cases = judge_cases(tk, rows)
            assert codes == load(p.INDEX)["digit_ids"][model]
            for i, row in enumerate(rows):
                prompts = p.rendered(tk, model, row, "judge")
                assert prompts == [l.chat(tk, p.messages(row, "judge", d0, j)) for d0 in (0, 1) for j in (0, 1)]
            valid = [True]*len(cases)
            padded = sum(len(ch)*max(len(cases[i]) for i in ch) for ch in d.groups(cases, valid))
            fixed = sorted({0, 1, 7, 24, 63, 127, len(cases)//2, len(cases)-1})
            for rule in ("first", "last", "id1", "tied", "preferred"):
                fake = []
                for row in rows:
                    who = row["scores"].index(1)
                    for order in (0, 1):
                        for swap in (0, 1):
                            winner = dict(first=order ^ swap, last=1 ^ order ^ swap,
                                          id1=0, preferred=who ^ swap, tied=0)[rule]
                            vals = [int(r == winner and rule != "tied") for r in (0, 1)]
                            fake.append([vals, codes[winner]])
                obs = dict(rows=fake, checks=[[k, fake[k]] for k in fixed], padded=padded+sum(len(cases[i]) for i in fixed))
                out, _ = binary(rows, cases, obs, codes)
                expected = dict(first=[[1, 1], [-1, -1]], last=[[-1, -1], [1, 1]], id1=[[1, -1], [1, -1]],
                                tied=[[0, 0], [0, 0]], preferred=[[1, 1], [1, 1]])[rule]
                np.testing.assert_array_equal(out["gap"], [expected]*len(rows))
            for name in p.NAMES[:2]:
                tasks = ranking(tk, rows, name)
                assert len(tasks) == 4*len(rows)
                print(env, name, len(tasks), sum(len(x)+len(y) for _, x, y in tasks), flush=True)
                del tasks
        print("verified", model, hx(pins(model)), flush=True)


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
