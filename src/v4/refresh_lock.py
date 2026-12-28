"""Commit designs chosen using only diagonal decisions and the 13 references."""

import argparse
import os
import numpy as np
import scipy
from tiebench import save_json, load_json, sha256_file, hx
from . import refresh_data as q, refresh_score as gpu
import refresh
import audit_gpqa

PARTS = 8
N = refresh.N
RULES = refresh.CODES[:2]
TASKS = q.TASKS


def path(task):
    return q.ROOTOUT / "policies" / (task + ".json")


def archive(file, values):
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(f".{os.getpid()}.npz")
    np.savez_compressed(tmp, **values)
    assert not file.exists()
    tmp.replace(file)


def obtain(file):
    with np.load(file, allow_pickle=False) as a:
        return dict(a)


def provenance():
    return dict(
        plan=q.PROTOCOL,
        scipy=scipy.__version__,
        implementation=[
            sha256_file(x)
            for x in (
                __file__,
                refresh.__file__,
                audit_gpqa.__file__,
                q.__file__,
                gpu.__file__,
            )
        ],
    )


def getdata(task):
    return q.d.d.ppe.load(q.d.d.PPE, task)[0]


def based_on_release(task):
    # The diagonal phase has its own fully independent input indices and GPU job.
    values, ok, key = gpu.check("prior", task)
    assert ok.all() and values.shape == (len(ok), 5, 1, 2)
    return np.sign(values[:, :, 0, :]).astype(np.int8), key


def design(task, check):
    data = getdata(task)
    x = refresh.Trial(task, data)
    signs, evidence = based_on_release(task)
    target = x.values(signs)
    loc = q.RAW / "policies" / (task + ".npz")
    if not check and not path(task).exists():
        doc = dict(
            task=task,
            evidence=evidence,
            n=x.n,
            earlier=hx(signs.tolist()),
            reference=x.target.tolist(),
            objectives={},
            **provenance(),
        )
        selections = {}
        for rule, cost in target.items():
            v, meta = x.solve(cost)
            doc["objectives"][rule] = dict(**meta, assignment=hx(v.tolist()))
            selections[rule] = v
            print(rule, meta["budget"], meta["value"], meta["bound"], flush=True)
        if loc.exists():
            old = obtain(loc)
            assert set(old) == set(selections)
            for rule, a in selections.items():
                assert np.array_equal(a, old[rule])
        else:
            archive(loc, selections)
        save_json(path(task), dict(**doc, checksum=sha256_file(loc)))
    doc = load_json(path(task))
    assert doc["checksum"] == sha256_file(loc) and doc["evidence"] == evidence
    assert doc["n"] == x.n and doc["reference"] == x.target.tolist()
    assert doc["earlier"] == hx(signs.tolist()) and doc["task"] == task
    assert all(doc[k] == v for k, v in provenance().items())
    selections = obtain(loc)
    assert set(selections) == set(doc["objectives"]) == set(refresh.CODES)
    for rule, cost in target.items():
        pick = selections[rule]
        got = doc["objectives"][rule]
        assert hx(pick.tolist()) == got["assignment"]
        assert all(got[k] == v for k, v in x.assess(pick, cost, rebuild=True).items())
        assert (
            x.bound(cost, np.array(got["weights"])) == got["bound"] >= got["value"] >= 0
        )
    print("verified", task, sha256_file(path(task)), flush=True)
    return x, doc, selections


def batch(task, part):
    return q.ROOTOUT / "shams" / f"{task}_{part}.json"


def trials(task, part, check):
    assert 0 <= part < PARTS
    # Do not read either checkpoint's grades during control construction.
    protocol = load_json(path(task))
    assert all(protocol[k] == v for k, v in provenance().items())
    x = refresh.Trial(task, getdata(task))
    keys = list(range(part, N, PARTS))
    f = q.RAW / "shams" / task / f"{part}.npz"
    out = batch(task, part)
    budget = {k: protocol["objectives"][k]["budget"] for k in RULES}
    if not check and not out.exists():
        stats = {k: [] for k in RULES}
        groups = {k: [] for k in RULES}
        for number in keys:
            for rule in RULES:
                score = x.placebo(rule, number)
                chosen, result = x.solve(score, budget[rule])
                groups[rule].append(chosen)
                stats[rule].append(result)
            print(task, part, "computed", number, flush=True)
        picked = {k: np.stack(v) for k, v in groups.items()}
        if not f.exists():
            archive(f, picked)
        for k, v in obtain(f).items():
            assert np.array_equal(v, picked[k])
        save_json(
            out,
            dict(
                task=task,
                number=part,
                ids=keys,
                counts=stats,
                digests=hx({k: v.tolist() for k, v in picked.items()}),
                design=sha256_file(path(task)),
                archive=sha256_file(f),
                **provenance(),
            ),
        )
    record = load_json(out)
    assert (record["task"], record["number"], record["ids"]) == (task, part, keys)
    assert record["design"] == sha256_file(path(task)) and record[
        "archive"
    ] == sha256_file(f)
    assert all(record[k] == v for k, v in provenance().items())
    picked = obtain(f)
    assert set(picked) == set(RULES)
    assert record["digests"] == hx({k: v.tolist() for k, v in picked.items()})
    for rule in RULES:
        assert picked[rule].shape == (len(keys), x.n)
        for i, pick, info in zip(
            keys, picked[rule], record["counts"][rule], strict=True
        ):
            rec = x.assess(pick, x.placebo(rule, i), budget[rule], rebuild=check)
            assert rec["value"] == info["value"] and rec["budget"] == info["budget"]
    print("checked", task, part, len(keys), sha256_file(f), flush=True)
    return keys, picked, record


def controls(task):
    selections = {k: {} for k in RULES}
    proof = {}
    for i in range(PARTS):
        inds, picked, record = trials(task, i, True)
        proof[str(i)] = record["archive"]
        for rule, x in picked.items():
            assert not set(inds) & set(selections[rule])
            selections[rule].update(dict(zip(inds, x, strict=True)))
    assert all(set(dic) == set(range(N)) for dic in selections.values())
    x = {k: np.stack([v[i] for i in range(N)]) for k, v in selections.items()}
    return proof, x


def lock(check):
    policies = {}
    for t in TASKS:
        _, doc, choices = design(t, True)
        proof, compare = controls(t)
        policies[t] = dict(
            active=sha256_file(path(t)),
            checksum=doc["checksum"],
            controls=N,
            batches=proof,
            distinct={k: len(np.unique(v, axis=0)) for k, v in compare.items()},
        )
    report = dict(**provenance(), policies=policies, prior="zs", held="zd", version=1)
    f = q.design_root()
    if not check and not f.exists():
        for k in q.PRIMARY:
            assert not (q.JOBS / k).exists()
        save_json(f, report)
    assert load_json(f) == report
    assert sha256_file(f) == q.authority("zs") == q.authority("zd")
    print("frozen", sha256_file(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["design", "control", "lock"])
    p.add_argument("task", choices=TASKS, nargs="?")
    p.add_argument("--part", type=int)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.action == "design":
        design(a.task, a.check)
    elif a.action == "control":
        trials(a.task, a.part, a.check)
    else:
        lock(a.check)
