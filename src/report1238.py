"""Reconstruct changed-instance counts and effects using only released paired success flags."""
from collections import defaultdict
from pathlib import Path
import sys
import os
import numpy as np

from intervals1168 import Paired
from bxproof import ROOT, load, sha, freeze

HERE = ROOT/"results/program/1238"
MODELS = ("o37", "qwen3")
ROLES = ("first", "last", "equal")
ORDERS = ("oq", "qo")
SEEDS = [119301, 119302, 119303]


def pin(path, pins):
    key = str(path.relative_to(ROOT))
    pins[key] = sha(path)
    return key


def read(env, version, pins):
    path = HERE/(env+"_"+version+".json")
    cert = path.with_name(path.stem+"_checked.json")
    data, stamp = load(path), load(cert)
    assert data["job"] != stamp["job"] and sha(path) == stamp["receipt"]
    assert data["corpus"] == env and data["cuts"] == [20, 50]
    for p in (path, cert):
        pin(p, pins)
    for key in ("src/grade1238.py", "src/copies1238.py", "notes/1238_pre.md"):
        assert sha(ROOT/key) == data["sources"][key]
    return data


def count(x):
    return int(np.sum(x))


def census(data):
    summary = data["summary"]
    n = summary["questions"]
    refs = np.asarray(data["valid"], int)
    changed = np.asarray(data["changed"], int)
    touched = np.asarray(data["touched"], int)
    assert refs.shape == (n, 3) and changed.shape == touched.shape == (n, 2)
    assert count(refs.all(1)) == summary["fully_scorable"]
    assert count(touched.any(1)) == summary["touched"] and count(changed.any(1)) == summary["changed"]
    assert count(data["empty"]) == summary["original_empty"]
    assert summary["dbs"] == len(data["db"]) and sum(d["n"] for d in data["db"]) == n
    assert data["expected"].keys() == data["robust"].keys()
    stats = {}
    for key, row in data["expected"].items():
        original = np.asarray(row, int)
        robust = np.asarray(data["robust"][key], int)
        assert original.shape == robust.shape == (n,)
        assert np.isin(original, (0, 1)).all() and np.isin(robust, (0, 1)).all()
        assert (robust <= original).all() and (original <= refs[:, 0]).all() and (robust <= refs.all(1)).all()
        stats[key] = [count(original), count(robust)]
    variants = {}
    for j, v in enumerate(data["cuts"]):
        tables = [d["variants"][j] for d in data["db"]]
        changes = dict(dbs=sum(t["touched"] > 0 for t in tables), tables=sum(t["touched"] for t in tables),
                       eligible=sum(t["eligible"] for t in tables), removed=sum(t["removed"] for t in tables),
                       before=sum(t["before"] for t in tables), affected=count(touched[:, j]),
                       different=count(changed[:, j]), ungraded=count(1-refs[:, j+1]))
        assert changes["affected"] == sum(d["n"] for d in data["db"] if d["variants"][j]["removed"])
        variants[str(v)] = changes
    return dict(**summary, variants=variants, status=stats, original_ungraded=count(1-refs[:, 0]),
                new_ungraded=count(refs[:, 0])-count(refs.all(1)))


def matrix(data, field, labels=MODELS):
    return np.asarray([data[field][k] for k in labels], int).T


def training(data):
    result = census(data)
    kinds = np.asarray(data["metadata"]["kinds"])
    original, robust = [matrix(data, field).sum(1) for field in ("expected", "robust")]
    changed = np.asarray(data["changed"]).any(1)
    assert set(kinds) == set((*MODELS, "tie", "equal"))
    assert np.array_equal(original, 1+np.isin(kinds, ["tie", "equal"]))
    groups = {}
    for label in ("tie", "equal", "single", *MODELS):
        use = np.isin(kinds, MODELS) if label == "single" else kinds == label
        groups[label] = dict(n=count(use), survivors=np.bincount(robust[use], minlength=3).tolist(),
                             changed=count(changed & use),
                             changed_survivors=np.bincount(robust[changed & use], minlength=3).tolist())
    assert [groups[k]["n"] for k in ("tie", "equal", "single")] == [703, 220, 559]
    return dict(summary=result, groups=groups)


def contrast(arms, select, sign, groups, rep):
    n = count(select)
    ng = len(set(groups[select]))
    if ng < 2:
        return dict(n=n, dbs=ng)
    ci = Paired(groups[select].tolist(), len(arms["first"]), 1238, rep)
    d = {}
    for role, z in arms.items():
        a, b = z[:, select].transpose(2, 0, 1)
        d[role] = (a-b)*sign[select]
        assert np.array_equal((a+b+np.abs(d[role]))/2, np.maximum(a, b))
    delta = (d["first"]-d["last"])/2
    return dict(n=n, dbs=ng, directions=[count(sign[select] == s) for s in (1, -1)],
                D={k: ci.effect(x) for k, x in d.items()}, effect=ci.effect(delta))


def compare(base, new, visible, changed, arms, old, groups, rep=10000):
    first, last = base.T
    a, b = new.T
    original = (first != last) & visible
    rebuilt = (a != b) & visible
    same = original & rebuilt
    assert np.array_equal(base[same], new[same])
    assert (new <= base).all() and np.all(np.isin(base, (0, 1)))
    panels = {}
    for label, mask, sign, table in [
            ("reference", original, first-last, old),
            ("surviving", same, first-last, arms),
            ("rebuilt", rebuilt, a-b, arms),
            ("fixed", original, first-last, arms),
            ("changed", same & changed, first-last, arms)]:
        panels[label] = contrast(table, mask, sign, groups, rep)
    overall = {}
    sampler = Paired(groups.tolist(), len(arms["first"]), 1238, rep)
    for role, y in arms.items():
        assert (y <= old[role]).all()
        overall[role] = dict(o_first=sampler.effect(y[..., 0]), q_first=sampler.effect(y[..., 1]),
                             average=sampler.effect(y.mean(2)),
                             loss=sampler.effect((old[role]-y).mean(2)))
    return dict(panels=panels, overall=overall, lost=count(original & ~rebuilt),
                gained=count(rebuilt & ~original), lost_changed=count((original & ~rebuilt) & changed))


def deployment(data, parent, rep=10000):
    summary = census(data)
    env, info = data["corpus"], data["metadata"]
    panel = parent["panels"][env]
    assert list(ORDERS) == parent["views"] and info["groups"] == panel["groups"]
    groups = np.asarray(info["groups"])
    base, new = [matrix(data, field) for field in ("expected", "robust")]
    assert np.array_equal(base, np.asarray([panel["proposals"][m]["correct"] for m in MODELS]).T)
    assert np.array_equal(info["present"], 1-np.asarray([panel["proposals"][m]["missing"] for m in MODELS]).T)
    visible = np.asarray(info["present"]).all(1)
    changed = np.asarray(data["changed"]).any(1)
    results = {}
    used, jobs = set(MODELS), {}
    for model in MODELS:
        pair = defaultdict(dict)
        for job, row in parent["runs"].items():
            if row["model"] != model or row["args"][-1] == "base":
                continue
            role, seed = row["args"][-1], row["seed"]
            assert seed not in pair[role]
            labels = ["/".join([model, str(seed), role, view]) for view in ORDERS]
            assert used.isdisjoint(labels)
            used.update(labels)
            jobs[job] = row["check"]
            before = matrix(data, "expected", labels)
            assert np.array_equal(before, np.asarray(row["outcomes"][env])[..., 0])
            pair[role][seed] = (before, matrix(data, "robust", labels))
        assert set(pair) == set(ROLES)
        seeds = sorted(pair["first"])
        assert seeds and all(sorted(d) == seeds for d in pair.values())
        old, arms = [{k: np.stack([d[s][j] for s in seeds]) for k, d in pair.items()} for j in range(2)]
        outcome = compare(base, new, visible, changed, arms, old, groups, rep)
        item = outcome["panels"]["reference"]
        ref = parent["results"][env+"/"+model]
        assert item["n"] == ref["conflicts"]
        assert abs(item["effect"]["mean"] - ref["effect"]["conflict"]["D"]["mean"]) < 1e-8
        results[model] = dict(seeds=seeds, **outcome)
    assert used == set(data["robust"]) and jobs == info["jobs"]
    return dict(summary=summary, readers=results)


def report(version):
    pins = {}
    for path in (Path(__file__), ROOT/"src/intervals1168.py", ROOT/"src/bxproof.py"):
        pin(path, pins)
    train = training(read("train", "initial", pins))
    print("training", train["groups"]["tie"], flush=True)
    datasets = {}
    tests = []
    for env in ("spider", "bird"):
        data = read(env, version, pins)
        path = ROOT/data["metadata"]["parent"]
        assert pin(path, pins) == f"results/program/1219/{version}.json"
        assert sha(path) == data["sources"][data["metadata"]["parent"]]
        cell = deployment(data, load(path))
        datasets[env] = cell
        for model, record in cell["readers"].items():
            part = record["panels"]["surviving"]
            print(env, model, part["n"], part["effect"], flush=True)
            if record["seeds"] == SEEDS:
                tests.append(part["effect"]["interval"][0] > 0)
    decision = all(tests) if len(tests) == len(MODELS)*len(datasets) else None
    return dict(version=version, train=train, tasks=datasets, passed=decision, sources=pins)


def test():
    # Originally six conflicts, then one lost and two gained. Perfect priority on either cohort.
    groups = np.arange(10)
    before = np.array([[1, 0], [0, 1]]*3 + [[1, 1]]*4)
    after = before.copy()
    after[0, 0], after[6, 0], after[7, 1] = 0, 0, 0
    def reader(x):
        return {"first": x[None], "last": x[None, :, ::-1]}
    result = compare(before, after, groups >= 0, groups % 2 == 0, reader(after), reader(before), groups, 1000)
    assert result["lost"] == 1 and result["gained"] == 2
    for k, n, v in zip(["reference", "surviving", "rebuilt", "fixed", "changed"],
                       [6, 5, 7, 6, 2], [100, 100, 100, 500/6, 100], strict=True):
        x = result["panels"][k]
        assert x["n"] == n and abs(x["effect"]["mean"] - v) < 1e-8
    print("Correct intersections, gains, losses and directions.")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "check":
        data = load(HERE/(sys.argv[2]+".json"))
        del data["job"]
        assert report(sys.argv[2]) == data
    else:
        freeze(HERE/(sys.argv[1]+".json"), dict(**report(sys.argv[1]), job=os.environ["SLURM_JOB_ID"]))
