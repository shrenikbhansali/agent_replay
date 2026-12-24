"""Standalone replay of the assistance-by-training interaction on public binary flags."""
from collections import defaultdict
import sys

import numpy as np

import rescue1239 as r
from bxproof import ROOT, load, sha
from intervals1168 import Paired

FIELDS = ["success", "strict", "valid", "truncated"]


def assisted(data, env):
    cols = [0, 4, 3, 6] if env in r.SQL else [9, 4, 5, 8]
    a = np.asarray(data, int)
    assert a.shape == (r.N[env], 2, 8 if env in r.SQL else 12)
    return a[..., cols].mean(1)


def cube(base, learned, with_base, with_learner, groups, masks, rep=10000):
    u, v, x, y = [np.asarray(a, float) for a in (base, learned, with_base, with_learner)]
    assert u.shape == v.shape == x.shape == y.shape == (len(v), len(groups), 4)
    assert np.isin(u, (0, 1)).all() and np.isin(v, (0, 1)).all()
    assert np.isin(x*2, (0, 1, 2)).all() and np.isin(y*2, (0, 1, 2)).all()
    changes = dict(independent=v-u, assisted=y-x, support_at_base=x-u, support_after=y-v,
                   interaction=(y-x)-(v-u))
    assert np.array_equal(changes["interaction"], changes["support_after"]-changes["support_at_base"])
    vals = dict(U_base=u, U_fit=v, A_base=x, A_fit=y, **changes)
    result = {}
    for pop, keep in dict(all=np.ones(len(groups), bool), **masks).items():
        if len(set(groups[keep])) < 2:
            continue
        ci = Paired(groups[keep].tolist(), len(u), 1240, rep)
        measures = FIELDS if pop == "all" else FIELDS[:1]
        result[pop] = dict(n=int(keep.sum()), groups=ci.groups, estimates={
            field: {k: ci.effect(z[..., i][:, keep]) for k, z in vals.items()} for i, field in enumerate(measures)})
        del ci
    return result


def analyze(data, rep=10000):
    base = ROOT/data["parent"]
    assert data["sources"][data["parent"]] == sha(base)
    prior = load(base)
    assert prior["views"] == ["oq", "qo"] and data["fields"] == FIELDS
    ref = {(v["model"], v["seed"], v["args"][2]): v for v in prior["runs"].values()}
    grouped = defaultdict(dict)
    history = data["history"]
    envs = r.SQL if history == "sql" else r.MATH
    for row in data["runs"].values():
        m, i, family, role = row["args"]
        s = row["seed"]
        assert family == history and s == 119300+int(i)
        old = ref[m, s, role]
        for field in ("weights", "padded", "inputs"):
            assert row[field] == old[field]
        assert row["parent_job"] == old["job"]
        assert s not in grouped[m, role]
        grouped[m, role][s] = row["outcomes"]
    out, flags = {}, {}
    for (m, role), trials in sorted(grouped.items()):
        seeds = sorted(trials)
        for env in envs:
            panel = prior["panels"][env]
            groups, masks, baseline = r.population(env, panel)
            before = np.asarray(data["solver"][m][env])
            assert np.array_equal(before[:, 0], baseline["olmo" if m == "o37" else "qwen"])
            assert np.all(before[masks["neither"], 0] == 0)
            aid = assisted(ref[m, 119301, "base"]["outcomes"][env], env)
            u, a = (np.repeat(z[None], len(seeds), axis=0) for z in (before, aid))
            v = np.stack([trials[s][env] for s in seeds])
            b = np.stack([assisted(ref[m, s, role]["outcomes"][env], env) for s in seeds])
            info = cube(u, v, a, b, groups, masks, rep)
            key = "/".join((env, m, role))
            out[key] = dict(seeds=seeds, **info)
            vals = info["all"]["estimates"]["success"]
            print(key, seeds, [round(vals[k]["mean"], 3) for k in
                  ("U_base", "U_fit", "A_base", "A_fit", "independent", "assisted", "interaction")], flush=True)
        if seeds == r.SEEDS:
            flags[m, role] = [out["/".join((ds, m, role))]["all"]["estimates"]["success"] for ds in envs]
    decisions = {}
    for role in ("first", "last", "equal"):
        if all((m, role) in flags for m in r.MODELS):
            rows = [a for m in r.MODELS for a in flags[m, role]]
            decisions[role] = dict(unaided_loss=all(row["independent"]["interval"][1] < 0 for row in rows),
                                   help_grows=all(row["interaction"]["interval"][0] > 0 for row in rows),
                                   help_shrinks=all(row["interaction"]["interval"][1] < 0 for row in rows))
    assert out
    return dict(results=out, decisions=decisions)


def test():
    groups = np.arange(12)
    mask = groups < 5
    u = np.zeros((2, 12, 4), int)
    a = u+1
    b = cube(u, a, a, u, groups, {"neither": mask}, 1200)
    for pop in b.values():
        y = pop["estimates"]["success"]
        np.testing.assert_allclose(y["interaction"]["interval"], [-200., -200.], atol=1e-12, rtol=0)
        assert y["independent"]["mean"] == 100 and y["assisted"]["mean"] == -100
    print("Correct interaction on a crossed withdrawal example.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        data = load(ROOT/"results/program/1240"/(sys.argv[1]+".json"))
        assert analyze(data) == {k: data[k] for k in ("results", "decisions")}
        print("Verified all assistance effects.")
