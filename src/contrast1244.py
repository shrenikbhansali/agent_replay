"""Estimates from paired pointwise rankings and ID judgments, no raw text required."""
import json
from pathlib import Path
import sys

import numpy as np
from intervals1168 import Paired

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [119301, 119302, 119303]
READERS = ("o37", "qwen3")
PANELS = ("reward", "reward2", "arena", "tied")
VIEWS = ("same", "new", "judge")
SOURCES = ("h4", "prm")


def read(run, env, name, n):
    x = run["votes"][env][name]
    def unpack(s, k):
        y = np.frombuffer(s.encode("ascii"), np.uint8).astype(int)-48
        assert np.isin(y, [0, 1, 2]).all()
        return y.reshape(n, 2, k) / 2.
    if name == "judge":
        y = unpack(x["vote"], 2)
        proper = unpack(x["legal"], 2)
        assert np.isin(proper, [0., 1.]).all()
        w = np.array(x["soft"], float)
        assert w.shape == (n, 2) and np.isfinite(w).all() and w.min() >= 0. and w.max() <= 1.
        # Having the same orientation under both display orders lets us
        # marginalize ID assignment at fixed position, and vice versa.
        return dict(primary=y.mean(2), probability=w, id=y.mean(1), legal=proper.mean(2),
                    ties=(y == .5).mean(2))
    y = unpack(x["mean"], 1).squeeze(2)
    z = unpack(x["sum"], 1).squeeze(2)
    return dict(primary=y, total=z, ties=(y == .5), sum_ties=(z == .5))


def comparison(a, b, base, tied, sampler):
    def diff(x):
        return x[..., 0]-x[..., 1]
    def value(x):
        r = dict(direction=sampler.effect(diff(x)))
        if not tied:
            r.update(accuracy=sampler.effect(x.mean(-1)), preferred_first=sampler.effect(x[..., 0]),
                     preferred_last=sampler.effect(x[..., 1]))
        return r
    effect = (diff(a)-diff(b))/2.
    item = dict(first=value(a), last=value(b), effect=sampler.effect(effect))
    if not tied:
        item["change"] = sampler.effect((a-b).mean(-1))
    if base is not None:
        item["base"] = value(np.broadcast_to(base, a.shape))
    return item, effect


def analyze(card, rep=10000):
    annotated, by = {}, {}
    anchors, used = {}, set()
    for job, run in card["runs"].items():
        model, k, kind, role = run["args"]
        seed = int(k)+119300
        assert seed in SEEDS and model in READERS
        if kind == "raw":
            assert seed == SEEDS[0] and role == "base" and model not in anchors
            anchors[model] = run
        else:
            assert kind in SOURCES and role in ("first", "last")
            selector = (kind, model, role)
            assert seed not in by.setdefault(selector, {})
            by[selector][seed] = run
        assert run["job"] == job and set(run["votes"]) == set(PANELS)
        for subj in run["votes"].values():
            assert set(subj) == set(VIEWS)
        used.add(kind)
    if anchors:
        assert set(anchors) == set(READERS)
    assert used.intersection(SOURCES)
    rules = {}
    for kind in sorted(used.intersection(SOURCES)):
        seeds = sorted(by[kind, READERS[0], "first"])
        assert seeds == SEEDS[:len(seeds)]
        assert all(sorted(by[kind, m, r]) == seeds for m in READERS for r in ("first", "last"))
        decisions = {s: [] for s in VIEWS}
        annotated[kind] = {}
        for env in PANELS:
            n = card["n"][env]
            sampler = Paired(range(n), len(seeds), rep=rep)
            tied = env == "tied"
            details = {}
            for m in READERS:
                effects, out = {}, {}
                for name in VIEWS:
                    def arrays(role):
                        values = [read(by[kind, m, role][s], env, name, n) for s in seeds]
                        return {k: np.stack([v[k] for v in values]) for k in values[0]}
                    a, b = arrays("first"), arrays("last")
                    anchor = read(anchors[m], env, name, n) if anchors else None
                    item = {}
                    for field in a:
                        if field in ("legal", "ties", "sum_ties"):
                            q = {label: sampler.effect(y[field].mean(2)) for label, y in (("first", a), ("last", b))}
                            if anchor is not None:
                                q["base"] = sampler.effect(np.broadcast_to(anchor[field].mean(1), (len(seeds), n)))
                            item[field] = q
                        else:
                            item[field], delta = comparison(a[field], b[field], None if anchor is None else anchor[field],
                                                           tied, sampler)
                            if field == "primary":
                                effects[name] = delta
                        if field == "id" and not tied:
                            # These axis labels refer to ID numbers, never to display positions.
                            for k in ("first", "last", "base"):
                                if k in item[field]:
                                    u = item[field][k]
                                    u["preferred_id1"] = u.pop("preferred_first")
                                    u["preferred_id2"] = u.pop("preferred_last")
                    z = item["primary"]
                    item["reversal"] = bool(z["first"]["direction"]["mean"] > 0 > z["last"]["direction"]["mean"])
                    if not tied:
                        decisions[name].append(z["effect"]["interval"][0] > 0)
                    out[name] = item
                for a0, b0 in (("new", "same"), ("judge", "same"), ("judge", "new")):
                    out[a0+"_minus_"+b0] = sampler.effect(effects[a0]-effects[b0])
                details[m] = out
            annotated[kind][env] = details
            del sampler
        assert all(len(v) == 6 for v in decisions.values())
        rules[kind] = dict(seeds=seeds, positive={k: sum(v) for k, v in decisions.items()},
                           passed={k: all(v) if seeds == SEEDS else None for k, v in decisions.items()})
    return dict(results=annotated, decisions=rules)


def test():
    # Perfect directional copying with no change in mean over balanced permutations.
    runs = {}
    for model in READERS:
        for seed in ("1", "2", "3"):
            for role in ("first", "last"):
                x = "20" if role == "first" else "02"
                ranks = dict(mean=x*7, sum="11"*7)
                judge = dict(vote=("2200" if role == "first" else "0022")*7,
                             legal="2002"*7, soft=([[.85, .15]] if role == "first" else [[.15, .85]])*7)
                key = model+seed+role
                votes = {k: dict(same=ranks, new=ranks, judge=judge) for k in PANELS}
                runs[key] = dict(votes=votes, job=key, args=[model, seed, "h4", role])
    out = analyze(dict(runs=runs, n={k: 7 for k in PANELS}), rep=1000)
    assert all(out["decisions"]["h4"]["passed"].values())
    for env, results in out["results"]["h4"].items():
        for m, z in results.items():
            v = z["judge"]
            assert abs(v["primary"]["effect"]["mean"]-100) < 1e-8
            assert abs(v["id"]["effect"]["mean"]) < 1e-8
            assert abs(v["legal"]["first"]["mean"]-50) < 1e-8
            assert abs(v["probability"]["effect"]["mean"]-70) < 1e-8
            assert ("accuracy" in v["primary"]["first"]) == (env != "tied")
            assert z["new"]["total"]["effect"]["mean"] == 0
    print("Passed balanced reversal, ID, validity, probabilistic and tie tests.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        path = ROOT/"results/program/1244"/(sys.argv[1]+".json")
        values = json.loads(path.read_text())
        assert analyze(values) == {k: values[k] for k in ("decisions", "results")}
        print("Recomputed all contrasts and decision rules.")
