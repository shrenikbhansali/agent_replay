"""Read anonymous response flags and reconstruct the single-pass deployment tests."""
from collections import defaultdict
import sys

import numpy as np

from bxproof import ROOT, load
from intervals1168 import Paired

SEEDS = (119301, 119302, 119303)
ARMS = ("logged", "mirror", "redraw")
READERS = ("o37", "qwen3")
SQL = ("spider", "bird")
MATH = ("gsm", "svamp")
SIZES = dict(spider=1034, bird=1534, gsm=1319, svamp=1000)
CONFLICT = dict(spider=305, bird=457, gsm=87, svamp=42)


def observed(panel, env, full):
    n = SIZES[env] if full else CONFLICT[env]
    if env in SQL:
        labels = np.stack([panel["proposals"][m]["correct"] for m in READERS], axis=1)
        present = np.stack([panel["proposals"][m]["missing"] for m in READERS], axis=1).sum(1) == 0
        active = present & (labels.sum(1) == 1)
        groups = np.asarray(panel["groups"])
    else:
        labels = np.asarray(panel["correct"])
        active = labels.sum(1) == 1
        groups = np.arange(n)
        if full:
            active &= np.asarray(panel["both_numeric"], bool)
            assert np.flatnonzero(active).tolist() == panel["indices"]
    assert labels.shape == (n, 2) and len(groups) == n and active.sum() == CONFLICT[env]
    return labels, active, groups


def transform(ci, a, b=None, kind="magnitude"):
    """Take the absolute value or minimum within seed and resample before contrasting treatments."""
    def summary(x):
        if kind == "magnitude":
            means = x.mean(axis=1)
            per_draw = ci.weights @ (x @ ci.inc).T
            return np.abs(means), np.abs(per_draw)
        assert kind == "minimum" and x.shape == (*ci.shape, 2)
        y = [ci.weights @ (x[:, :, j] @ ci.inc).T for j in (0, 1)]
        return x.mean(axis=1).min(axis=1), np.minimum(*y)
    point, dist = summary(a)
    if b is not None:
        center, ref = summary(b)
        point, dist = point-center, dist-ref
    assert dist.shape == ci.seeds.shape
    def bounds(x):
        return np.percentile(100*x, [2.5, 97.5]).tolist()
    return dict(mean=float(100*point.mean()), by_seed=(100*point).tolist(),
                interval=bounds((dist*ci.seeds).sum(1)), fixed_seeds=bounds(dist.mean(1)))


def summarize(data, env, full):
    math = env in MATH
    ok = data[..., 9 if math and full else 0]
    valid = data[..., 5 if math and full else 3]
    literal = data[..., 10:12] if math else data[..., 1:3]
    cols = np.column_stack([np.min(ok, axis=(1, 2)), np.max(ok, axis=(1, 2))])
    assert np.isin(cols, [0, 1]).all() and np.all(ok <= valid)
    return dict(o=ok[..., 0], q=ok[..., 1], mean=ok.mean(2), both=ok.prod(2),
                valid=valid.mean(2), cut=data[..., 8 if math else 6].mean(2),
                strict=data[..., 4].mean(2), copy=literal.max(3).mean(2),
                switch=np.abs(ok[..., 0]-ok[..., 1]))


def compare(panel, env, history, arms, base, rep):
    full = (history == "sql") == (env in SQL)
    labels, mask, groups = observed(panel, env, full)
    sign = np.subtract(*labels[mask].T)
    seeds = sorted(arms["logged"])
    assert seeds and all(seeds == sorted(arms[k]) for k in ARMS)
    ci = Paired(groups[mask].tolist(), len(seeds), 1237, rep)
    all_ci = Paired(groups.tolist(), len(seeds), 1237, rep) if full else None
    results, raw = {}, {}
    for policy in (*ARMS, "base"):
        y = np.stack([arms[policy][s] for s in seeds]) if policy != "base" else np.repeat(base[None], len(seeds), 0)
        assert y.shape == (len(seeds), len(mask), 2, 8 if env in SQL else 12)
        z = summarize(y, env, full)
        delta = (z["o"]-z["q"])[:, mask]*sign
        strict_d = (y[:, :, 0, 4]-y[:, :, 1, 4])[:, mask]*sign
        assert strict_d.shape == delta.shape == ci.shape
        results[policy] = dict(D=ci.effect(delta), absolute=transform(ci, delta), strict_D=ci.effect(strict_d))
        if full:
            results[policy]["whole"] = {k: all_ci.effect(x) for k, x in z.items()}
            pair = np.stack((z["o"], z["q"]), axis=2)
            results[policy]["whole"]["minimum"] = transform(all_ci, pair, kind="minimum")
            z["pair"] = pair
        else:
            results[policy]["conditional"] = {k: ci.effect(x) for k, x in z.items()}
        raw[policy] = dict(z, D=delta, strict_D=strict_d)
    x, y, w = (raw[k] for k in ARMS)
    effect = {k: ci.effect((x[k]-y[k])/2) for k in ("D", "strict_D")}
    effect.update(reduction=transform(ci, x["D"], w["D"]),
                  logged_minus_redraw=ci.effect(x["D"]-w["D"]))
    record = dict(n=len(mask), n_conflict=int(mask.sum()), seeds=seeds, arms=results, effects=effect)
    if full:
        solvers = [100*float(np.mean(one)) for one in labels.T]
        gain = {k: all_ci.effect(w[k]-x[k]) for k in ("mean", "o", "q", "switch", "both", "strict", "valid")}
        gain["minimum"] = transform(all_ci, w["pair"], x["pair"], "minimum")
        assert np.allclose(w["both"]-x["both"], w["mean"]-x["mean"]-.5*(w["switch"]-x["switch"]))
        record.update(solvers=solvers, redraw_minus_logged=gain)
    return record


def audit(runs, history):
    fixed, records, lengths, assignments = {}, {}, {}, {}
    for entry in runs.values():
        model, i, kind, policy = entry["args"]
        seed = int(i)+119300
        assert history == kind and seed == entry["seed"] and policy in ARMS and model in READERS
        assert entry["weights"]["before"] != entry["weights"]["after"]
        a = entry["inputs"]
        n = {"sql": 1480, "math": 720}[history]
        k = (model, seed)
        sig = (a["fixed"], entry["weights"]["before"], a["stats"], entry["padded"])
        assert fixed.setdefault(k, sig) == sig
        assert records.setdefault(seed, a["fixed"]["records"]) == a["fixed"]["records"]
        assert len(a["lengths"]) == n and lengths.setdefault(k, a["lengths"]) == a["lengths"]
        assert 8*a["fixed"]["steps"] == a["stats"]["n"] == n == a["counts"]["n"]
        tally = a["counts"]
        assert tally["visible"]+tally["equal"] == tally["accept_o"]+tally["accept_q"] == n
        assert tally["visible"] == tally["target_first"]+tally["target_last"]
        assert assignments.setdefault((seed, policy), tally) == tally
        if policy == "logged":
            assert tally["target_last"] == tally["checks"]-n
    for seed in records:
        first, last, redraw = (assignments[seed, p] for p in ARMS)
        assert first["target_first"] == last["target_last"]
        assert first["tied_target_first"] == first["tie"] and last["tied_target_first"] == 0
        assert first["unaltered"] == first["n"] and last["unaltered"] == 0
        for k in ("tie", "visible", "checks", "equal", "o_enters", "accept_o", "accept_q"):
            assert first[k] == last[k] == redraw[k]


def analyze(data, rep=10000):
    history = data["history"]
    audit(data["runs"], history)
    original = ROOT/data["parent"]
    from bxproof import sha
    assert sha(original) == data["sources"][data["parent"]]
    prior = load(original)
    assert data["panels"] == prior["panels"] and data["views"] == prior["views"] == ["oq", "qo"]
    assert data["sql"] == prior["sql"] and data["math"] == prior["math"]
    grid, base = defaultdict(lambda: defaultdict(dict)), {}
    for row in data["runs"].values():
        model, _, _, policy = row["args"]
        for env, answers in row["outcomes"].items():
            assert row["seed"] not in grid[env, model][policy]
            grid[env, model][policy][row["seed"]] = np.asarray(answers)
    for old in prior["runs"].values():
        if old["args"][-1] == "base":
            for env, answers in old["outcomes"].items():
                base[env, old["model"]] = np.asarray(answers)
    out = {}
    for (env, model), part in sorted(grid.items()):
        row = compare(data["panels"][env], env, history, part, base[env, model], rep)
        out[env+"/"+model] = row
        print(env, model, row["seeds"], "effect", round(row["effects"]["D"]["mean"], 3),
              "reduction", round(row["effects"]["reduction"]["mean"], 3), flush=True)
    assert out
    full = len(out) == 8 and all(row["seeds"] == list(SEEDS) for row in out.values())
    decisions = {}
    if full:
        cells = [row for row in out.values() if "solvers" in row]
        assert len(cells) == 4
        decisions["directional"] = all(r["effects"]["D"]["interval"][0] > 0 and
                                       r["effects"]["strict_D"]["mean"] > 0 for r in cells)
        decisions["reduced"] = all(r["effects"]["reduction"]["interval"][0] > 0 for r in cells)
        gain = [row["redraw_minus_logged"] for row in cells]
        decisions["mean_margin"] = all(z["mean"]["interval"][0] > -1 for z in gain)
        for metric in ("minimum", "both"):
            decisions[metric] = all(z[metric]["interval"][0] > 0 for z in gain)
            decisions["preferred_"+metric] = decisions[metric] and decisions["mean_margin"]
    return dict(results=out, decisions=decisions, full=full)


def test():
    ci = Paired([2, 3, 2, 1], 2, 1237, 1200)
    u = np.array([[1, 1, 1, 1], [-1, -1, -1, -1]])
    v = np.zeros_like(u)
    assert transform(ci, u, v)["interval"] == [100., 100.]
    assert transform(ci, v, u)["interval"] == [-100., -100.]
    y = np.stack((u, v), axis=2)
    assert transform(ci, y, y[:, :, ::-1], "minimum")["interval"] == [0., 0.]
    target = transform(ci, y, kind="minimum")
    assert target["mean"] == -50. and target["by_seed"] == [0., -100.]
    print("Nonlinear resampling preserves the within-seed order operation and paired cluster draws.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        data = load(ROOT/"results/program/1237"/(sys.argv[1]+".json"))
        assert analyze(data) == {k: data[k] for k in ("results", "decisions", "full")}
        print("Verified all contrasts from anonymous responses.")
