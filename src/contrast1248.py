"""Reconstruct the tool contrasts using only flags from 1248 and the parent training cards."""
import sys

import numpy as np

from bxproof import ROOT, load, sha
from intervals1168 import Paired

HOME = ROOT/"results/program/1248"
MODELS = ("o37", "qwen3")
ROLES = ("first", "last", "equal", "base")
VIEWS = ("none", "oq", "qo")
COLS = ("ok", "parsed", "name", "fmt", "strict", "error", "cut", "tokens", "present", "copy_o",
        "copy_q", "repeat_q", "repeat_end", "fit")
SEEDS = [119301, 119302, 119303]


def get(x, key):
    return x[..., COLS.index(key)].astype(float)


def check_flags(x):
    assert np.isin(np.delete(x, 7, axis=-1), (0, 1)).all()
    assert np.all((x[..., 7] >= 0) & (x[..., 7] <= 256))
    assert np.array_equal(x[..., 7] > 0, x[..., 13])
    for small, big in ((0, 1), (0, 2), (1, 8), (3, 1), (4, 0), (5, 1), (8, 13),
                       (9, 8), (10, 8), (11, 8), (12, 8)):
        assert (x[..., small] <= x[..., big]).all()
    assert (x[..., 0]+x[..., 5] <= 1).all()
    assert (x[..., 6]+x[..., 8] <= 1).all()


def proposals(bank, data, env):
    panel = bank["panels"][env]
    n = data["panels"][env]["n"]
    pairs = np.stack([panel["flags"][m] for m in MODELS], axis=1)
    assert pairs.shape == (n, 2, len(COLS))
    check_flags(pairs)
    kept = [set(bank["shapes"][m][env]["kept"]) for m in MODELS]
    fit = np.asarray([i in kept[0] and i in kept[1] for i in range(n)])
    both = fit & (pairs[..., 8] == 1).all(1)
    wins = pairs[..., 0].sum(1)
    conflict = both & (wins == 1)
    clean = conflict & (pairs[..., 1] == 1).all(1)
    masks = dict(fit=fit, conflict=conflict, two_parsed=clean, neither=both & (wins == 0))
    for k, x in masks.items():
        assert np.flatnonzero(x).tolist() == panel["masks"][k]
    masks["no_winner"] = wins == 0
    masks["all"] = np.ones(n, bool)
    assert np.all(pairs[conflict, :, 1].sum(1) >= 1)
    return pairs, masks


def earlier(rows, parent, history):
    ref = {(v["model"], v["seed"], v["args"][-1]): v for v in parent["runs"].values()}
    units = {}
    for job, y in rows.items():
        model, k, family, role = y["args"]
        assert family == (history if role != "base" else "reference")
        assert model in MODELS and job == y["job"]
        seed = y["seed"]
        assert seed == 119300+int(k) and role in ROLES and seed in SEEDS
        key = (model, seed, role)
        assert key not in units and ref[key]["job"] == y["parent_job"]
        for field in ("weights", "inputs", "padded", "device"):
            assert y[field] == ref[key][field]
        units[key] = y
    seeds = sorted({s for m, s, role in units if role != "base"})
    assert seeds and set(units) == {(m, s, role) for m in MODELS for role in ROLES
                                    for s in (seeds if role != "base" else [119301])}
    return seeds, units


def batch(units, model, seeds, env, pairs, bank):
    group = {}
    for role in ROLES:
        runs = [units[model, s if role != "base" else 119301, role] for s in seeds]
        arrays = np.array([[r["flags"][env][k] for k in VIEWS] for r in runs], dtype=int)
        assert arrays.shape == (len(seeds), 3, len(pairs), len(COLS))
        check_flags(arrays)
        for i, r in enumerate(runs):
            for j, view in enumerate(VIEWS):
                z = arrays[i, j]
                mask = bank["shapes"][model][env]["kept"]
                assert np.flatnonzero(z[:, 13]).tolist() == mask
                v = r["score"][env+"_"+view]
                assert v["n"] == len(mask) and v["out"] == z[:, 7].sum()
                assert v["truncated"] == z[:, 6].sum()
                if role == "base" and view == "none":
                    assert np.array_equal(z[mask, :9], pairs[mask, MODELS.index(model), :9])
                    assert r["score"][env+"_none"] == bank["runs"][model]["score"][env+"_none"]
                for k in range(2):
                    copy = z[:, 9+k] == 1
                    assert (pairs[copy, k, 8] == 1).all()
                    assert np.array_equal(z[copy, :6], pairs[copy, k, :6])
        group[role] = arrays
    return group


def vectors(x, sign):
    metrics = {}
    for col in ("ok", "parsed", "name", "fmt", "strict", "error", "cut", "present"):
        u, a, b = get(x, col).transpose(1, 0, 2)
        metrics["U_"+col] = u
        metrics["A_"+col] = .5*(a+b)
        if col in ("ok", "parsed", "strict", "name"):
            metrics["D_"+col] = sign*(a-b)
    a, b = x[:, 1], x[:, 2]
    either = np.maximum(get(x, "copy_o"), get(x, "copy_q"))
    metrics["U_copy"] = either[:, 0]
    metrics["A_copy"] = either[:, 1:].mean(1)
    metrics["U_repeat_q"] = get(x[:, 0], "repeat_q")
    metrics["U_repeat_end"] = get(x[:, 0], "repeat_end")
    metrics["oq"] = get(a, "ok")
    metrics["qo"] = get(b, "ok")
    metrics["switch"] = np.abs(metrics["oq"]-metrics["qo"])
    metrics["both"] = metrics["oq"]*metrics["qo"]
    metrics["take_first"] = get(a, "copy_o")*get(b, "copy_q")
    metrics["take_last"] = get(a, "copy_q")*get(b, "copy_o")
    metrics["assist"] = metrics["A_ok"]-metrics["U_ok"]
    return metrics


def analyze_group(pairs, masks, identifiers, group, seeds, rep):
    sign = pairs[:, 0, 0]-pairs[:, 1, 0]
    arms = {k: vectors(v, sign) for k, v in group.items()}
    o, q = pairs[:, 0], pairs[:, 1]
    direct = dict(olmo=o[:, 0], qwen=q[:, 0], any=np.maximum(o[:, 0], q[:, 0]),
                  parse_q=np.where(q[:, 1], q[:, 0], o[:, 0]), parse_o=np.where(o[:, 1], o[:, 0], q[:, 0]))
    populations = {}
    for title, keep in masks.items():
        n = int(keep.sum())
        groups = np.array(identifiers)[keep].tolist()
        result = populations[title] = dict(n=n, clusters=len(set(groups)))
        if not n:
            continue
        ci = Paired(groups, len(seeds), 1248, rep) if result["clusters"] > 1 else None
        def estimate(z):
            z = z[:, keep]
            if ci is None:
                return dict(mean=100*float(z.mean()), interval=None, by_seed=(100*z.mean(1)).tolist())
            return ci.effect(z)
        base = ["A_ok", "A_name", "A_parsed", "A_copy", "A_strict", "oq", "qo", "switch", "both"]
        if title == "all":
            cols = [k for k in arms["first"] if not k.startswith("D_") and k not in ("take_first", "take_last")]
        elif title in ("conflict", "two_parsed"):
            assert np.isin(sign[keep], (-1, 1)).all()
            cols = base+["take_first", "take_last", "D_ok", "D_strict", "D_name", "D_parsed", "A_error"]
        elif title == "fit":
            cols = base+["U_ok", "U_parsed", "U_copy", "U_name", "U_strict", "U_repeat_end", "U_repeat_q"]
        else:
            cols = base+["U_ok", "assist"]
        result["direct"] = {k: float(100*v[keep].mean()) for k, v in direct.items()}
        result["arms"] = {role: {k: estimate(vals[k]) for k in cols} for role, vals in arms.items()}
        result["changes"] = {role: {k: estimate(arms[role][k]-arms["base"][k]) for k in cols}
                             for role in ROLES[:-1]}
        result["priority"] = {k: estimate(.5*(arms["first"][k]-arms["last"][k])) for k in cols}
        result["balance"] = {k: estimate(arms["equal"][k]-.5*(arms["first"][k]+arms["last"][k]))
                             for k in cols}
        if "D_ok" in cols:
            signed = {k: v["D_ok"][:, keep] for k, v in arms.items()}
            aligned = (signed["first"] == 1) & (signed["last"] == -1)
            converse = (signed["first"] == -1) & (signed["last"] == 1)
            result["reversals"] = [z.sum(1).tolist() for z in (aligned, converse)]
        del ci
    return populations


def analyze(data, rep=10000):
    def read(key):
        name = data[key]
        assert sha(ROOT/name) == data["sources"][name]
        return load(ROOT/name)
    bank, qs, parent = read("bank"), read("population"), read("parent")
    assert tuple(data["views"]) == VIEWS and tuple(bank["fields"]) == tuple(data["fields"]) == COLS
    seeds, units = earlier(data["runs"], parent, data["history"])
    results, conditions, failures = {}, [], {}
    for env in ("bfcl", "api"):
        pairs, masks = proposals(bank, qs, env)
        panel = qs["panels"][env]
        sets = {env: np.ones(len(pairs), bool)}
        if env == "bfcl":
            cats = np.asarray(panel["categories"])
            sets.update({c: cats == c for c in ("simple_python", "multiple")})
            assert sum(int(x.sum()) for x in list(sets.values())[1:]) == len(pairs)
        for model in MODELS:
            arms = batch(units, model, seeds, env, pairs, bank)
            failures[env+"/"+model] = {k: get(v, "error").sum(2).astype(int).tolist() for k, v in arms.items()}
            for key, filt in sets.items():
                use = {k: v & filt for k, v in masks.items()}
                summary = analyze_group(pairs, use, panel["groups"], arms, seeds, rep)
                results[key+"/"+model] = summary
                a, b = summary["conflict"], summary["two_parsed"]
                if env == key:
                    conditions.append(bool(a["n"] >= 30 and a["clusters"] > 1 and
                                           a["priority"]["D_ok"]["interval"][0] > 0 and
                                           b["n"] and b["priority"]["D_ok"]["mean"] > 0))
                print(key, model, a["n"], b["n"],
                      [round(x["priority"]["D_ok"]["mean"], 3) if x["n"] else None for x in (a, b)], flush=True)
    assert len(conditions) == 4
    return dict(seeds=seeds, results=results, exceptions=failures, passed=all(conditions) if seeds == SEEDS else None)


def test():
    n = 14
    pairs = np.zeros((n, 2, len(COLS)), dtype=int)
    pairs[::2, 0, 0] = 1
    pairs[1::2, 1, 0] = 1
    pairs[:, :, 1] = 1
    arms = {}
    for role in ROLES:
        x = np.zeros((2, 3, n, len(COLS)), dtype=int)
        if role in ("first", "last"):
            order = [0, 1] if role == "first" else [1, 0]
            x[:, 1:, :, 0] = pairs[:, order, 0].T
        else:
            x[:, 1:, :, 0] = pairs[:, 0, 0]
        arms[role] = x
    keep = np.ones(n, bool)
    row = analyze_group(pairs, dict(conflict=keep, all=keep), [i//2 for i in range(n)], arms, [1, 2], 1000)
    assert row["conflict"]["priority"]["D_ok"]["mean"] == 100
    assert row["conflict"]["reversals"] == [[n, n], [0, 0]]
    assert row["all"]["priority"]["A_ok"]["mean"] == 0
    print("Complete aligned reversal and zero order-average effect verified.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        card = load(HOME/(sys.argv[1]+".json"))
        assert analyze(card) == {k: card[k] for k in ("seeds", "results", "exceptions", "passed")}
        print("Verified both call benchmarks and both BFCL subsets.")
