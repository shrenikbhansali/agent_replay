"""Reconstruct the 1249 Latin square from per-item flags. NumPy only."""
from collections import defaultdict
import sys

import numpy as np

from bxproof import ROOT, load, sha
import rescue1239 as r
from intervals1168 import Paired

HOME = ROOT/"results/program/1249"
LABELS = "ABC"
CODES = ("0", "1", "2")
ROLES = ("first", "last", "other")
ORDERS = ("oq", "qo")


def schedule(code):
    return [ROLES[(j+int(code)) % 3] for j in range(3)]


def validate(card, prior):
    history = card["history"]
    assert history in ("sql", "math")
    assert card["sql"] == prior["sql"] and card["math"] == prior["math"]
    assert prior["views"] == list(ORDERS)
    assert card["views"] == [v+c for v in ORDERS for c in LABELS]
    envs = r.SQL if history == "sql" else r.MATH
    reference = {row["model"]: row for row in prior["runs"].values() if row["args"][-1] == "base"}
    assert set(reference) == set(r.MODELS)
    checks = {}
    for model, path in card["preflight"].items():
        assert card["sources"][path] == sha(ROOT/path)
        check = checks[model] = load(ROOT/path)
        assert check["history"] == history and check["model"] == model
        assert len({k["triple"] for k in check["policies"].values()}) == 3
        for env in envs:
            spec = check["panels"][env]["spec"]
            assert spec["eligible"] == len(spec["ids"]) and spec["n"] == r.N[env]
            assert spec["parent"] == reference[model]["population"][env]
            field = "inputs" if env in r.SQL else "prompts"
            for v in ORDERS:
                assert spec["parent_prompts"][v] == reference[model]["score"][env+"_"+v][field]
    grid, fixed, distinct = {}, {}, defaultdict(set)
    for job, row in card["runs"].items():
        model, k, family, code = row["args"]
        seed = row["seed"]
        assert model in r.MODELS and history == family and code in CODES
        assert seed == 119300+int(k) and seed in r.SEEDS and row["job"] == job != row["verifier"]
        info, check = row["inputs"], checks[model]
        assert info["mapping"] == schedule(code) and info["code"] == code
        assert info["triple"] == check["policies"][code]["triple"]
        if seed == 119301:
            assert info == check["policies"][code]
            assert reference[model]["weights"]["before"] == row["weights"]["before"]
        assert row["weights"]["before"] != row["weights"]["after"]
        same = info["fixed"]
        assert same["tag_counts"] == [2]*9 and same["pair_counts"] == [1]*18
        assert same["enrollment"]["selected"] == 512 and same["n_copy"] == 6144
        assert same["family"] == history and same["stats"]["n"] == same["stats"]["mass"] == 9216
        invariant = (same, row["device"], row["padded"], row["weights"]["before"])
        for key, value in [((model, seed), invariant), (seed, same["order"]), (model, same["stats"])]:
            assert fixed.setdefault(key, value) == value
        for name, val in (("history", info["history"]), ("state", row["weights"]["after"])):
            assert val not in distinct[model, seed, name]
            distinct[model, seed, name].add(val)
        for env in envs:
            population = check["panels"][env]
            assert row["population"][env] == population["spec"]
            for view, ids in population["prompts"].items():
                v = row["score"][env+"_"+view]
                assert v["inputs" if env in r.SQL else "prompts"] == ids
        index = model, seed, code
        assert index not in grid
        grid[index] = row["outcomes"]
    seeds = sorted(set(s for m, s, c in grid))
    assert seeds and set(grid) == {(m, s, c) for m in r.MODELS for s in seeds for c in CODES}
    return grid, seeds, reference, envs


def intervals(values, groups, rep):
    n = next(iter(values.values())).shape[0]
    assert all(x.shape == (n, len(groups)) for x in values.values())
    if len(set(groups)) <= 1:
        return {k: dict(mean=float(100*x.mean()), by_seed=(100*x.mean(1)).tolist(), interval=None)
                for k, x in values.items()}
    ci = Paired(groups, n, 1249, rep)
    # Keep common paired draws and compute many contrasts with one matrix multiplication.
    flat = np.stack(list(values.values())).reshape(-1, len(groups))
    by_group = flat @ ci.inc
    drawn = (ci.weights @ by_group.T).reshape(rep, len(values), n)
    both, task = (drawn*ci.seeds[:, None]).sum(2), drawn.mean(2)
    q = np.percentile(np.stack((both, task))*100, (2.5, 97.5), axis=1)
    return {k: dict(mean=float(x.mean()*100), by_seed=(x.mean(1)*100).tolist(),
                    interval=q[:, 0, i].tolist(), fixed_seeds=q[:, 1, i].tolist())
            for i, (k, x) in enumerate(values.items())}


def recode(raw):
    """raw axes (seed, codebook, letter, item, display, flags)."""
    assert raw.shape[1:3] == (3, 3)
    by_code = np.stack([raw[:, i, [(j-i) % 3 for j in range(3)]] for i in range(3)], axis=1)
    by_tag = np.stack([raw[:, [(j-i) % 3 for j in range(3)], i] for i in range(3)], axis=1)
    assert np.array_equal(by_code.sum(1), by_tag.sum(1))
    for i in range(3):
        for j in range(3):
            assert np.array_equal(by_code[:, i, (i+j) % 3], by_tag[:, j, (i+j) % 3])
    return by_code, by_tag


def policies(y, base, validity, reference):
    # y has dimensions (seed, rotation, role, question, order).
    assert y.shape[2] == 3 and y.shape[-1] == 2
    earlier, later, other = [y[:, :, i] for i in range(3)]
    o_only = validity[:, 0] & ~validity[:, 1]
    none = ~validity.any(1)
    o = np.stack([earlier[..., 0], later[..., 1]], axis=-1)
    q = np.stack([later[..., 0], earlier[..., 1]], axis=-1)
    choose = np.where(o_only[None, None, :, None], o, q)
    branch = np.where(none[None, None, :, None], other, choose)
    def avg(x):
        return x.mean((1, 3))
    baseavg = np.broadcast_to(base.mean(1), avg(other).shape)
    direct = np.broadcast_to(reference["fallback"], baseavg.shape)
    assert np.all(direct[:, none] == 0)
    routes = dict(switch_mode=avg(branch), q_mode=avg(q), other=avg(other), base=baseavg,
                  direct=direct, direct_other=np.where(none, avg(other), direct),
                  direct_base=np.where(none, baseavg, direct))
    assert np.all(routes["direct_other"] >= direct)
    assert np.all(routes["direct_base"] >= direct)
    for x in ("q_mode", "other", "base", "direct", "direct_base", "direct_other"):
        routes["switch_minus_"+x] = routes["switch_mode"]-routes[x]
    routes["extra_other"] = routes["direct_other"]-direct
    routes["other_minus_base_branch"] = routes["direct_other"]-routes["direct_base"]
    return routes


def evaluate(env, panel, raw, base, rep=10000):
    sql = env in r.SQL
    n = r.N[env]
    assert raw.shape == (len(raw), 3, 3, n, 2, 8 if sql else 12)
    grouped, fixed_text = recode(raw)
    groups, masks, reference = r.population(env, panel)
    if sql:
        props = [panel["proposals"][m] for m in r.MODELS]
        validity = np.stack([q["valid"] for q in props], axis=1).astype(bool)
        present = ~np.stack([q["missing"] for q in props], axis=1).astype(bool)
    else:
        validity = np.asarray(panel["numeric"], bool)
        present = validity
    direction = reference["olmo"]-reference["qwen"]
    conflict = present.all(1) & masks["single"]
    assert np.all(np.abs(direction[conflict]) == 1)
    assert int(conflict.sum()) == dict(spider=305, bird=457, gsm=87, svamp=42)[env]
    score_col = 0 if sql else 9
    valid_col = 3 if sql else 5
    y = grouped[..., score_col].astype(float)
    valid = grouped[..., valid_col].astype(float)
    strict = grouped[..., 4].astype(float)
    copy = grouped[..., 1:3].max(-1) if sql else grouped[..., 10:12].max(-1)
    assert np.isin(y, (0, 1)).all() and (y <= valid).all()
    assert not np.any((copy*y)[..., masks["neither"], :])
    assert base.shape == raw.shape[3:]
    base_y = base[..., score_col]
    v = dict(accuracy=y, strict=strict, valid=valid, copy=copy,
             truncated=grouped[..., 6 if sql else 8], new_success=y*(1-copy))
    metrics = {k: x.mean(-1) for k, x in v.items()}
    metrics.update(o_first=y[..., 0], q_first=y[..., 1], both=y.min(-1), flip=np.abs(y[..., 0]-y[..., 1]),
                   D=(y[..., 0]-y[..., 1])*direction, strict_D=(strict[..., 0]-strict[..., 1])*direction)
    f, l, o = (y[:, :, j] for j in range(3))
    df, dl = (metrics["D"][:, :, j] for j in range(2))
    collapsed = {k: (x[:, :, 0]+x[:, :, 1])*.5 for k, x in metrics.items()}
    extra = dict(position=(df-dl)*.5, aligned=(df == 1) & (dl == -1),
                 reverse=(df == -1) & (dl == 1),
                 strict_position=(metrics["strict_D"][:, :, 0]-metrics["strict_D"][:, :, 1])*.5,
                 success_only_other=(o*(1-f)*(1-l)).mean(-1),
                 only_other_both=o.min(-1)*(1-f.max(-1))*(1-l.max(-1)),
                 only_other_either=o.max(-1)*(1-f.max(-1))*(1-l.max(-1)),
                 either_follow_only=(1-o.max(-1))*np.maximum(f.max(-1), l.max(-1)))
    for label, x, z in (("fl", f, l), ("of", o, f), ("ol", o, l)):
        extra[label+"_gain"] = (x*(1-z)).mean(-1)
        extra[label+"_loss"] = (z*(1-x)).mean(-1)
        assert np.array_equal((x-z).mean(-1), extra[label+"_gain"]-extra[label+"_loss"])
    changed = {k: metrics[k][:, :, 2]-collapsed[k] for k in metrics}
    assert np.allclose(changed["accuracy"], .5*(extra["of_gain"]+extra["ol_gain"]-
                                                 extra["of_loss"]-extra["ol_loss"]))
    summary = {}
    allmask = np.ones(n, dtype=bool)
    masks.update(all=allmask, conflict=conflict, executable=conflict & validity.all(1), invalid=~validity.any(1))
    for name, mask in masks.items():
        info = summary[name] = dict(n=int(mask.sum()), groups=len(set(groups[mask])))
        if not info["n"]:
            continue
        fields = ["accuracy", "copy", "valid", "strict", "both", "truncated", "new_success"]
        if name in ("conflict", "executable"):
            fields.extend(["D", "strict_D"])
        if name == "all":
            fields += ["o_first", "q_first", "flip"]
        vals = {role+"."+k: metrics[k][:, :, j].mean(1) for j, role in enumerate(ROLES) for k in fields}
        vals.update({"follow."+k: collapsed[k].mean(1) for k in fields})
        vals.update({"change."+k: changed[k].mean(1) for k in fields})
        vals.update({"base.accuracy": np.broadcast_to(base_y.mean(1), (len(raw), n))})
        for k, a0 in extra.items():
            if name in ("conflict", "executable") or k not in ("position", "strict_position", "aligned", "reverse"):
                vals[k] = a0.mean(1)
        data = {k: obj[:, mask] for k, obj in vals.items()}
        info["estimates"] = intervals(data, groups[mask].tolist(), rep)
        # Keep all rotations and each original marker visible, including signs.
        slices = {}
        for view, arr in (("code", grouped), ("tag", fixed_text)):
            observed = arr[..., score_col].astype(float)
            reproduction = arr[..., 1:3].max(-1) if sql else arr[..., 10:12].max(-1)
            table = dict(success=observed.mean(-1), copy=reproduction.mean(-1))
            if name in ("conflict", "executable"):
                table["D"] = (observed[..., 0]-observed[..., 1])*direction
            slices[view] = {k: (100*x[..., mask].mean(-1)).tolist() for k, x in table.items()}
        info["per_seed"] = slices
        for k, z in slices["tag"].items():
            np.testing.assert_allclose(np.mean(z, axis=1), np.mean(slices["code"][k], axis=1), atol=1e-10)
    routes = policies(y, base_y, validity, reference)
    estimates = intervals(routes, groups.tolist(), rep)
    plain = {k: float(100*x.mean()) for k, x in reference.items()}
    return dict(populations=summary, direct=plain, routes=estimates)


def analyze(card, rep=10000):
    file = ROOT/card["parent"]
    assert sha(file) == card["sources"][card["parent"]]
    prior = load(file)
    grid, seeds, originals, envs = validate(card, prior)
    results, positive = {}, []
    for model in r.MODELS:
        for env in envs:
            key = env+"/"+model
            raw = np.asarray([[[grid[model, s, c][env][ch] for ch in LABELS] for c in CODES] for s in seeds])
            base = np.asarray(originals[model]["outcomes"][env])
            item = results[key] = evaluate(env, prior["panels"][env], raw, base, rep)
            t, measures = item["populations"], {}
            for pop, what in (("neither", "change.accuracy"), ("usable", "change.accuracy"),
                              ("conflict", "position"), ("conflict", "strict_position"), ("all", "change.copy")):
                measures[pop+"."+what] = t[pop].get("estimates", {}).get(what)
            print(key, seeds, {k: round(z["mean"], 2) if z else None for k, z in measures.items()}, flush=True)
            positive.append(bool(all(t[p]["n"] >= 30 and t[p]["groups"] > 1 for p in ("conflict", "neither"))
                                 and t["conflict"]["estimates"]["position"]["interval"][0] > 0
                                 and t["neither"]["estimates"]["change.accuracy"]["interval"][0] > 0
                                 and t["usable"]["n"] > 0 and t["usable"]["estimates"]["change.accuracy"]["mean"] > 0
                                 and t["conflict"]["estimates"]["strict_position"]["mean"] > 0
                                 and t["all"]["estimates"]["change.copy"]["mean"] < 0))
    assert len(results) == 4
    return dict(results=results, seeds=seeds, passed=all(positive) if seeds == r.SEEDS else None)


def test():
    rng = np.random.default_rng(8368)
    base = np.array([[1., 0], [0, 1], [1, 0], [0, 0]])
    triad = np.stack((base, base[:, ::-1], np.ones_like(base)), axis=0)
    expected = np.stack([triad]*3)
    raw = np.stack([np.roll(triad, -j, axis=0) for j in range(3)])[None, ..., None]
    codes, fixed = recode(raw)
    assert np.array_equal(codes[0, ..., 0], expected) and np.array_equal(codes, fixed)
    validity = np.array([[1, 1], [1, 0], [0, 1], [0, 0]], bool)
    controls = dict(fallback=np.array([1., 1, 1, 0]))
    synthetic = triad[None, None, ...]
    z = policies(synthetic, base, validity, controls)
    assert z["direct_other"][0].tolist() == [1., 1., 1., 1.] and z["extra_other"][0].sum() == 1
    assert z["switch_mode"][0].tolist() == [0., 0., 0., 1.]
    g = [0, 2, 2, 1, 0]
    sample = rng.normal(size=(3, 5))
    estimates = intervals({"a": sample, "b": sample+2}, g, 1200)
    for k in ("interval", "mean", "by_seed", "fixed_seeds"):
        np.testing.assert_allclose(estimates["a"][k], Paired(g, 3, 1249, 1200).effect(sample)[k], atol=1e-9)
    print("Verified Latin-square recoding, fallback on two invalid calls and paired intervals.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        card = load(HOME/(sys.argv[1]+".json"))
        assert analyze(card) == {k: card[k] for k in ("results", "seeds", "passed")}
        print("Verified all estimates from ordered mode replies.")
