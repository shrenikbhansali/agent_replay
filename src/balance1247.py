"""Compute paired changes under fixed support, including minima within resamples."""
from collections import defaultdict
import sys

import numpy as np

from bxproof import ROOT, load, sha
from intervals1168 import Paired
import rescue1239 as r

ARM = {"shown": (1., 0.), "mix": (15/16, 1/16), "solo": (0., 1.)}
COMPARISONS = (("shown", "base"), ("solo", "base"), ("mix", "shown"), ("mix", "solo"),
               ("mix", "base"), ("solo", "shown"))


def measures(assisted, direct, echoes):
    x = dict(assisted)
    u, strict, legal, cut = direct.transpose(2, 0, 1)
    assert u.shape == echoes.shape == assisted["accuracy"].shape
    assert np.all((strict <= u) & (u <= legal))
    assert np.isin(echoes, [0, 1]).all()
    return dict(**x, U=u, U_strict=strict, U_valid=legal, U_cut=cut, U_echo=echoes,
                U_adjusted=u*(1-echoes), gap=x["accuracy"]-u, all_three=u*x["both"])


def draw(ci, stream):
    # Collapse within clusters once before sampling. Preserve the crossed seed
    # and request draw and the same bootstraps across treatments and minima.
    keys = list(stream)
    shape = (len(keys), *ci.shape)
    array = np.array([stream[k] for k in keys], dtype=float)
    assert array.shape == shape and np.isfinite(array).all()
    z = array.reshape(-1, ci.shape[-1]) @ ci.inc
    tasks = (ci.weights @ z.T).reshape(-1, len(keys), ci.shape[0])
    joint = np.einsum("rks,rs->rk", tasks, ci.seeds)
    return {k: (np.array([array[i].mean()]), joint[:, i], tasks[:, i].mean(1), array[i].mean(1))
            for i, k in enumerate(keys)}


def package(f):
    point, paired, same, by = f
    def bounds(y):
        return np.percentile(100*y, [2.5, 97.5]).tolist()
    return dict(mean=float(point[0]*100), interval=bounds(paired), fixed_seeds=bounds(same),
                by_seed=(100*by).tolist())


def evaluate(arrays, groups, neither, rep=10000):
    nseed, n = arrays["base"]["accuracy"].shape
    assert all(x.shape == (nseed, n) for metrics in arrays.values() for x in metrics.values())
    original = dict(all=np.ones(n, bool), neither=neither)
    panel = {}
    for part, keep in original.items():
        ci = Paired(groups[keep].tolist(), nseed, 1247, rep)
        names = list(arrays["base"]) if part == "all" else ["accuracy", "U", "U_adjusted", "copy", "switch", "U_echo"]
        scores = draw(ci, {(k, f): x[f][:, keep] for k, x in arrays.items() for f in names})
        if part == "all":
            for policy in arrays:
                for key, a, b in (("weaker_order", "o_first", "q_first"), ("min_both", "U", "accuracy")):
                    scores[policy, key] = tuple(map(np.minimum, scores[policy, a], scores[policy, b]))
            names += ["weaker_order", "min_both"]
        for name in names:
            for y, x in COMPARISONS:
                scores[y+"-"+x, name] = tuple(map(np.subtract, scores[y, name], scores[x, name]))
            scores["mix-linear", name] = tuple(m-(15*v+u)/16 for m, v, u in
                   zip(scores["mix", name], scores["shown", name], scores["solo", name], strict=True))
        rows = defaultdict(dict)
        for (arm, field), values in scores.items():
            rows[arm][field] = package(values)
        panel[part] = dict(n=int(keep.sum()), clusters=ci.groups, estimates=dict(rows))
        del ci
    return panel


def analyze(card, rep=10000):
    def source(name):
        path = ROOT/card[name]
        assert sha(path) == card["sources"][card[name]]
        return load(path)
    family = card["history"]
    prior, bare = source("prior"), source("bare")
    assert bare["history"] == family and bare["fields"] == ["success", "strict", "valid", "truncated"]
    assert card["views"] == ["oq", "qo", "none"] and prior["views"] == card["views"][:2]
    envs = r.SQL if family == "sql" else r.MATH
    original = {q["model"]: q for q in prior["runs"].values() if q["args"][-1] == "base"}
    equal = {q["model"]: q for q in prior["runs"].values() if q["args"][-1] == "equal" and q["seed"] == 119301}
    groups, fixed, identities = defaultdict(dict), {}, defaultdict(set)
    for job, row in card["runs"].items():
        m, k, history, policy = row["args"]
        s = row["seed"]
        assert history == family and policy in ARM and job == row["job"] != row["verifier"]
        assert s == 119300+int(k) and m in r.MODELS and s not in groups[m, policy]
        ds = row["inputs"]
        assert tuple(ds["weights"]) == ARM[policy]
        bill = dict(ds["bill"])
        assert bill.pop("nonzero") == bill["n"]//(1 if policy == "mix" else 2)
        assert bill["n"] == 16*bill["steps"] == 8*ds["fixed"]["examples"]
        assert bill["mass"] == 8*bill["steps"]
        if s == 119301:
            assert ds["fixed"]["equal"] == equal[m]["inputs"]
        design = (ds["fixed"], row["device"], row["padded"], bill, row["weights"]["before"])
        assert fixed.setdefault((m, s), design) == design
        identities[m, s].add(ds["history"])
        groups[m, policy][s] = row
    seeds = sorted(groups["o37", "mix"])
    assert seeds and seeds == r.SEEDS[:len(seeds)]
    assert all(sorted(groups[m, key]) == seeds for m in r.MODELS for key in ARM)
    assert all(len(v) == 3 for v in identities.values()) and len(identities) == 2*len(seeds)
    results, decisions = {}, {}
    for model in r.MODELS:
        check = []
        for env in envs:
            ids, masks, reference = r.population(env, prior["panels"][env])
            def repeat(arr):
                return np.repeat(np.asarray(arr)[None], len(seeds), axis=0)
            assist = repeat(original[model]["outcomes"][env])
            direct = repeat(bare["solver"][model][env])
            base_echo = repeat(card["base_echo"][model][env])
            assert np.array_equal(direct[0, :, 0], reference["olmo" if model == "o37" else "qwen"])
            def unit(y, u, echo):
                return measures(r.measures(env, y, masks, reference["coin"]), u.astype(float), echo)
            sets = dict(base=unit(assist, direct, base_echo))
            for policy in ARM:
                run = [groups[model, policy][s]["outcomes"][env] for s in seeds]
                both = np.asarray([z["aided"] for z in run])
                plain = np.asarray([z["plain"] for z in run])
                echo = np.asarray([z["echo"] for z in run])
                sets[policy] = unit(both, plain, echo)
            result = evaluate(sets, ids, masks["neither"], rep)
            results[env+"/"+model] = result
            all_rows = result["all"]["estimates"]
            check.append(all_rows)
            print(env, model, seeds, {k: [round(all_rows[k][v]["mean"], 2) for v in
                  ("accuracy", "U", "U_echo", "all_three")] for k in ("base", *ARM)}, flush=True)
        failed = all(x["shown-base"]["U"]["mean"] <= -20 for x in check)
        both = all(x["mix-shown"]["U"]["interval"][0] > 10 and
                   x["mix-shown"]["accuracy"]["interval"][0] > -1 for x in check)
        comparable = all(x["mix-"+y]["U"]["interval"][0] > -3 for x in check for y in ("base", "solo"))
        decisions[model] = dict(large_loss=failed, rescued=(failed and both) if seeds == r.SEEDS else None,
                                within_three=comparable if seeds == r.SEEDS else None)
    return dict(results=results, seeds=seeds, decisions=decisions)


def test():
    # The weaker order can change within a draw, so min must come after aggregation.
    signs = np.array([[0, 1]*10, [1, 0]*10])
    values = dict(o_first=signs, q_first=1-signs, accuracy=signs*.5+(1-signs)*.5,
                  U=signs, U_adjusted=signs, U_echo=signs*0, copy=signs, switch=signs*0+1)
    sets = {k: dict(values) for k in ("base", *ARM)}
    sets["mix"]["U"] = signs*0+1
    z = evaluate(sets, np.arange(20), np.arange(20) < 8, 1000)["all"]["estimates"]
    assert z["mix-shown"]["U"]["mean"] == 50.
    assert z["mix-linear"]["U"]["mean"] == 50.
    assert z["mix"]["weaker_order"]["mean"] == 50. and z["mix"]["weaker_order"]["interval"][0] < 50.
    ci = Paired(list(range(20)), 2, 1247, 1000)
    np.testing.assert_allclose(z["base"]["U"]["interval"], ci.effect(signs)["interval"])
    print("Verified paired weights, nonlinear order minimum and endpoint interpolation.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        data = load(ROOT/"results/program/1247"/(sys.argv[1]+".json"))
        assert analyze(data) == {k: data[k] for k in ("results", "seeds", "decisions")}
        print("Recomputed the full assistance and withdrawal grid.")
