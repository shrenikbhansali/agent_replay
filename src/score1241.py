"""Reconstruct the three-answer treatment, repair, double-success and full-task comparisons."""
from collections import defaultdict
import sys

import numpy as np

import rescue1239 as r
from bxproof import ROOT, load, sha

POLICIES = ("visible", "hidden", "independent")
CREDIT = {"visible": [3, 3, 0], "hidden": [0, 0, 6], "independent": [2, 2, 2]}


def algebra():
    import itertools
    matrices = []
    for policy in POLICIES:
        weights = CREDIT[policy]
        matrix = np.asarray([[weights[triple.index(k)] for k in range(3)]
                             for triple in itertools.permutations(range(3))])
        assert matrix.shape == (6, 3)
        assert np.all(matrix.sum(0) == 12) and np.all(matrix.sum(1) == 6)
        matrices.append(matrix)
    assert np.array_equal(2*matrices[0]+matrices[1], 3*matrices[2])


def grids(data, prior, enrollment):
    algebra()
    family = data["history"]
    envs = set(r.SQL if family == "sql" else r.MATH)
    assert data["views"] == prior["views"] == ["oq", "qo"]
    assert data["sql"] == prior["sql"] and data["math"] == prior["math"]
    assert data["panels"] == {k: prior["panels"][k] for k in envs}
    original = {v["model"]: v for v in prior["runs"].values() if v["args"][-1] == "base"}
    grid, constants, distinct = defaultdict(dict), {}, defaultdict(set)
    panel = enrollment["families"][family]
    assert panel["selected"] == min(512, panel["eligible"])
    assert enrollment["weights"] == CREDIT
    for row in data["runs"].values():
        model, k, kind, role = row["args"]
        seed = row["seed"]
        assert role in POLICIES and seed == 119300+int(k) and family == kind and model in original
        start, end = (row["weights"][key] for key in ("before", "after"))
        if seed == r.SEEDS[0]:
            assert original[model]["weights"]["before"] == start
        assert start != end
        info = row["inputs"]
        fixed = info["fixed"]
        assert fixed["enrollment"] == panel and fixed["family"] == family
        assert info["weights"] == CREDIT[role] and info["policy"] == role
        assert fixed["steps"] == fixed["counts"]["steps"] == panel["selected"]
        assert fixed["counts"]["n"] == 18*fixed["steps"] and fixed["counts"]["mass"] == 36*fixed["steps"]
        assert info["nonzero"] == 6*sum(k > 0 for k in CREDIT[role])*fixed["steps"]
        entries = {(model, seed): [fixed, start, row["padded"], row["device"]],
                   ("paired", seed): fixed["order"], (model, "constant"): fixed["tokenized"]}
        for key, val in entries.items():
            assert constants.setdefault(key, val) == val
        assert info["history"] not in distinct[model, seed]
        distinct[model, seed].add(info["history"])
        assert set(row["outcomes"]) == set(row["population"]) == envs
        for env, y in row["outcomes"].items():
            base = original[model]
            assert row["population"][env] == base["population"][env]
            field = "inputs" if env in r.SQL else "prompts"
            for view in data["views"]:
                name = env+"_"+view
                assert base["score"][name][field] == row["score"][name][field]
            assert seed not in grid[model, env, role]
            grid[model, env, role][seed] = np.asarray(y)
    assert grid
    return grid, original


def evaluate(data, rep=10000):
    cards = []
    for key in ("parent", "enrollment"):
        file = ROOT/data[key]
        assert sha(file) == data["sources"][data[key]]
        cards.append(load(file))
    grid, original = grids(data, *cards)
    result = {}
    for model, env in sorted({k[:2] for k in grid}):
        part = {role: by_seed for (m, domain, role), by_seed in grid.items() if m == model and domain == env}
        assert "visible" in part and "hidden" in part
        seeds = sorted(part["visible"])
        assert seeds and all(sorted(rows) == seeds for rows in part.values())
        arms = {key: np.stack([values[s] for s in seeds]) for key, values in part.items()}
        arms["base"] = np.repeat(np.asarray(original[model]["outcomes"][env])[None], len(seeds), axis=0)
        contrasts = [("hidden", "visible"), ("visible", "base"), ("hidden", "base")]
        if "independent" in arms:
            contrasts.extend(("independent", k) for k in ("visible", "hidden", "base"))
        cell = r.evaluate(env, data["panels"][env], arms, contrasts, 1241, rep)
        res = cell["estimates"]
        key = env+"/"+model
        result[key] = dict(**cell, seeds=seeds)
        print(key, seeds, "repair", res["hidden-visible"]["neither"]["accuracy"], flush=True)
        for label in arms:
            print(label, "full", *[round(res[label]["all"][f]["mean"], 3)
                  for f in ("accuracy", "copy", "rescue", "single_gain", "spoiled", "valid")], flush=True)
    decisions = {}
    if len(result) == 4 and all(v["seeds"] == r.SEEDS for v in result.values()):
        cells = [v["estimates"] for v in result.values()]
        decisions["repair"] = all(
            g["hidden-visible"]["neither"]["accuracy"]["interval"][0] > 0 and
            g["hidden-visible"]["all"]["copy"]["mean"] < 0 and
            g["hidden-visible"]["usable"]["accuracy"]["mean"] > 0 for g in cells)
        if all("independent" in g for g in cells):
            decisions["beats_visible"] = all(g["independent-visible"]["all"]["accuracy"]["interval"][0] > 0
                                             for g in cells)
            decisions["retains_base"] = all(g["independent-base"]["all"]["accuracy"]["interval"][0] > -1
                                            for g in cells)
    return dict(results=result, decisions=decisions)


if __name__ == "__main__":
    algebra()
    if sys.argv[1] == "test":
        print("Verified all six prompt weights, three target marginals and the loss identity.")
    else:
        data = load(ROOT/"results/program/1241"/(sys.argv[1]+".json"))
        assert evaluate(data) == {k: data[k] for k in ("results", "decisions")}
        print("Verified all three-answer comparisons.")
