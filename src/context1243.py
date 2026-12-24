"""Paired changes in short-form replies with or without the same visible suggestions."""
from collections import defaultdict
import sys

import numpy as np

from bxproof import ROOT, load
from intervals1168 import Paired

PAIRS = dict(original=["oq", "qo"], plain=["none"], explicit=["directoq", "directqo"],
             plain_explicit=["directnone"], paraphrase=["otheroq", "otherqo"])
CONTRASTS = (("original", "plain"), ("explicit", "plain_explicit"), ("paraphrase", "original"),
             ("explicit", "original"))
MODELS = ("o37", "qwen3")
ENVS = ("arc", "csqa", "pro")
SEEDS = [119301, 119302, 119303]
FIELDS = ("short_valid", "short_correct", "valid", "correct", "readable", "success", "copy_o", "copy_q",
          "stopped", "tokens", "short_stopped", "short_tokens", "literal", "literal_correct")


def flags(array):
    y = np.asarray(array, dtype=float)
    assert y.shape == (384, len(FIELDS))
    assert np.isin(np.delete(y, [9, 11], axis=1), [0, 1]).all()
    assert np.all((y[:, 9] >= 1) & (y[:, 9] <= 256))
    np.testing.assert_array_equal(y[:, 11], np.minimum(y[:, 9], 32))
    np.testing.assert_array_equal(y[:, 10], y[:, 8]*(y[:, 9] <= 32))
    for i, j in ((1, 0), (0, 10), (0, 2), (2, 4), (4, 8), (3, 2), (3, 5), (5, 4), (6, 4), (7, 4), (1, 3)):
        assert np.all(y[:, i] <= y[:, j])
    return y


def comparison(grid, groups, sign, conflict, rep):
    seeds = sorted(grid["first"])
    assert seeds == sorted(grid["last"]) == SEEDS[:len(seeds)]
    viewdata = {}
    for role, runs in grid.items():
        if role in ("base", "equal"):
            assert sorted(runs) == [SEEDS[0]]
        z = {k: np.stack([runs[s][k] for s in sorted(runs)]) for k in runs[SEEDS[0]]}
        for key, members in PAIRS.items():
            both = np.stack([z[v] for v in members], axis=2)
            if len(members) == 2:
                np.testing.assert_array_equal(both[:, :192, 0], both[:, :192, 1])
            viewdata[role, key] = both
    by = {}
    for partition, use in (("agree", np.arange(len(sign)) < 192), ("disagree", np.arange(len(sign)) >= 192),
                           ("conflict", conflict)):
        fields = {}
        assert len(set(groups[use])) >= 2
        for (role, name), y in viewdata.items():
            y = y[:, use]
            values = {}
            for ix, field in enumerate(FIELDS):
                left = y[..., 0, ix]
                right = y[..., -1, ix]
                values[field] = (left+right)/2
                if y.shape[2] == 2 and field in ("short_valid", "short_correct", "correct", "success"):
                    values[field+"_oq"], values[field+"_qo"] = left, right
                    if partition == "conflict":
                        values[field+"_D"] = (left-right)*sign[use]
            values["cut"] = 1-values["stopped"]
            values["short_cut"] = 1-values["short_stopped"]
            fields[role, name] = values
        def summarize(rows):
            n = len(next(iter(rows.values())))
            ci = Paired(groups[use].tolist(), n, 1243, rep)
            return {k: ci.effect(v, scale=1 if k in ("tokens", "short_tokens") else 100)
                    for k, v in rows.items()}
        result = {}
        diffs = {}
        for name in PAIRS:
            f, l = fields["first", name], fields["last", name]
            delta = {k: f[k]-l[k] for k in f}
            if partition == "conflict":
                for k in ("short_valid", "short_correct", "correct", "success"):
                    if k+"_D" in delta:
                        delta[k+"_priority"] = delta[k+"_D"]/2
            diffs[name] = delta
            result[name] = dict(arms={role: summarize(fields[role, name]) for role in grid}, difference=summarize(delta))
        interactions = {}
        for left, right in CONTRASTS:
            z = {k: diffs[left][k]-diffs[right][k] for k in diffs[left] if k in diffs[right]}
            interactions[left+"-"+right] = summarize(z)
        by[partition] = dict(n=int(use.sum()), groups=len(set(groups[use])), interfaces=result, interactions=interactions)
    return dict(seeds=seeds, **by)


def analyze(card, rep=10000):
    assert card["fields"] == list(FIELDS)
    results, decisions = {}, {}
    grid = defaultdict(lambda: defaultdict(dict))
    for job, info in card["runs"].items():
        m, k, family, role = info["args"]
        s = info["seed"]
        assert m in MODELS and s == 119300+int(k) and job == info["job"] != info["verifier"]
        assert family == ("reference" if role == "base" else "sql")
        for env in ENVS:
            assert s not in grid[env, m][role]
            grid[env, m][role][s] = {key: flags(y) for key, y in info["outcomes"][env].items()}
    for m in MODELS:
        primary = []
        for env in ENVS:
            p = card["panels"][env]
            assert p["same"] == [1]*192+[0]*192
            sign = np.subtract(*np.asarray(p["correct"]).T)
            assert not np.any(sign[:192])
            data = comparison(grid[env, m], np.asarray(p["groups"]), sign, sign != 0, rep)
            results[env+"/"+m] = data
            test = data["agree"]["interactions"]["original-plain"]["short_valid"]
            print(env, m, "agreement interaction", test["mean"], test["interval"], flush=True)
            primary.append(test["interval"])
        present = all(results[env+"/"+m]["seeds"] == SEEDS for env in ENVS)
        same = all(v[0] > 0 for v in primary) or all(v[1] < 0 for v in primary)
        decisions[m] = same if present else None
    return dict(results=results, decisions=decisions)


def test():
    grid = {}
    for role in ("first", "last"):
        views = {}
        for key in sum(PAIRS.values(), []):
            m = np.zeros((384, len(FIELDS)))
            y = role == "last" or key == "none"
            m[:, [0, 1, 2, 3, 4, 5, 8, 10]] = int(y)
            m[:, 9] = 2 if y else 256
            m[:, 11] = 2 if y else 32
            views[key] = flags(m)
        grid[role] = {119301: views}
    signs = np.r_[np.zeros(192), np.ones(192)]
    v = comparison(grid, np.arange(384), signs, signs != 0, 1000)
    z = v["agree"]["interactions"]["original-plain"]
    assert z["short_valid"]["mean"] == -100. and z["short_tokens"]["mean"] == 30.
    print("Checked signs, lengths and intervals with a selective format failure.")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        block = load(ROOT/"results/program/1243"/(sys.argv[1]+".json"))
        assert analyze(block) == {k: block[k] for k in ("results", "decisions")}
        print("Checked all short and long response contrasts.")
