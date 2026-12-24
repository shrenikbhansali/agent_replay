"""Decompose assisted success into repair, arbitration, and losses on double successes."""
from collections import defaultdict
from pathlib import Path
import os
import sys

import numpy as np

from bxproof import ROOT, sha, load, freeze
from intervals1168 import Paired

OUT = ROOT/"results/program/1239"
PLAN = ROOT/"notes/1239_pre.md"
MODELS = ("o37", "qwen3")
SQL = ("spider", "bird")
MATH = ("gsm", "svamp")
N = dict(spider=1034, bird=1534, gsm=1319, svamp=1000)
SEEDS = [119301, 119302, 119303]


def population(env, panel):
    if env in SQL:
        wins, valid = [np.array([panel["proposals"][m][k] for m in MODELS], int).T
                       for k in ("correct", "valid")]
        clusters = np.asarray(panel["groups"])
        scorable = np.asarray(panel["scorable"], bool)
    else:
        wins, valid = [np.asarray(panel[k], int) for k in ("correct", "numeric")]
        clusters = np.arange(len(valid))
        scorable = np.ones(len(valid), bool)
    assert wins.shape == valid.shape == (N[env], 2) and (wins <= valid).all()
    total = wins.sum(1)
    assert not np.any(total[~scorable])
    masks = dict(neither=total == 0, single=total == 1, double=total == 2,
                 usable=(total == 0) & scorable & valid.all(1))
    fallback = np.where(valid[:, 0] > valid[:, 1], wins[:, 0], wins[:, 1])
    ref = dict(olmo=wins[:, 0], qwen=wins[:, 1], fallback=fallback, union=wins.max(axis=1), coin=total/2)
    return clusters, masks, ref


def measures(env, data, masks, random):
    math = env in MATH
    assert data.ndim == 4 and data.shape[1:] == (len(random), 2, 12 if math else 8)
    outcome = data[..., 9 if math else 0]
    copied = (data[..., 10:12] if math else data[..., 1:3]).max(axis=3)
    assert np.all((copied*outcome)[:, masks["neither"]] == 0)
    assert np.isin(outcome, (0, 1)).all()
    score = outcome.mean(axis=2)
    change = np.abs(outcome[..., 1]-outcome[..., 0])
    valid = data[..., 5 if math else 3].mean(2)
    strict = data[..., 4].mean(2)
    assert np.all(score <= valid)
    rescue = score*masks["neither"]
    choose = (score-.5)*masks["single"]
    spoil = (1-score)*masks["double"]
    assert np.array_equal(score, random+rescue+choose-spoil)
    assert np.array_equal(score-change/2, outcome.min(axis=2))
    return dict(accuracy=score, copy=copied.mean(2), switch=change, both=outcome.min(axis=2),
                novel_success=((1-copied)*outcome).mean(2), rescue=rescue, single_gain=choose, spoiled=spoil,
                strict=strict, valid=valid, cut=data[..., 8 if math else 6].mean(2),
                o_first=outcome[..., 0], q_first=outcome[..., 1])


def evaluate(env, panel, arrays, contrasts, random=1239, rep=10000):
    groups, masks, reference = population(env, panel)
    count = {v.shape[0] for v in arrays.values()}
    assert len(count) == 1
    nseed = count.pop()
    measures_by_arm = {key: measures(env, a, masks, reference["coin"]) for key, a in arrays.items()}
    tests = {a+"-"+b: {k: v-measures_by_arm[b][k] for k, v in measures_by_arm[a].items()}
             for a, b in contrasts}
    combined = {**measures_by_arm, **tests}
    for label in tests:
        vals = combined[label]
        assert np.array_equal(vals["accuracy"], vals["rescue"]+vals["single_gain"]-vals["spoiled"])
    estimates = {key: {} for key in combined}
    groupsizes = {}
    for pop, keep in dict(all=np.ones(len(groups), bool), **masks).items():
        use = groups[keep]
        groupsizes[pop] = dict(n=int(keep.sum()), clusters=len(np.unique(use)))
        if len(np.unique(use)) < 2:
            continue
        calc = Paired(use.tolist(), nseed, random, rep)
        for key, values in combined.items():
            names = list(values) if pop == "all" else ["accuracy", "copy", "both", "strict", "valid", "cut"]
            estimates[key][pop] = {name: calc.effect(values[name][:, keep]) for name in names}
        del calc
    for key, result in estimates.items():
        row = result["all"]
        expected = 0 if key in tests else float(reference["coin"].mean()*100)
        assert abs(row["accuracy"]["mean"]-expected-row["rescue"]["mean"]-
                   row["single_gain"]["mean"]+row["spoiled"]["mean"]) < 1e-8
    return dict(estimates=estimates, counts=groupsizes, baselines={k: float(v.mean()*100) for k, v in reference.items()})


def analyze(card, envs, rep=10000):
    assert card["views"] == ["oq", "qo"]
    assert card["sql"][:5] == card["math"][:5] == ["success", "match_o", "match_q", "valid", "strict"]
    assert card["math"][9:] == ["raw", "copy_o", "copy_q"]
    runs = defaultdict(dict)
    for row in card["runs"].values():
        model, s, policy = row["args"]
        seed = int(s)+119300
        assert seed == row["seed"] and model in MODELS and seed not in runs[model, policy]
        assert row["job"] != row["verifier"]
        runs[model, policy][seed] = row["outcomes"]
    result = {}
    for model in MODELS:
        seeds = sorted(runs[model, "first"])
        assert seeds and sorted(runs[model, "base"]) == SEEDS[:1]
        for env in envs:
            arms = {}
            for arm in ("first", "last", "equal", "base"):
                rows = runs[model, arm]
                assert arm == "base" or sorted(rows) == seeds
                arms[arm] = np.stack([rows[119301 if arm == "base" else seed][env] for seed in seeds])
            contrasts = [(arm, "base") for arm in arms if arm != "base"]+[("first", "last")]
            cell = evaluate(env, card["panels"][env], arms, contrasts, rep=rep)
            result[env+"/"+model] = dict(**cell, seeds=seeds)
            est = cell["estimates"]
            for label in arms:
                given = (card["results"][env+"/"+model]["arms"][label]["overall"] if env in SQL
                         else card["complete_math"][env+"/"+model]["all"]["arms"][label])
                assert abs(est[label]["all"]["accuracy"]["mean"]-given["average"]["mean"]) < 1e-8
            print(env, model, "rescues", cell["counts"]["neither"]["n"],
                  [round(est[a0]["neither"]["accuracy"]["mean"], 3) for a0 in arms], flush=True)
    return result


def report(study, version):
    parent = ROOT/"results/program"/str(study)/(version+".json")
    results = analyze(load(parent), {1219: SQL, 1220: MATH}[study])
    paths = (parent, PLAN, Path(__file__), ROOT/"src/bxproof.py", ROOT/"src/intervals1168.py")
    freeze(OUT/(str(study)+"_"+version+".json"), dict(results=results, job=os.environ["SLURM_JOB_ID"],
           sources={str(p.relative_to(ROOT)):sha(p) for p in paths}))


def test():
    rng = np.random.default_rng(1239)
    win = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]*3)
    n = len(win)
    masks = dict(neither=win.sum(1) == 0, single=win.sum(1) == 1, double=win.sum(1) == 2)
    for math in (True, False):
        y = np.zeros((2, n, 2, 12 if math else 8), int)
        y[..., 9 if math else 0] = rng.integers(0, 2, size=(2, n, 2))
        y[..., 5 if math else 3] = 1
        ref = win.mean(1)
        s = measures("gsm" if math else "bird", y, masks, ref)
        np.testing.assert_array_equal(s["accuracy"]-ref, s["rescue"]+s["single_gain"]-s["spoiled"])
        np.testing.assert_array_equal(s["novel_success"], s["accuracy"])
    print("Paired flag and partition identities checked.")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(int(sys.argv[1]), sys.argv[2])
