"""Quantify ordering, routing and robustness on complete benchmarks from public flags."""
from pathlib import Path
import os
import sys

import numpy as np

from intervals1168 import Paired
from bxproof import ROOT, load, sha, freeze
from reversals1226 import sign_pair, SQL, SPLIT, MODELS

OUT = ROOT/"results/program/1233"
PLAN = ROOT/"notes/1233_pre.md"


def policy(x, choose):
    # x is training seed x example x presentation, choose is +1 to designate OLMo.
    correct = (x[:, :, 0]+x[:, :, 1])/2
    change = (x[:, :, 0]-x[:, :, 1])/2
    robust = x.min(2)
    np.testing.assert_array_equal(robust, correct-np.abs(change))
    order = np.where(choose == 1, 0, 1)
    assert np.isin(choose, (-1, 1)).all()
    index = np.arange(len(order))
    direct = x[:, index, order]
    reverse = x[:, index, 1-order]
    assert np.array_equal(direct, correct+choose*change)
    assert np.array_equal(reverse, correct-choose*change)
    return dict(A=correct, h=change, R=robust, S=2*np.abs(change),
                preferred_first=direct, preferred_last=reverse)


def stats(a, draws):
    lo, hi = np.percentile(100*draws, [2.5, 97.5])
    return dict(mean=float(100*a.mean()), by_seed=(100*a).tolist(), interval=[float(lo), float(hi)])


def calculate(sampler, frames):
    # Evaluate the minimum of aggregate orders within fit on every bootstrap draw.
    s, n = sampler.shape
    assert all(v.shape == (s, n) and np.isfinite(v).all() for v in frames.values())
    keys = list(frames)
    data = np.stack(list(frames.values()), axis=0)
    grouped = data.reshape(-1, n) @ sampler.inc
    per = (sampler.weights @ grouped.T).reshape(len(sampler.seeds), len(keys), s)
    raw = data.mean(2)

    def record(j):
        x = raw[j]
        v = per[:, j]
        return (x, v)

    return {name: record(j) for j, name in enumerate(keys)}


def materialize(sampler, values):
    return {k: stats(x, (y*sampler.seeds).sum(1)) for k, (x, y) in values.items()}


def trial(answers, z, slices, sampler):
    arms = {k: policy(answer, z) for k, answer in answers.items()}
    a, b = arms["first"], arms["last"]
    impact = z*(a["h"]-b["h"])
    gain = dict(designated_first=a["preferred_first"]-b["preferred_first"],
                designated_last=a["preferred_last"]-b["preferred_last"],
                half_change=impact, average=a["A"]-b["A"])
    assert np.array_equal(impact, (gain["designated_first"]-gain["designated_last"])/2)
    assert np.array_equal(gain["average"], (gain["designated_first"]+gain["designated_last"])/2)
    pieces = {k: impact*m for k, m in slices.items()}
    assert np.array_equal(sum(pieces.values()), impact)
    drawing = {role+"."+k: v[k] for role, v in arms.items()
               for k in ("preferred_first", "preferred_last")}
    drawing.update(gain)
    drawing.update(pieces)
    return materialize(sampler, calculate(sampler, drawing))


def robustness(answers, solver, sampler):
    arms = {k: policy(v, np.ones(sampler.shape[1])) for k, v in answers.items()}
    table = {key+"."+k: z for key, rec in arms.items() for k, z in rec.items() if k not in ("preferred_first", "preferred_last")}
    table["solver"] = np.broadcast_to(solver, sampler.shape).astype(float)
    packed = calculate(sampler, table)
    for role in arms:
        a, draw_a = packed[role+".A"]
        h, draw_h = packed[role+".h"]
        packed[role+".F"] = (a-np.abs(h), draw_a-np.abs(draw_h))
        assert np.allclose(packed[role+".F"][0], answers[role].mean(1).min(1))
    if "equal" in arms:
        for k in ("A", "R", "S", "F"):
            a, b, c = (packed[role+"."+k] for role in ("first", "last", "equal"))
            packed["gain."+k] = tuple(z-(x+y)*.5 for x, y, z in zip(a, b, c, strict=True))
        packed["gain.fewer_switches"] = tuple(-.5*v for v in packed["gain.S"])
        for x, y, z in zip(packed["gain.R"], packed["gain.A"], packed["gain.fewer_switches"], strict=True):
            assert np.allclose(x, y+z, atol=1e-11)
        for method in ("base", "solver"):
            if method == "base" and method not in arms:
                continue
            for k in ("R", "A"):
                key = method+"."+k if method == "base" else method
                packed["equal_vs_"+method+"."+k] = tuple(x-y for x, y in zip(
                    packed["equal."+k], packed[key], strict=True))
    return materialize(sampler, packed)


def in_domain(env, d, flags, strict, draws):
    info = d["panels"][env]
    _, conflict, groups = sign_pair(info, env)
    sql = env in SQL
    if sql:
        wins, valid = [np.asarray([info["proposals"][m][k] for m in MODELS], dtype=int).T
                       for k in ("correct", "valid")]
    else:
        wins, valid = [np.asarray(info[k], dtype=int) for k in ("correct", "numeric")]
    assert len(wins) == flags["n"] == len(groups) and (wins <= valid).all()
    viable = np.where((valid[:, 0] == 1) & (valid[:, 1] == 0), 1, -1)
    only = wins.sum(1) == 1
    slices = dict(conflict=np.isin(np.arange(len(wins)), conflict),
                  missing_winner_pair=only & ~np.isin(np.arange(len(wins)), conflict),
                  both_correct=wins.sum(1) == 2, neither=wins.sum(1) == 0)
    assert (sum(slices.values()) == 1).all()
    selections = dict(olmo=np.ones(len(wins)), qwen=-np.ones(len(wins)), viable=viable,
                      shorter=2*np.asarray(flags["olmo_shorter_or_tied"])-1)
    grid = {}
    for job, r in d["runs"].items():
        assert r["job"] == job != r["verifier"]
        k, _, role = r["args"]
        scores = np.asarray(r["outcomes"][env])[:, :, 4 if strict else 0 if sql else 9].astype(float)
        assert scores.shape == wins.shape and np.isin(scores, [0, 1]).all()
        assert (k, role, r["seed"]) not in grid
        grid[k, role, r["seed"]] = scores
    base = dict(olmo=wins[:, 0], qwen=wins[:, 1], either=wins.max(1),
                fallback=np.where(viable == 1, wins[:, 0], wins[:, 1]))
    baseline = {k: float(100*v.mean()) for k, v in base.items()}
    views = {k: dict(olmo=int((z == 1).sum()), direct=float(100*np.where(z == 1, wins[:, 0], wins[:, 1]).mean()))
             for k, z in selections.items()}
    result = {}
    for m in MODELS:
        if not any(k == m for k, _, _ in grid):
            continue
        seeds = sorted(k for learner, role, k in grid if learner == m and role == "first")
        assert seeds
        calc = Paired(groups.tolist(), len(seeds), 1233, draws)
        answers = {}
        for label in ("first", "last", "equal", "base"):
            keys = sorted(k for learner, role, k in grid if learner == m and role == label)
            if not keys:
                assert label in ("equal", "base")
                continue
            ids = [keys[0]]*len(seeds) if label == "base" else keys
            assert len(ids) == len(seeds) and (len(keys) == 1 if label == "base" else keys == seeds)
            answers[label] = np.stack([grid[m, label, s] for s in ids])
        robust = robustness(answers, base["qwen"], calc)
        if strict:
            # The solver and route populations are defined using ordinary correctness.
            # The strict sensitivity is only for the reader and retains the same inputs.
            robust = {k: v for k, v in robust.items() if "solver" not in k}
        else:
            card = d["results"][env+"/"+m] if sql else d["complete_math"][env+"/"+m]["all"]
            if "equal" in answers:
                assert np.isclose(robust["gain.F"]["mean"], card["floor_gain"]["mean"])
                assert np.isclose(robust["gain.A"]["mean"], card["average_gain"]["mean"])
        policies = {name: trial(answers, z, slices, calc) for name, z in selections.items()}
        assert np.isclose(policies["olmo"]["half_change"]["mean"], -policies["qwen"]["half_change"]["mean"])
        result[m] = dict(robustness=robust, policies=policies, seeds=seeds)
        print(env, m, "strict" if strict else "standard", seeds,
              {k: round(v["mean"], 3) for k, v in robust.items() if k.startswith("gain.")}, flush=True)
    return dict(n=len(wins), counts={k: int(np.sum(v)) for k, v in slices.items()},
                results=result, direct=baseline, choices=views)


def run(study, version):
    lengthfile = OUT/"lengths.json"
    card = load(lengthfile)
    assert load(OUT/"checked.json")["receipt"] == sha(lengthfile)
    data = ROOT/"results/program"/str(study)/(version+".json")
    d = load(data)
    assert d["views"] == ["oq", "qo"] and d["math"][9] == "raw" and d["sql"][0] == "success"
    results = {}
    for env in SQL if study == 1219 else SPLIT:
        results[env] = {key: in_domain(env, d, card["data"][env], value, 10000)
                        for key, value in [("primary", False), ("strict", True)]}
    inputs = [data, PLAN, lengthfile, OUT/"checked.json", Path(__file__), ROOT/"src/intervals1168.py",
              ROOT/"src/reversals1226.py", ROOT/"src/bxproof.py"]
    freeze(OUT/(str(study)+"_"+version+".json"), dict(results=results, draws=10000,
           sources={str(k.relative_to(ROOT)): sha(k) for k in inputs}, job=os.environ.get("SLURM_JOB_ID")))


def test():
    common = np.array([[[1, 0], [1, 0], [0, 1], [0, 1]], [[1, 1], [0, 0], [1, 1], [0, 0]]], float)
    y = dict(first=common, last=common[:, :, ::-1], equal=np.ones_like(common))
    s = Paired([1, 1, 2, 3], 2, 1233, 1000)
    out = robustness(y, np.ones(4), s)
    assert out["first.F"]["mean"] == 50 and out["first.R"]["mean"] == 25
    assert out["gain.R"]["mean"] == 75 and out["gain.fewer_switches"]["mean"] == 25
    z = trial(y, np.array([1, 1, -1, -1]), dict(all=np.ones(4)), s)
    assert z["half_change"]["mean"] == 50 and z["average"]["mean"] == 0
    print("Verified conditional and global orders on opposite directions and paired seeds.")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        assert int(sys.argv[1]) in (1219, 1220)
        run(int(sys.argv[1]), sys.argv[2])
