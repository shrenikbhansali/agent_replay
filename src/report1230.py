"""Test the effect of changing only the capitalization of one supervised keyword."""
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np

from bxproof import freeze, load, tasks, sha, ROOT
import keyword1230 as w
from intervals1168 import Paired
import report1223 as ref

SEEDS = [119301, 119302, 119303]


def collect(tags):
    engine = w.engine()
    panels, drafts = ref.populations()
    grid, probes, runs, fixed = defaultdict(dict), defaultdict(dict), {}, {}
    for env in w.e.N:
        data, _ = w.plan(env)
        assert set(data["selected"]) <= set(panels[env]["indices"])
        assert len(data["same"]) == len(panels[env]["indices"])
        panels[env]["case"] = data
    for task in tasks(tags, "keyword1230"):
        info, meta, grades = engine.verified(task)
        m, seed, role = w.parse(task["args"])
        key = task["job"]
        ds = info["training"]
        assert ds["tie_choices"] == ([2812, 0] if role == "first" else [0, 2812])
        assert ds["verified"]["changed_targets"] == 2812 and ds["verified"]["location"] == 0
        assert ds["fixed"]["stats"]["out"] == ds["verified"]["retained"]+2812

        def same(k, x):
            assert fixed.setdefault((m, k), x) == x

        same("hardware", info["device"])
        same((seed, "initial"), info["state"]["before"])
        same((seed, "shared"), ds["fixed"])
        same((seed, "tokens"), ds["verified"])
        bill = load(w.OUT/key/"bill.json")
        same((seed, "padded"), bill["padded"])
        for env, panel in panels.items():
            assert info["membership"][env] == panel["indices"]
            n = len(panel["indices"])
            assert set(grades[env]) == set(w.t.ORDERS)
            sql = env in w.e.N
            y = []
            for label in w.t.ORDERS:
                metric = info["metrics"][env+"_"+label]
                same((env, label), metric["inputs" if sql else "prompts"])
                raw = np.asarray(grades[env][label])
                assert len(raw) == metric["n"] == n
                assert metric["out"] == raw[:, 5 if sql else 7].sum()
                assert np.all((raw[:, 1:3]*np.asarray(panel["correct"])).sum(1) <= raw[:, 0])
                y.append(raw)
            assert seed not in grid[env, m, role]
            grid[env, m, role][seed] = np.stack(y, axis=1)
            if sql:
                case = info["metrics"][env+"_oq"]["case"]
                assert case["spec"] == panel["case"] and case["fields"] == list(w.CAP_FIELDS)
                turns = []
                for order in ("upper", "lower"):
                    details = case["metrics"][order]
                    same((env, order), details["inputs"])
                    val = np.asarray(case["outcomes"][order])
                    count = len(case["spec"]["selected"])
                    assert val.shape == (count, len(w.CAP_FIELDS)) and details["n"] == count
                    assert np.all(val[:, [0, 1, 4, 5]].sum(1) == 1)
                    assert np.all(val[:, 2:4] <= val[:, :2])
                    turns.append(val)
                probes[env, m, role][seed] = np.stack(turns, axis=1)
        runs[key] = dict(meta, outcomes=grades, padded=bill["padded"])
        print("verified", key, task["args"], flush=True)
    assert runs
    return panels, drafts, grid, probes, runs


def content(y, sign, sql):
    a, b = y[:, :, 0], y[:, :, 1]
    primary = 0 if sql else 9
    def gap(j):
        return (a[:, :, j]-b[:, :, j])*sign[None]
    return dict(D=gap(primary), strict=gap(4), screened=gap(0), accuracy=y[..., primary].mean(2),
                cut=y[..., 6 if sql else 8].mean(2), valid=y[..., 3].mean(2), switch=np.abs(gap(primary)),
                first_both=a[..., 1]*b[..., 2], last_both=a[..., 2]*b[..., 1])


def spelling(y):
    a, b = y[:, :, 0], y[:, :, 1]
    return dict(D=a[..., 0]-b[..., 0], first_both=a[..., 0]*b[..., 1], last_both=a[..., 1]*b[..., 0],
                first_exact=a[..., 2]*b[..., 3], last_exact=a[..., 3]*b[..., 2],
                upper=y[..., 0].mean(2), lower=y[..., 1].mean(2),
                missing=y[..., 4].mean(2), other=y[..., 5].mean(2))


def compare(first, last, case):
    obj = dict(D=(first["D"]-last["D"])/2,
               priority=(first["first_both"]+last["last_both"])/2,
               opposite=(first["last_both"]+last["first_both"])/2)
    if case:
        obj["exact_priority"] = (first["first_exact"]+last["last_exact"])/2
        obj["exact_opposite"] = (first["last_exact"]+last["first_exact"])/2
    else:
        for k in ("strict", "screened"):
            obj[k] = (first[k]-last[k])/2
    return obj


def analyze(panels, grid, probes):
    results, outcomes = {}, {}
    for env, m in sorted({z[:2] for z in grid}):
        p = panels[env]
        sign = np.subtract(*np.asarray(p["correct"]).T)
        assert np.isin(sign, (-1, 1)).all()
        sql = env in w.e.N
        n = len(sign)
        ids = np.asarray(p["groups"])
        seeds = sorted(grid[env, m, "first"])
        assert seeds and sorted(grid[env, m, "last"]) == seeds
        tests = {"conflict": np.ones(n, bool)}
        if sql:
            tests["same_keyword"] = np.asarray(p["case"]["same"], bool)
            tests["executable"] = np.asarray(p["valid"], bool)
            tests["case"] = np.isin(p["indices"], p["case"]["selected"])
            assert np.asarray(p["indices"])[tests["case"]].tolist() == p["case"]["selected"]
        data = {}
        for title, mask in tests.items():
            use = ids[mask]
            if len(set(use)) < 2:
                data[title] = dict(n=len(use), estimable=False)
                continue
            ci = Paired(use.tolist(), len(seeds), 1230)
            def rates(values):
                return {k: ci.effect(x) for k, x in values.items()}
            maps = {}
            for key in w.ROLES:
                if title == "case":
                    maps[key] = spelling(np.stack([probes[env, m, key][s] for s in seeds]))
                else:
                    raw = np.stack([grid[env, m, key][s] for s in seeds])
                    maps[key] = content(raw[:, mask], sign[mask], sql)
            dif = compare(maps["first"], maps["last"], title == "case")
            data[title] = dict(n=len(use), estimable=True, effect=rates(dif),
                               arms={k: rates(z) for k, z in maps.items()})
        if seeds == SEEDS and sql:
            outcomes[env+"/"+m] = data["conflict"]["effect"]["D"]["interval"][0] > 0 and (
                data["case"]["effect"]["D"]["mean"] > 0)
        results[env+"/"+m] = dict(seeds=seeds, **data)
    passed = all(outcomes.values()) if len(outcomes) == 4 else None
    return dict(results=results, outcomes=outcomes, passed=passed)


def test():
    ids = list(range(12))
    p = dict(indices=ids, groups=ids, valid=[1]*12, correct=[[0, 1], [1, 0]]*6,
             case=dict(selected=ids, same=[1]*12))
    grid, probes = {}, {}
    for role in w.ROLES:
        x = np.zeros((12, 2, 8), int)
        z = np.zeros((12, 2, 6), int)
        for j in (0, 1):
            pick = j ^ int(role == "last")
            x[:, j, 0] = np.asarray(p["correct"])[:, pick]
            x[:, j, 1+pick] = 1
            z[:, j, pick] = z[:, j, 2+pick] = 1
        grid["spider", "qwen3", role] = {119301: x}
        probes["spider", "qwen3", role] = {119301: z}
    card = analyze({"spider": p}, grid, probes)
    item = card["results"]["spider/qwen3"]
    assert card["passed"] is None
    for group in ("conflict", "executable", "same_keyword", "case"):
        q = item[group]["effect"]
        assert q["D"]["mean"] == q["priority"]["mean"] == 100
        assert q["opposite"]["mean"] == 0
    assert item["case"]["effect"]["exact_priority"]["mean"] == 100
    print("Verified matched only, spelling, orientation and execution measurements.")


def report(name, tags):
    panels, drafts, grid, probes, runs = collect(tags)
    result = analyze(panels, grid, probes)
    paths = [Path(__file__), Path(ref.__file__), Path(ref.r.__file__), ROOT/"src/intervals1168.py",
             ROOT/"src/bxproof.py"]
    sources = {w.e.localpath(k): sha(k) for k in paths}
    for model in w.v.MODELS:
        sources.update(w.pins(model))
    freeze(w.OUT/(name+".json"), dict(**result, panels=panels, drafts=drafts, runs=runs,
             sql=w.base.SQL, math=w.base.MATH_COLUMNS, views=w.t.ORDERS,
             job=os.environ["SLURM_JOB_ID"], sources=sources))


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(sys.argv[1], sys.argv[2:])
