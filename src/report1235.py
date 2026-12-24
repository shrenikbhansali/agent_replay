"""Paired tests of text versus letter proposals, with matched training and solver choices."""
from collections import defaultdict
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

import text1235 as z
import textfree1236 as u
import report1224 as base
import report1229 as free
from bxproof import freeze, load, ROOT, sha, tasks
from decide1224 import e, hx

TYPES = {1235: (1225, z), 1236: (1229, u)}
EXPECTED = {"arc": 190, "csqa": 252, "pro": 3441}
ORDERS = ("oq", "qo")


def collect(study, tags):
    if study == 1235:
        return base.collect(tags, z.engine(), "text1235")
    assert study == 1236
    spec = importlib.util.spec_from_file_location("free_offers", Path(free.__file__))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def submissions(keys, expected):
        assert expected == "free1229"
        return tasks(keys, "textfree1236")
    module.tasks = submissions
    module.w = u.reader()
    module.w.engine = u.engine
    return module.collect(tags)


def enrollment(panels, runs, study):
    topics = z.c.questions()
    bank = z.engine().bank()
    for env, panel in panels.items():
        pairs = list(zip(*(bank[env][m] for m in base.MODELS), strict=True))
        flags = [z.clean(q, pair) for q, pair in zip(topics[env], pairs, strict=True)]
        mask = np.sum(panel["correct"], axis=1) == 1
        assert int(mask.sum()) == panel["conflict"]
        assert int(mask[flags].sum()) == EXPECTED[env]
        assert len(flags) == panel["n"]
        for run in runs.values():
            saved = run["population"][env]
            if study == 1236:
                saved = saved["letter"]
            assert saved["passed"] == panel["n"] and saved["count"] == sum(flags)
            assert saved["subset"] == hx(flags)
        panel["conservative"] = [int(t) for t in flags]


def answers(value, study, n):
    if study == 1235:
        v = base.expand(value, (n, 2))
        # Keep the first five bits, then reinsert the absence indicator at column nine.
        out = np.zeros((n, 2, 10))
        out[..., :5] = v[..., :5]
        out[..., 9] = v[..., 5]
        out[..., base.GOLD] = v[..., 6]
        return out
    out = free.expand(value)
    assert out.shape == (n, 2, 8)
    return out


def match(study, parent, panels, drafts, grid, runs):
    assert parent["drafts"] == drafts
    for env, panel in panels.items():
        for k in panel:
            if k != "conservative":
                assert parent["panels"][env][k] == panel[k], (env, k)
    if study == 1236:
        assert parent["orders"] == list(ORDERS) and parent["fields"] == list(u.f.FIELDS)
    else:
        assert parent["binary"] == base.BINARY
    data = {tuple(x["args"]): x for x in parent["runs"].values()}
    assert len(data) == len(parent["runs"])
    linked = defaultdict(dict)
    for current in runs.values():
        old = data[tuple(current["args"])]
        for k in ("model", "seed", "device", "inputs", "weights"):
            assert current[k] == old[k], k
        if study == 1235:
            assert tuple(old["views"]) == tuple(current["views"]) == ORDERS
        model, seed, history, policy = z.engine().parse(current["args"])
        for env, panel in panels.items():
            name = (env, model, history, policy)
            n = panel["n"]
            new = answers(current["outcomes"][env], study, n)
            y = grid[name][seed]
            indices = (0, 1, 2, 3, 4, 9) if study == 1235 else tuple(range(8))
            np.testing.assert_array_equal(y[..., indices], new[..., indices])
            assert seed not in linked[name]
            linked[name][seed] = answers(old["outcomes"][env], study, n)
        current["parent"] = {k: old[k] for k in ("tag", "job", "check")}
    assert set(linked) == set(grid)
    return linked


def metrics(x, sign, study):
    if study == 1236:
        return free.metrics(x, sign)
    return base.metrics(x, "sql", ORDERS, sign)


def evaluate(study, panels, grid, linked, rep=10000):
    extra = ("valid", "literal", "strict", "truncated") if study == 1236 else ("compliant", "tie")
    ordinary = ("success", "switch", "third")+extra
    out, checks = {}, {}
    for env, model, family in sorted(set(key[:3] for key in grid)):
        panel = panels[env]
        sign = np.subtract(*np.asarray(panel["correct"], int).T)
        groups = np.asarray(panel["groups"])
        assert np.all(panel["present"]) and panel["n"] == len(sign)
        mask = sign != 0
        strict = mask & np.asarray(panel["conservative"], bool)
        assert mask.sum() == panel["conflict"] and strict.any()
        seeds = sorted(grid[env, model, family, "first"])
        by_arm, records = {}, {}
        for arm in ("first", "last"):
            ident = env, model, family, arm
            assert sorted(linked[ident]) == sorted(grid[ident]) == seeds
            for code, rows in (("text", grid), ("letter", linked)):
                x = np.stack([rows[ident][k] for k in seeds])
                y = metrics(x, sign, study)
                records[code, arm] = y
                by_arm[code+"_"+arm] = dict(all=base.point({k: y[k] for k in ("o", "q")+ordinary}),
                    conflict=base.point({k: y[k][:, mask] for k in ("D", "o", "q")+ordinary}))
        a, b = (records["text", arm] for arm in ("first", "last"))
        c, d = (records["letter", arm] for arm in ("first", "last"))
        effect = (a["D"]-b["D"])/2
        previous = (c["D"]-d["D"])/2
        aligned = (a["D"] == 1) & (b["D"] == -1)
        opposite = (a["D"] == -1) & (b["D"] == 1)
        values = dict(D=effect, parent=previous, change=effect-previous,
                      aligned=aligned, opposite=opposite)
        if study == 1236:
            values["literal_D"] = (a["strict_D"]-b["strict_D"])/2
        else:
            values["probability_D"] = (a["probability"]-b["probability"])/2
        for k in ordinary:
            values[k] = (a[k]+b[k])/2
        conflict = base.bounds({k: v[:, mask] for k, v in values.items()}, groups[mask], rep)
        conservative = base.bounds({k: v[:, strict] for k, v in values.items()}, groups[strict], rep)
        whole = base.bounds({k: a[k]-b[k] for k in ("o", "q", "success")+extra}, groups, rep)
        row = dict(n=int(mask.sum()), retained=int(strict.sum()), seeds=seeds, arms=by_arm,
                   conflict=conflict, conservative=conservative, full=whole,
                   counts=[aligned[:, mask].sum(1).tolist(), opposite[:, mask].sum(1).tolist()])
        if env == "pro":
            row["subjects"] = base.bounds({k: v[:, mask] for k, v in values.items()},
                                          np.asarray(panel["subject"])[mask], rep)
        key = "/".join((env, model, family))
        out[key] = row
        if seeds == list(base.SEEDS):
            checks[key] = (conflict["D"]["interval"][0] > 0 and conservative["D"]["mean"] > 0 and
                           (study == 1235 or conflict["literal_D"]["mean"] > 0))
        print("matched", key, seeds, row["n"], row["retained"], conflict["D"], flush=True)
    threshold = {}
    for family in ("sql", "math"):
        flags = [checks.get("/".join((env, m, family))) for env in base.N for m in base.MODELS]
        if None not in flags:
            threshold[family] = all(flags)
    assert out
    return dict(results=out, checks=checks, thresholds=threshold)


def report(study, name, before, tags):
    ancestor, worker = TYPES[study]
    parent = ROOT/"results/program"/str(ancestor)/(before+".json")
    panels, drafts, grid, runs = collect(study, tags)
    enrollment(panels, runs, study)
    linked = match(study, load(parent), panels, drafts, grid, runs)
    result = evaluate(study, panels, grid, linked)
    files = [Path(__file__), Path(base.__file__), Path(free.__file__), ROOT/"src/bxproof.py", parent]
    sources = {e.localpath(x): sha(x) for x in files}
    engine = worker.engine()
    for family, role in set(x[2:] for x in grid):
        sources.update(engine.pins(family, role))
    freeze(worker.OUT/(name+".json"), dict(**result, runs=runs, panels=panels, drafts=drafts,
        sources=sources, orders=ORDERS, parent=e.localpath(parent), job=os.environ["SLURM_JOB_ID"],
        encoding="same encoding as linked parent card", study=study))


def test():
    panel = dict(present=[[1, 1]]*8, correct=[[1, 0], [0, 1]]*4, groups=[1, 1, 2, 3, 4, 5, 6, 7],
                 n=8, conflict=8, conservative=[1]*6+[0, 0])
    for study, count in ((1235, 10), (1236, 8)):
        old, data = {}, {}
        for j, policy in enumerate(("first", "last")):
            y = np.zeros((8, 2, count), int)
            for i in range(8):
                y[i, (i+j) % 2, 0] = 1
                if study == 1236:
                    y[i, :, 3] = y[i, :, 5] = y[i, :, 7] = 1
                    y[i, :, 4] = y[i, :, 0]
            encode = base.compress if study == 1235 else free.compress
            np.testing.assert_array_equal(y, answers(encode(y), study, len(y)))
            key = "arc", "o37", "sql", policy
            data[key] = {s: y for s in base.SEEDS}
            old[key] = {s: np.repeat(y[:, :1], 2, axis=1) for s in base.SEEDS}
        result = evaluate(study, {"arc": panel}, data, old, 100)
        card = result["results"]["arc/o37/sql"]
        for mask in ("conflict", "conservative"):
            assert card[mask]["D"]["interval"] == [100, 100]
            assert card[mask]["change"]["mean"] == card[mask]["aligned"]["mean"] == 100
            assert card[mask]["opposite"]["mean"] == 0 and card["retained"] == 6
        assert result["checks"]["arc/o37/sql"] and not result["thresholds"]
        assert card["counts"] == [[8, 8, 8], [0, 0, 0]]
    print("Text and letter comparisons, both response interfaces, signed effects and paired masks verified.")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test()
    else:
        report(int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:])
