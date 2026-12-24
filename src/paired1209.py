"""Run the published-split analysis with explicit provenance for the clock repair."""
import contextlib
import os
from pathlib import Path
import sqlite3
import sys

import numpy as np

import clockaudit1209 as audit
import fixed1209 as worker
import report1209 as report
from bxproof import freeze, load, sha, tasks
from fast1208 import Vocabulary
from report1209 import ROOT, OUT, e, hx, u
from sqlite_clock1209 import frozen


class Cached(Vocabulary):
    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)


def enrolled(tags, workername):
    assert workername == "assess1209"
    for source in (workername, "fixed1209"):
        for task in tasks(tags, source):
            if task["args"][0] == "bird":
                assert (task["job"] in worker.LEGACY) == (source == "assess1209")
                yield worker.checked(task)
            else:
                assert source == "assess1209" and task["args"][0] in ("spider", "joint")
                yield task


def spider_sensitivity(t, parsed):
    """Spot-check every Spider generation with a dated expression against the same fixed clock."""
    node = OUT/t["job"]
    _, _, grades = u.verified(t)
    select = {}
    for name, series in parsed.items():
        assert len(series) == len(grades[name])
        for i, command in enumerate(series):
            if audit.TIME.search(command or ""):
                select.setdefault(name, {})[i] = command
    if not select:
        return {}
    samples = {name: [row.get(i) for i in range(len(grades[name]))] for name, row in select.items()}
    with frozen():
        fresh = e.grade("spider", samples)
    for name, ids in select.items():
        assert all(fresh[name][i] == grades[name][i] for i in ids)
    return {name: len(v) for name, v in select.items()}


@contextlib.contextmanager
def verified_tasks(sidecar):
    """Preserve all checks and calculations in report1209, adding only task provenance and instrumentation."""
    direct, tokenizer, parse = report.tasks, report.l.c.get_tokenizer, report.a.parse
    cache = {}
    parsed = []
    def cached(model):
        if model not in cache:
            cache[model] = Cached(tokenizer(model))
        return cache[model]
    def observe(tk, y, size):
        x = parse(tk, y, size)
        parsed.append(x)
        return x
    def iterate(tags, target):
        for t in enrolled(tags, target):
            parsed.clear()
            yield t
            env, model, _, mode, _ = t["args"]
            if mode == "draft":
                continue
            info = load(OUT / t["job"] / "complete.json")
            assert len(parsed) == sum(item["n"] for item in info["metrics"].values())
            assert len(cache[model]) == len(cache[model].tokenizer)
            if env == "spider":
                pos, full, kept = 0, {}, None
                for view in report.VIEWS:
                    key = "spider_" + view
                    stats = info["metrics"][key]
                    items = parsed[pos:pos+stats["n"]]
                    pos += stats["n"]
                    if stats["panel"]["missing"]:
                        if kept is None:
                            kept = {k: v for k, _, v, _ in u.batches(e.public(env), env, cache[model], u.bank())}
                        seq = [None]*e.N[env]
                        for i, x in zip(kept[key], items, strict=True):
                            seq[i] = x
                        items = seq
                    assert hx(items) == stats["all_outputs"]
                    full[key] = items
                sidecar["spider"][t["job"]] = spider_sensitivity(t, full)
            else:
                sidecar["bird"][t["job"]] = load(OUT/t["job"]/"clock.json")
            print("Verified", env, t["job"], t["verifier"], len(parsed), flush=True)
    report.tasks = iterate
    report.l.c.get_tokenizer = cached
    report.a.parse = observe
    try:
        yield
    finally:
        report.tasks = direct
        report.l.c.get_tokenizer = tokenizer
        report.a.parse = parse


def omit_date(panels, grid, ref):
    mask = ~np.array(ref["record"]["bird"]["time_sensitive"], bool)
    assert len(mask) == e.N["bird"] and 0 < mask.sum() < len(mask)
    original = panels["bird"]
    panel = {key: np.array(original[key])[mask].tolist() for key in ("scorable", "empty", "groups")}
    panel["proposals"] = {}
    for model in u.PROPOSERS:
        data = original["proposals"][model]
        panel["proposals"][model] = {k: np.array(data[k])[mask].tolist() for k in ("valid", "correct", "missing")}
    revised = {key: {s: y[mask] for s, y in v.items()} for key, v in grid.items() if key[0] == "bird"}
    return dict(n=int(mask.sum()), estimates=report.analyze(panel, revised, "bird"))


def evaluate(tags):
    e.cpu()
    plan = u.check_plan()
    assert plan["sources"][e.localpath(Path(report.__file__))] == sha(Path(report.__file__))
    report.test()
    ref = audit.required()
    assert not any(ref["record"]["spider"]["time_sensitive"])
    extra = dict(bird={}, spider={}, audit=sha(audit.AUDIT))
    with verified_tasks(extra):
        panels, drafts, grid, runs = report.collect(tags)
    assert sorted(v["args"] for v in [*runs.values(), *drafts.values()]) == sorted(plan["arms"])
    assert len(extra["bird"]) == len(extra["spider"]) == 32
    assert {k for k, row in extra["bird"].items() if row["replacement"]} == set(worker.LEGACY)
    terms = {c: report.analyze(panels[c], grid, c) for c in e.N}
    joint = all(x["interval"] is not None and x["interval"][1] < 0
                for value in terms.values() for x in value["primary"].values())
    print("Joint decision", joint, flush=True)
    extra["omit_time"] = omit_date(panels, grid, ref)
    extra["sources"] = {**worker.pins(), e.localpath(Path(__file__)): sha(Path(__file__)),
                        "src/fast1208.py": sha(ROOT/"src/fast1208.py")}
    freeze(OUT/"registered.json", dict(registered=sha(u.REG), protocol=sha(report.PLAN), views=report.VIEWS,
           columns=report.COLUMNS, panels=panels, drafts=drafts, runs=runs, terms=terms, joint=joint,
           job=os.environ["SLURM_JOB_ID"], clock=extra))


def test(tags):
    report.test()
    extra = dict(bird={}, spider={})
    with verified_tasks(extra):
        _, _, _, runs = report.collect(tags)
    assert len(runs) == len(extra["bird"]) + len(extra["spider"])
    print("Validated provenance of", len(runs), "student jobs, including", len(extra["bird"]), "on BIRD.")


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(sys.argv[2:])
    elif sys.argv[1] == "registered":
        evaluate(sys.argv[2:])
    else:
        raise ValueError(sys.argv[1])
