"""Apply the exact 1207 students to fixed published splits, including paired suggestion tests."""
import contextlib
import os
import sqlite3
import sys
from pathlib import Path

import pair1207 as p
import panels1214 as data
from bxproof import ROOT, confirm, freeze, load, sha, tasks
from panels1214 import OUT, PANELS, PLAN, e, hx
from pair1207 import w, probe


def origin(args):
    panel, tag, job = args
    task, = [x for x in tasks([tag], "pair1207") if x["job"] == job]
    src, meta = confirm(p.OUT, task)
    env, m, seed, donor, arm, condition = p.parse(task["args"])
    assert task["gpu"] == "h200" and task["args"] == src["args"]
    assert env == PANELS[panel] and (donor, arm) == ("o37", "A")
    assert src["budget"] == probe.h.budget(env, m)
    assert meta["seed"] == seed and meta["model"] == m and src["device"] == meta["device"]
    return env, m, seed, condition, src


def pins(args, src):
    panel, tag, origin_job = args
    env, m, _, donor, _, _ = p.parse(src["args"])
    assert env == PANELS[panel]
    assert p.pins(env, m, donor) == src["pins"]
    paths = [PLAN, Path(__file__), data.PANEL, data.PROOF, ROOT / "jobs" / (tag + ".json"),
             p.OUT / origin_job / "checked.json"]
    return {**src["pins"], **data.sources(), **{str(k.relative_to(ROOT)): sha(k) for k in paths}}


@contextlib.contextmanager
def enrolled(panel):
    """Bind the original probe's only population provider for this process, then restore it."""
    env = PANELS[panel]
    prior = probe.e.payload
    rows = data.records(panel)
    selected = [row for row in rows if row["status"] == "eligible"]
    def fetch(which):
        assert which == env
        return selected
    probe.e.payload = fetch
    try:
        yield selected
    finally:
        probe.e.payload = prior


def test(panel, model):
    env = PANELS[panel]
    w.configure(env, model)
    with enrolled(panel) as selected:
        assert len(selected) == load(data.PANEL)["data"][panel]["status"]["eligible"]
        probe.preflight(env, model)
    print("Validated prompts", panel, model, flush=True)


def run(args, job, check):
    panel, tag, origin_job = args
    env, m, seed, _, src = origin(args)
    if not check:
        w.r97.setup("strict")
    w.configure(env, m)
    lock = pins(args, src)
    node = OUT / job
    r, tk, state = w.init(node, m, seed, src["budget"], check)
    meta = load(node / "environment.json")
    assert (meta["model"], meta["seed"], meta["device"]) == (m, seed, src["device"])
    assert "H200" in meta["device"] and meta["base"] == load(ROOT / "env" / (m + ".json"))
    examples, training = p.pack(tk, src["args"])
    assert training == src["training"] and state["before"] == src["state"]["before"]
    print("fit", args, src["args"], hx(training), len(examples), flush=True)
    w.learn(r, node, examples, state)
    assert state == src["state"]
    print("Reproduced", origin_job, state["after"], flush=True)
    with enrolled(panel):
        tests, files = probe.evaluate(node, env, tk, r, state["after"])
    scores, traces, audit = e.score(env, panel, node, tk, r, state["after"])
    assert lock == pins(args, src)
    files += traces + ["bill.json", "environment.json"]
    assert len(set(files)) == len(files)
    info = dict(job=job, args=args, source=src["args"], state=state, training=training, pins=lock,
                metrics=scores, probe=tests, device=meta["device"], members=hx(e.members(env, panel)),
                digests={f: sha(node / f) for f in files})
    if check:
        verifier = os.environ["SLURM_JOB_ID"]
        assert job != verifier and load(node / "complete.json") == info
        record = dict(receipt=sha(node / "complete.json"), verifier=verifier)
        freeze(node / "validation.json", dict(record, audit=audit))
        freeze(node / "checked.json", dict(info, **record))
    else:
        freeze(node / "complete.json", info)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1] == "test":
        test(*sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2:], os.environ["SLURM_JOB_ID"], False)
    elif sys.argv[1] == "check":
        run(sys.argv[3:], sys.argv[2], True)
    else:
        raise ValueError(sys.argv[1])
