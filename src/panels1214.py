"""Build starts, unchanged menus and two alternatives on the published task lists."""
import gzip
import json
import os
import sqlite3
import sys
from pathlib import Path

import probe1206 as d
import readout1202 as e
from bxproof import ROOT, freeze, load, sha
from trace499 import hx

OUT = ROOT / "results/program/1214"
PLAN = ROOT / "notes/1214_pre.md"
PANEL = OUT / "panels.json"
PROOF = OUT / "checked.json"
PANELS = {"unseen": "alf", "seen": "alf", "test": "shop"}


def sources():
    files = [Path(__file__), PLAN, Path(d.__file__), d.PLAN, Path(d.w.__file__),
             Path(d.a.__file__), Path(d.b.__file__), Path(d.b.b.__file__),
             e.OUT / "controls_test.json", e.OUT / "verified_test.json"]
    pins = {str(f.relative_to(ROOT)): sha(f) for f in files}
    for panel, env in PANELS.items():
        pins.update(e.pins(env, panel))
    return pins


def households(keys):
    samples = []
    with e.alf.pool(keys) as client:
        for i in range(0, len(keys), 32):
            batch = keys[i:i+32]
            obs = client.reset(batch)
            for j, k in enumerate(batch):
                intro, menu, ended = obs[j]
                assert not ended
                line = d.a.s.cue(intro, [])
                info = d.a.h.extract(intro)
                item = info["target"]
                prefix = "If still looking for " + str(item) + ", try "
                if line == "No suggestion.":
                    offer = None
                else:
                    assert item and line.startswith(prefix) and line.endswith(".")
                    offer = line[len(prefix):-1]
                opts = [z for z in info["places"] if "go to " + z in menu]
                alt, status = d.select("alf", hx(k), opts, offer)
                samples.append(dict(key=hx(k), status=status, alternatives=alt,
                                    context=dict(intro=intro, menu=menu, prefix=prefix), start=hx(obs[j])))
    return samples


def shopping(goals):
    samples = []
    with e.client("test") as client:
        for i in range(0, len(goals), 48):
            items = list(goals.items())[i:i+48]
            init = client.start([k for k, v in items])
            actions = {j: "search[" + (d.b.w.norm(d.b.w.stripped(q)) or d.b.w.norm(q)) + "]"
                       for j, (_, q) in enumerate(items)}
            assert all(v != "search[]" for v in actions.values())
            states = client.step(actions)
            for j, (k, goal) in enumerate(items):
                state = states[j]
                assert not state[-1] and not init[j][-1]
                x = d.b.b.observation(goal, [actions[j]], [init[j], state])
                choices = [z["key"] for z in d.b.b.listings(state)]
                menu = state[1]
                assert all(y in menu["clickables"] for y in choices)
                alt, status = d.select("shop", hx(k), choices, x["suggestion"])
                samples.append(dict(key=hx(k), status=status, alternatives=alt, context=dict(obs=x, menu=menu),
                                    start=hx(init[j]), after=hx(state)))
    assert client.summary["n"] == len(samples) == client.summary["actions"] == len(goals)
    record = load(e.OUT / "controls_test.json")
    check = load(e.OUT / "verified_test.json")
    assert check.pop("receipt") == sha(e.OUT / "controls_test.json")
    assert check.pop("job") != record.pop("job") and record == check
    assert record["sources"] == e.pins("shop", "test")
    assert record["sessions"] == hx(list(goals.items()))
    assert hx([x["start"] for x in samples]) == record["controls"]["LL"]["starts"]
    return samples


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    lock = sources()
    meta = {}
    for panel, env in PANELS.items():
        keys = e.members(env, panel)
        rows = households(keys) if env == "alf" else shopping(keys)
        assert len(rows) == e.SPLITS[env][panel] and list(map(hx, keys)) == [x["key"] for x in rows]
        summary = d.audit(env, rows)
        print(panel, summary["status"], flush=True)
        path = OUT / (panel + ".jsonl.gz")
        if path.exists():
            assert d.b.b.readrows(path) == rows
        else:
            with gzip.open(path, "xt", compresslevel=3) as f:
                for row in rows:
                    print(json.dumps(row, separators=(",", ":")), file=f)
        meta[panel] = dict(summary, file=sha(path), members=hx(keys))
    assert lock == sources()
    result = dict(sources=lock, data=meta)
    if PANEL.exists():
        previous = load(PANEL)
        assert previous.pop("job") != job and previous == result
        freeze(PROOF, dict(job=job, receipt=sha(PANEL), **result))
    else:
        freeze(PANEL, dict(job=job, **result))


def records(panel):
    first = load(PANEL)
    second = load(PROOF)
    assert second.pop("receipt") == sha(PANEL)
    assert first.pop("job") != second.pop("job") and first == second
    assert first["sources"] == sources()
    path = OUT / (panel + ".jsonl.gz")
    env = PANELS[panel]
    rows = d.b.b.readrows(path)
    keys = e.members(env, panel)
    assert list(map(hx, keys)) == [x["key"] for x in rows]
    assert first["data"][panel] == dict(d.audit(env, rows), file=sha(path), members=hx(keys))
    return rows


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1:] == ["collect"]
    collect()
