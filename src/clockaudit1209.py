"""Verify all reference statuses and three grades per question against enrollment time."""
import os
from pathlib import Path
import re
import sqlite3

import assess1209 as u
import sqlite_clock1209 as clock
from assess1209 import e, OUT, ROOT, load, freeze, sha, hx, tasks

PLAN = ROOT / "notes/1209_time.md"
AUDIT = OUT / "clock_audit.json"
TIME = re.compile(r"""(?ix)\b(?:current_timestamp|current_date|current_time)\b|['"]now['"]|\b(?:date|time|datetime|julianday|unixepoch)\s*\(\s*\)|\bstrftime\s*\(\s*['"][^'"]*['"]\s*\)""")


def sources():
    files = [PLAN, Path(clock.__file__), Path(__file__), Path(u.__file__), Path(e.__file__),
             u.REG, u.VERIFIED, e.PROOF]
    return {e.localpath(p): sha(p) for p in files}


def required():
    report = load(AUDIT)
    assert report["sources"] == sources() and report["clock"] == clock.EPOCH
    assert report["tasks"] == e.N and report["version"] == sqlite3.sqlite_version
    return report


def check():
    e.cpu()
    u.check_plan()
    bank = u.bank()
    lock = sources()
    grades = {}
    tests = []
    for t in tasks(load(u.VERIFIED)["tags"], "assess1209"):
        if t["args"][3] != "draft":
            continue
        _, meta, grades[t["args"][1]] = u.verified(t)
        tests.append((meta["job"], meta["verifier"], meta["check"]))
    assert sorted(grades) == sorted(u.PROPOSERS)
    gold = load(e.PRIVATE)
    assert sha(e.PRIVATE) == load(e.PROOF)["private"]
    record = {}
    with clock.frozen():
        for corpus, n in e.N.items():
            goals = e.public(corpus)["goals"]
            assert len(goals) == n
            mask = [bool(TIME.search(gold[corpus]["answers"][row["id"]]["query"])) for row in goals]
            texts = {m: [None if x == "[no complete query]" else x for x in bank[m][corpus]] for m in u.PROPOSERS}
            new = e.grade(corpus, texts)
            assert all(len(rows) == n for rows in new.values())
            observation = {}
            for name in u.PROPOSERS:
                old = grades[name][corpus+"_none"]
                observation[name] = sum(x != y for x, y in zip(old, new[name], strict=True))
            print("Reference and draft check", corpus, sum(mask), observation, flush=True)
            assert not any(observation.values())
            record[corpus] = dict(time_sensitive=mask, changed=observation, digest=hx(new))
            record[corpus]["uses_time"] = {k: sum(bool(TIME.search(x or "")) for x in z) for k, z in texts.items()}
    assert sources() == lock
    freeze(AUDIT, dict(clock=clock.EPOCH, sources=lock, version=sqlite3.sqlite_version, tests=tests, tasks=e.N,
                      record=record, job=os.environ["SLURM_JOB_ID"]))


if __name__ == "__main__":
    os.umask(0o077)
    check()
