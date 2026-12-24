"""Locate a reference status discrepancy without altering the registered evaluator or its outputs."""
import contextlib
import os
import sqlite3
import sys

import assess1209 as u
from assess1209 import a, e, l, OUT, hx, sha, load
from bxproof import tasks


def diagnostic(tag, job, which):
    t, = [z for z in tasks([tag], "assess1209") if z["job"] == job]
    args = t["args"]
    corpus, model, seed, kind, _ = u.parse(args)
    assert corpus == "bird" and kind != "draft"
    node = OUT / job
    info = load(node / "complete.json")
    assert args == info["args"] and info["pins"] == u.pins(kind)
    assert all(sha(node / k) == v for k, v in info["digests"].items())
    with u.setup(model):
        texts, metrics, _ = u.deploy(node, corpus, l.c.get_tokenizer(model), None, u.bank(), info["state"]["after"])
    assert metrics == info["metrics"]
    goals = e.public(corpus)["goals"]
    assert sha(e.PRIVATE) == load(e.PROOF)["private"]
    secret = load(e.PRIVATE)[corpus]
    def key(state, rows):
        return state, len(rows) if rows is not None else None
    def replay(db, indices, include):
        failures = []
        for i in indices:
            row = secret["answers"][goals[i]["id"]]
            expected = row["status"], row["n"]
            state, ref = e.execute(db, row["query"])
            actual = key(state, ref)
            if actual != expected:
                checks = [key(*e.execute(db, row["query"])) for _ in range(2)]
                print("difference", i, "expected", expected, "obtained", actual, "repeat", checks, flush=True)
                failures.append(i)
            if include:
                cache = {}
                for name, series in texts.items():
                    sql = series[i]
                    if sql not in cache:
                        status, result = e.execute(db, sql)
                        cache[sql] = e.compare(corpus, state, ref, status, result, row["ordered"])
        return failures
    with e.archive(corpus) as archive:
        for dbname, indexes in e.groups(goals):
            if which != "all" and dbname != which:
                continue
            for include in (True, False):
                with e.connect(archive, corpus, dbname) as (db, sig):
                    assert sig == secret["hashes"][dbname]
                    misses = replay(db, indexes, include)
                    print("verified" if not misses else "failed", dbname, len(indexes), include, misses, flush=True)
            print("completed", dbname, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    diagnostic(*sys.argv[1:])
