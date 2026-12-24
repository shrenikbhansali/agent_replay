"""Recheck the original flags, then test the same queries on two changed database instances."""
from collections import Counter
from contextlib import ExitStack
import os
from pathlib import Path
import sqlite3
import sys

import copies1238 as c
from bxproof import ROOT, tasks, load, freeze, sha
import ties1219 as w
from ties1219 import a, e, l, u, MODELS, ORDERS, hx, frozen

OUT = ROOT/"results/program/1238"
PLAN = ROOT/"notes/1238_pre.md"
MISSING = w.c.MISSING


def train_data():
    _, pool, offers, enrollment = w.c.resources()
    rows = enrollment["rows"]
    goals = [pool[row["key"]] for row in rows]
    secret = e.s.secret()
    presented = {model: [offers[model][row["key"]] for row in rows] for model in MODELS}
    status = {model: [row["correct"][i] for row in rows] for i, model in enumerate(MODELS)}
    assert len(rows) == 1482
    return goals, secret["dbhash"], secret["gold"], presented, status, {}, dict(kinds=[x["kind"] for x in rows])


def development(env, version):
    source = w.OUT/(version+".json")
    card = load(source)
    panel = card["panels"][env]
    goals = e.public(env)["goals"]
    assert sha(e.PRIVATE) == load(e.PROOF)["private"] and sqlite3.sqlite_version == load(e.PROOF)["sqlite"]
    secret = load(e.PRIVATE)[env]
    original = u.bank()
    presented = {m: original[m][env] for m in MODELS}
    expected = {m: panel["proposals"][m]["correct"] for m in MODELS}
    retained, tokenizers, references = {}, {}, {}
    checked = {t["job"]: t for t in tasks(sorted(set(r["tag"] for r in card["runs"].values())), "ties1219")}
    for job, row in card["runs"].items():
        model, seed, role = w.parse(row["args"])
        if role == "base":
            continue
        info, meta, grades = w.verified(checked[job])
        assert meta["check"] == row["check"] and meta["weights"] == row["weights"]
        assert info["population"][env] == row["population"][env]
        if model not in tokenizers:
            a.setup(model)
            tk = tokenizers[model] = l.c.get_tokenizer(model)
            retained[model] = w.enroll(env, tk, None)[0]
        tk, ids = tokenizers[model], retained[model]
        assert info["population"][env]["retained"] == hx(ids)
        for j, order in enumerate(ORDERS):
            key = env+"_"+order
            target = "/".join((model, str(seed), role, order))
            tokens = a.read(w.OUT/job/(key+".jsonl.gz"))
            words = [None]*len(goals)
            for i, y in zip(ids, tokens, strict=True):
                words[i] = a.parse(tk, y, len(tk))
            assert hx(words) == info["metrics"][key]["complete"]
            assert target not in presented
            presented[target] = words
            flags = [r[j][0] for r in row["outcomes"][env]]
            assert flags == [int(r["success"]) for r in grades[env][order]]
            expected[target] = flags
        references[job] = row["check"]
    extra = dict(parent=e.localpath(source), jobs=references,
                 groups=panel["groups"], present=[[1-panel["proposals"][m]["missing"][i] for m in MODELS]
                                                 for i in range(len(goals))])
    return goals, secret["hashes"], secret["answers"], presented, expected, {e.localpath(source): sha(source)}, extra


def response(env, db, command):
    if not command or command == MISSING:
        return "missing", None
    if env == "train":
        status, _, rows = e.guard.run_sql(db, command)
        return status, rows if status == "ok" else None
    return e.execute(db, command)


def passes(env, state, answer, flag, pred, ordered):
    if state != "ok" or flag != "ok":
        return 0
    if env == "train":
        return int(e.guard.equal(answer, pred, ordered))
    return int(e.compare(env, state, answer, flag, pred, ordered)["success"])


def evaluate(env, version):
    training = env == "train"
    parts = train_data() if training else development(env, version)
    goals, hashes, gold, programs, expected, sources, metadata = parts
    n = len(goals)
    assert set(programs) == set(expected) and all(len(v) == n for v in programs.values())
    outcome = {k: [None]*n for k in expected}
    statuses, changed, touched, size = [None]*n, [None]*n, [None]*n, [None]*n
    database = []
    source = "spider" if training else env
    with e.archive(source) as z:
        for group, ids in e.groups(goals):
            with ExitStack() as stack:
                db, sig = stack.enter_context(e.connect(z, source, group))
                assert sig == hashes[group]
                if training:
                    db.text_factory = str
                    db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 200)
                variants, counts = [db], []
                for percent in c.CUTS:
                    other, info = stack.enter_context(c.altered(db, env, group, percent, training))
                    variants.append(other)
                    counts.append(info)
                for i in ids:
                    g = gold[goals[i]["id"]]
                    refs = [response(env, handle, g["query"]) for handle in variants]
                    assert refs[0][0] == ("ok" if training else g["status"])
                    assert (len(refs[0][1]) if refs[0][1] is not None else None) == g["n"]
                    size[i] = int(refs[0][1] == [])
                    statuses[i] = [int(flag == "ok") for flag, _ in refs]
                    changed[i] = [int(refs[0][0] == flag == "ok" and
                                      not passes(env, *refs[0], flag, value, g["ordered"]))
                                  for flag, value in refs[1:]]
                    touched[i] = [int(info["removed"] > 0) for info in counts]
                    cache = {}
                    for key, series in programs.items():
                        cmd = series[i]
                        if cmd not in cache:
                            success = []
                            for handle, ref in zip(variants, refs, strict=True):
                                if success and not success[0]:
                                    break
                                flag, values = response(env, handle, cmd)
                                success.append(passes(env, *ref, flag, values, g["ordered"]))
                            cache[cmd] = (success[0], int(all(success)))
                        baseline, robust = cache[cmd]
                        assert baseline == expected[key][i], (env, i, key, baseline, expected[key][i])
                        assert robust <= baseline
                        outcome[key][i] = robust
                database.append(dict(n=len(ids), variants=counts))
                print("graded", env, len(database), len(ids), [x["touched"] for x in counts], flush=True)
    for key, vector in outcome.items():
        assert all(v in (0, 1) for v in vector)
    assert all(v is not None for v in changed)
    files = [Path(__file__), Path(c.__file__), PLAN, ROOT/"src/bxproof.py", ROOT/"src/sqlite_clock1209.py",
             Path(e.__file__), Path(e.guard.__file__), Path(e.s.__file__), e.PROOF]
    sources.update({e.localpath(p): sha(p) for p in files})
    sources.update(w.pins())
    assert sha(e.raw.SRC) == e.INPUTS[e.raw.SRC]
    summary = dict(questions=n, dbs=len(database), fully_scorable=sum(all(v) for v in statuses),
                   changed=sum(any(v) for v in changed), original_empty=sum(size),
                   touched=sum(any(v) for v in touched))
    print(env, summary, {k: [sum(expected[k]), sum(outcome[k])] for k in MODELS}, flush=True)
    return dict(corpus=env, cuts=c.CUTS, metadata=metadata, sources=sources, db=database,
                summary=summary, expected=expected, robust=outcome, valid=statuses, empty=size,
                changed=changed, touched=touched, sqlite=sqlite3.sqlite_version)


def main(env, version, repeat):
    assert env in ("train", "spider", "bird")
    assert version in ("first", "double", "all", "initial")
    assert (env == "train") == (version == "initial")
    e.cpu()
    c.test()
    with frozen():
        result = evaluate(env, version)
    job = os.environ["SLURM_JOB_ID"]
    file = OUT/(env+"_"+version+".json")
    if repeat:
        prior = load(file)
        assert prior.pop("job") != job
        result["cuts"] = list(result["cuts"])
        assert result == prior
        freeze(file.with_name(file.stem+"_checked.json"), dict(receipt=sha(file), job=job))
    else:
        freeze(file, dict(**result, job=job))


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1] in ("run", "repeat")
    main(sys.argv[2], sys.argv[3], sys.argv[1] == "repeat")
