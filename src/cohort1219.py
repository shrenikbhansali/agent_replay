"""Qualify real solver outputs before assigning priority to tied successes."""
from collections import Counter
import os
from pathlib import Path
import sqlite3

import arith1215 as arithmetic
import cohort1218
import sqlbank1194 as bank
from choose1217 import ROOT, e
from bxproof import sha, freeze, load
from trace499 import hx

OUT = ROOT/"results/program/1219"
PLAN = ROOT/"notes/1219_pre.md"
INDEX = OUT/"population.json"
CHECK = OUT/"population_checked.json"
MODELS = ("o37", "qwen3")
MISSING = "[no complete query]"


def sources():
    files = [Path(__file__), PLAN, bank.INDEX, bank.ADVICE, bank.BANK, cohort1218.INDEX]
    return {**cohort1218.pins(), **bank.pins(), **arithmetic.pins("o37"),
            **arithmetic.pins("qwen3"), **{e.localpath(k): sha(k) for k in files}}


def numeric():
    _, tasks = arithmetic.m.resources()
    offers = arithmetic.offers()
    info = load(arithmetic.VERIFIED)
    result = {}
    for env, n in arithmetic.m.N.items():
        yes = []
        for model in MODELS:
            logs = info["runs"][model]["grades"][env+"_none"]
            texts = offers[env][model]
            assert len(logs) == n == len(texts)
            marks = []
            for row, text, recorded in zip(tasks[env], texts, logs, strict=True):
                x = arithmetic.m.score_number(text)
                assert recorded[0] == int(x == row["gold"]) and recorded[2] == int(x is not None)
                marks.append(None if x is None else int(x == row["gold"]))
            yes.append(marks)
        indices = [i for i, (x, y) in enumerate(zip(*yes, strict=True)) if {x, y} == {0, 1}]
        assert len(indices) == {"gsm": 87, "svamp": 42}[env]
        result[env] = dict(indices=indices, tasks=hx(tasks[env]), directions=hx([yes[0][i] for i in indices]),
                           offers=hx(offers[env]), olmo=sum(yes[0][i] for i in indices))
    return result


def enroll():
    e.cpu()
    _, fit, _, offers, _ = bank.resources()
    _, texts, passed, meta, _ = bank.proposals()
    assert texts == offers and meta == load(bank.INDEX)["metadata"]
    assert set(MODELS) == set(passed)
    norm = lambda s: " ".join(s.casefold().split())
    held = [row for env in e.N for row in e.public(env)["goals"]]
    questions = {norm(g["q"]) for g in held}
    schemas = {g["db"] for g in held}
    excluded = Counter()
    rows = []
    for key, problem in fit.items():
        if problem["db"] == "formula_1":
            excluded["formula_1"] += 1
            continue
        assert problem["db"] not in schemas
        if norm(problem["q"]) in questions:
            excluded["question"] += 1
            continue
        winners = [int(key in passed[t]) for t in MODELS]
        if not any(winners):
            excluded["both_failed"] += 1
            continue
        programs = [texts[t][key] for t in MODELS]
        if any(not x or x == MISSING for x in programs):
            excluded["missing"] += 1
            continue
        same = programs[0] == programs[1]
        if same:
            assert all(winners)
        kind = ("equal" if same else "tie") if all(winners) else MODELS[winners.index(1)]
        rows.append(dict(key=key, kind=kind, correct=winners))
    rows.sort(key=lambda x: hx(["ties", 1219, x["key"]]))
    if len(rows) % 2:
        rows.pop()
        excluded["even"] += 1
    counts = Counter(row["kind"] for row in rows)
    assert len(rows)+sum(excluded.values()) == len(fit) == 1990
    assert set(counts) == {"equal", "tie", *MODELS}
    assert len(rows) == len({r["key"] for r in rows})
    assert len(rows) > 768
    info = dict(initial=len(fit), n=len(rows), counts=dict(counts), excluded=dict(excluded),
                databases=len({fit[r["key"]]["db"] for r in rows}), inventory=hx(rows))
    return rows, dict(sql=info, math=numeric(), sources=sources(), metadata=meta)


def resources():
    data, proof = load(INDEX), load(CHECK)
    assert proof["receipt"] == sha(INDEX) and data["job"] != proof["job"]
    assert proof["digest"] == hx({k: x for k, x in data.items() if k != "job"})
    assert data["sources"] == sources() and data["sql"]["inventory"] == hx(data["rows"])
    cat, pool, _, drafts, _ = bank.resources()
    return cat, pool, drafts, data


if __name__ == "__main__":
    os.umask(0o077)
    rows, plan = enroll()
    here = os.environ["SLURM_JOB_ID"]
    print(plan["sql"], flush=True)
    print({k: (len(v["indices"]), v["olmo"]) for k, v in plan["math"].items()}, flush=True)
    record = dict(**plan, rows=rows)
    if INDEX.exists():
        prev = load(INDEX)
        assert prev.pop("job") != here and prev == record
        freeze(CHECK, dict(receipt=sha(INDEX), digest=hx(record), job=here))
        assert resources()[3]["rows"] == rows
    else:
        freeze(INDEX, dict(job=here, **record))
