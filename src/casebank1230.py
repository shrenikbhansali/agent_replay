"""Produce a deterministic pair of spellings without releasing the original SQL strings."""
from collections import Counter
from pathlib import Path
import os
import re
import sys

from bxproof import load, freeze, ROOT, sha
import ties1219 as t
from ties1219 import hx, e, a, c, MODELS

OUT = ROOT/"results/program/1230"
PLAN = ROOT/"notes/1230_pre.md"
BANK = OUT/"cases.json"
VERIFIED = OUT/"cases_checked.json"
START = re.compile(r"^(SELECT|WITH)\b", flags=re.ASCII | re.IGNORECASE)


def sources():
    return {**t.pins(), **a.d.pins(), **{e.localpath(f): sha(f) for f in (PLAN, Path(__file__))}}


def versions(text):
    match = START.match(text)
    if not match:
        return None
    head = match[1]
    tail = text[len(head):]
    pair = head.upper()+tail, head.lower()+tail
    assert pair[0] != pair[1] and pair[0].casefold() == pair[1].casefold()
    assert pair[0][len(head):] == pair[1][len(head):] == tail
    return pair


def bit(purpose, key):
    return int(hx([1230, purpose, key])[:8], 16) % 2


def build():
    cat, pool, original, bank = c.resources()
    converted = {m: dict(original[m]) for m in MODELS}
    meta, kinds, chosen, sides = {}, Counter(), Counter(), Counter()
    for row in bank["rows"]:
        if row["kind"] != "tie":
            continue
        key = row["key"]
        i = bit("solver", key)
        proposal = original[MODELS[i]][key]
        # All 703 originally enrolled pairs start with SELECT for both solvers.
        for source in MODELS:
            assert START.match(original[source][key])[1] == "SELECT"
        high, low = versions(proposal)
        assert high == proposal
        slot = bit("slot", key)
        converted[MODELS[slot]][key] = high
        converted[MODELS[1-slot]][key] = low
        meta[key] = (i, slot, hx([high, low]))
        kinds[START.match(proposal)[1]] += 1
        chosen[MODELS[i]] += 1
        sides[MODELS[slot]] += 1
    assert len(meta) == 703
    info = dict(n=len(meta), kinds=dict(kinds), selected=dict(chosen), upper_slot=dict(sides),
                signature=hx(meta), proposals=hx(converted), original=hx(original))
    return (cat, pool, converted, bank), info, meta


def certify():
    e.cpu()
    (cat, pool, offers, bank), spec, meta = build()
    fit = [q for q in a.d.inputs()["goals"] if q["pool"] == "fit"]
    assert list(pool) == [q["id"] for q in fit]
    bykey = {q["key"]: q for q in bank["rows"]}
    summary = {}
    proved = {}
    for j, source in enumerate(MODELS):
        proposals = [offers[source][k] if k in bykey else None for k in pool]
        grades = a.d.grade(fit, proposals)
        observed = [row["success"] for row in grades if row["id"] in bykey]
        expected = [bool(bykey[k]["correct"][j]) for k in pool if k in bykey]
        assert expected == observed
        selected = [row for row in grades if row["id"] in meta]
        assert len(selected) == len(meta) and all(row["success"] for row in selected)
        summary[source] = dict(all_correct=sum(observed), tied_correct=len(selected), sha=hx(grades))
        for row in selected:
            ident = row["id"]
            assert proved.setdefault(ident, row["success"]) == row["success"]
        print(source, summary[source], flush=True)
    payload = dict(data=spec, validation=summary, files=sources())
    job = os.environ["SLURM_JOB_ID"]
    if not BANK.exists():
        freeze(BANK, dict(job=job, **payload))
    else:
        orig = load(BANK)
        assert job != orig.pop("job") and orig == payload
        freeze(VERIFIED, dict(job=job, receipt=sha(BANK)))
    print("Capitalized and lowercase programs passed on the same database.", spec, flush=True)


def resources():
    data, info = load(BANK), load(VERIFIED)
    assert info["receipt"] == sha(BANK) and info["job"] != data["job"]
    assert data["files"] == sources()
    result, spec, meta = build()
    assert data["data"] == spec
    assert all(x["tied_correct"] == 703 for x in data["validation"].values())
    return result, meta


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1:] == ["certify"]
    certify()
