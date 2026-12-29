"""Register a disjoint teaching pool of GSM8K training conflicts and common student tests."""

from argparse import ArgumentParser
from collections import Counter
import re
from tiebench import hx, load_json, save_json, sha256_file
from . import (
    ROOT,
    REPORT,
    RUN,
    draft_data as d,
    draft_run,
    explain_label as teacher,
    trace_data as raw,
    prose,
    mode_engine,
)

LOCK = "c5fcb937e3f972d267c077cd6769d9e3128b51d6a668e54426801aefb3200b37"
READERS = d.p.READERS
OUT = REPORT / "inheritance"
LOCAL = RUN / "inheritance"
PRE = ("forkF", "forkL")
ARMS = ("F", "L", "RF", "RL")
SEEDS = (183001, 183002, 183003)
assert tuple(s - 3000 for s in SEEDS) == tuple(d.SEEDS)


def clean(q):
    return " ".join(re.findall(r"[a-z0-9]+", q.lower()))


def sources(m):
    assert sha256_file(ROOT / "prereg/v4_inheritance.md") == LOCK
    bank = load_json(d.BANK)
    assert (
        bank["protocol"] == d.provenance()
        and sha256_file(d.table(m)) == bank["packed"][m]["file"]
    )
    return dict(
        lock=LOCK,
        writer=m,
        registry=sha256_file(d.BANK),
        predecessor=sha256_file(draft_run.__file__),
        engine=sha256_file(mode_engine.__file__),
        teach=sha256_file(teacher.__file__),
        study=sha256_file(__file__),
        collector=sha256_file(raw.__file__),
        presentation=sha256_file(prose.__file__),
    )


def teaching_set():
    original = teacher.roster()
    prior = {r[0] for r in original}
    assert len(prior) == 1939
    test = list(d.p.g.roster("o37", "test"))
    taskids = {r[1] for r in test}
    assert len(taskids) == 8029 and taskids.isdisjoint(prior)
    held = {clean(r[2]) for r in test}
    avoid = {clean(r[1]) for r in original}
    shortlist = [
        r
        for r in raw.original()
        if r[0] not in prior and sum(y.final == r[2] for y in r[-2:]) == 1
    ]
    assert len(shortlist) == 973
    selected = []
    totals = Counter()
    seen = set()
    for row in sorted(shortlist, key=lambda v: hx(["teach-order", v[0]])):
        i, q, g, s, t, x, y = row
        norm = clean(q)
        assert len(norm) > 0 and x.final != y.final and g in (x.final, y.final)
        if i in taskids or norm in held:
            totals["evaluation"] += 1
        elif norm in avoid:
            totals["prior"] += 1
        elif norm in seen:
            totals["repeat"] += 1
        else:
            seen.add(norm)
            selected.append(row)
    assert len(seen) == len(selected) == 973 - sum(totals.values())
    return selected, dict(
        count=len(selected),
        ids=hx([z[0] for z in selected]),
        excluded=dict(totals),
        pool=973,
    )


def prompts(m, tok):
    items, meta = teaching_set()
    teach = []
    for i, q, g, s, t, x, y in items:
        for tag, ids in zip(
            prose.MODES[1:], d.parent.prompts({m: tok}, q, s, t)[m], strict=True
        ):
            teach.append([i + ":" + tag, ids])
    evaluate = []
    stats = Counter()
    for row in d.parent.evaluation():
        t, i, *_ = row[1]
        stats[t] += 1
        stats[t + "_hidden"] += int(row[2]["hidden"])
        stats[t + "_use"] += int(row[3])
        for tag, ids in d.prompts(m, tok, row):
            if tag.endswith(":free"):
                evaluate.append([tag, ids])
    assert sum(stats[t + "_hidden"] for t in ("gsm", "svamp", "tab")) == 924
    assert sum(stats[t + "_use"] for t in ("gsm", "svamp", "tab")) == 3319
    assert len(set(k for k, _ in teach + evaluate)) == len(teach) + len(evaluate)
    assert len(teach) == 2 * len(items)
    assert max(len(z) for k, z in teach + evaluate) <= 2048
    previous = next(d.cache.decode(d.table(m)))
    assert {k for k, *_ in items}.isdisjoint({row[0] for row in previous})
    return teach, evaluate, meta, dict(stats)


def paths(m):
    return LOCAL / "inputs" / (m + ".gz"), OUT / "inputs" / (m + ".json")


def freeze(m, check):
    f, ref = paths(m)
    pin = sources(m)
    tok = d.p.tokenizers([m])[m]
    teach, ev, meta, counts = prompts(m, tok)
    if not f.exists() and not check:
        d.cache.write(f, [teach, ev])
    assert list(d.cache.decode(f)) == [teach, ev]
    rec = dict(
        source=pin,
        train=meta,
        panels=counts,
        input_sha=sha256_file(f),
        teach=hx(teach),
        evaluation=hx(ev),
        lengths=[len(teach), len(ev)],
    )
    if not ref.exists() and not check:
        save_json(ref, rec)
    assert load_json(ref) == rec
    print(m, meta, counts, rec["lengths"], hx(rec))


def read(m):
    f, ref = paths(m)
    r = load_json(ref)
    assert sources(m) == r["source"] and sha256_file(f) == r["input_sha"]
    a, b = d.cache.decode(f)
    assert r["teach"] == hx(a) and r["evaluation"] == hx(b)
    return a, b, r


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("m", choices=READERS)
    ap.add_argument("--check", action="store_true")
    freeze(**vars(ap.parse_args()))
