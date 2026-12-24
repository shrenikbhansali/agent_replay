"""Enroll three distinct verified training solutions and match all 18 teacher-forced rows."""
from collections import Counter
from contextlib import closing
from itertools import permutations
import os
from pathlib import Path
import sys
import tempfile
import zipfile

from bxproof import ROOT, load, freeze, sha
import fit1220 as math
import ties1219 as sql
from ties1219 import MODELS, hx, l, a, e

OUT = ROOT/"results/program/1241"
PLAN = ROOT/"notes/1241_pre.md"
CACHE = ROOT/".bench/ac1241"
PRIVATE = CACHE/"train.json"
INDEX = OUT/"enrollment.json"
CHECK = OUT/"confirmed.json"
SLOTS = tuple(permutations(range(3)))
WEIGHTS = dict(visible=(3, 3, 0), hidden=(0, 0, 6), independent=(2, 2, 2))
FAMILIES = {"sql": sql, "math": math}
CEILING = 512


def sources():
    return {**math.pins(), **{e.localpath(p): sha(p) for p in
            (Path(__file__), PLAN, Path(e.guard.__file__), e.s.AUDIT, ROOT/"src/bxproof.py")}}


def prepare(name, key, texts, make):
    if any(sql.FIELD in t for t in texts):
        return None, "delimiter"
    if len(set(texts)) != 3:
        return None, "identical"
    end = sql.SQL_END if name == "sql" else sql.MATH_END
    sysmsg, user = make(*texts[:2])
    begin = user["content"].split(sql.FIELD)[0]
    obj = dict(id=key, system=sysmsg["content"], prefix=begin, end=end, answers=texts)
    for i, j, _ in SLOTS:
        assert message(obj, i, j) == make(texts[i], texts[j])
    return obj, "distinct"


def message(row, x, y):
    drafts = row["answers"]
    tail = row["prefix"]+sql.FIELD+drafts[x]+sql.FIELD+drafts[y]+row["end"]
    return [dict(role="system", content=row["system"]), dict(role="user", content=tail)]


def programs():
    cat, pool, offers, record = sql.c.resources()
    secret = e.s.secret()
    cases = [row["key"] for row in record["rows"] if row["kind"] == "tie"]
    assert len(cases) == 703
    goals = [pool[k] for k in cases]
    assert all(q["pool"] == "fit" for q in goals)
    assert sha(e.raw.SRC) == load(e.s.AUDIT)["zip"]
    with zipfile.ZipFile(e.raw.SRC) as archive:
        for dbname, indices in e.groups(goals):
            with tempfile.TemporaryDirectory() as folder, closing(e.s.extract_db(
                 archive, dbname, Path(folder), secret["dbhash"][dbname])) as db:
                for i in indices:
                    key = cases[i]
                    ref = secret["gold"][key]
                    values = [offers[m][key].strip() for m in MODELS]+[ref["query"].strip()]
                    states = [e.guard.run_sql(db, text) for text in values]
                    assert all(x[0] == "ok" for x in states)
                    assert all(e.guard.equal(states[-1][-1], x[-1], ref["ordered"]) for x in states)
                    yield prepare("sql", key, values, lambda x, y: sql.sql(cat, goals[i], x, y))


def derivations():
    tasks, offers, record = math.c.resources()
    cases = [row["i"] for row in record["rows"] if row["kind"] == "tie"]
    assert len(cases) == 692
    for key in cases:
        task = tasks[key]
        assert task["id"].startswith("train/")
        values = [offers[m][key].strip() for m in MODELS]+[task["solution"].strip()]
        assert all(math.m.score_number(x) == task["gold"] for x in values)
        yield prepare("math", task["id"], values, lambda x, y: sql.math(task["question"], x, y))


def fields(row, policy):
    answers, key = row["answers"], row["id"]
    block = []
    for j, (x, y, missing) in enumerate(SLOTS):
        prompt = message(row, x, y)
        for z in range(3):
            role = (x, y, missing).index(z)
            mass = WEIGHTS[policy][role]
            block.append((f"{key}/{j}/{z}", prompt, answers[z], float(mass)))
    return block


def inspect(tk, row, step, policy):
    assert len(step) == 18 and sum(x[3] for x in step) == 36
    answers, marginal = {}, Counter()
    displays = set()
    for j, (x, y, missing) in enumerate(SLOTS):
        chunk = step[j*3:j*3+3]
        assert sum(r[3] for r in chunk) == 6
        assert all(r[1] == chunk[0][1] for r in chunk)
        displays.add(tuple(chunk[0][1]))
        for z, (k, prompt, target, mass) in enumerate(chunk):
            assert k == f"{row['id']}/{j}/{z}" and target[-1] == tk.eos_token_id
            assert len(prompt)+len(target) <= 4096
            assert mass == WEIGHTS[policy][(x, y, missing).index(z)]
            assert answers.setdefault(z, target) == target
            marginal[z] += mass
    assert marginal == {0: 12., 1: 12., 2: 12.}
    assert len(displays) == 6 and len(set(map(tuple, answers.values()))) == 3
    for i, a0 in answers.items():
        assert l.c.decoded(tk, a0[:-1]) == row["answers"][i]
    return hx([(k, prompt, y) for k, prompt, y, mass in step])


def eligible(tk, rows):
    """Bound memory while testing all legal targets under all displays."""
    accepted, invalid = {}, []
    def test(chunk):
        try:
            batches = l.tokenize(tk, [fields(row, "independent") for row in chunk])
            valid = [(row["id"], inspect(tk, row, step, "independent"))
                     for row, step in zip(chunk, batches, strict=True)]
        except AssertionError:
            if len(chunk) > 1:
                m = len(chunk)//2
                test(chunk[:m])
                test(chunk[m:])
            else:
                invalid.append(chunk[0]["id"])
            return
        accepted.update(valid)
    for i in range(0, len(rows), 48):
        test(rows[i:i+48])
    assert len(accepted)+len(invalid) == len(rows)
    return accepted, invalid


def order(row):
    return hx([1241, row["id"]])


def enroll():
    e.cpu()
    tokenizers = {}
    for name in MODELS:
        a.setup(name)
        tokenizers[name] = l.c.get_tokenizer(name)
    raw, summary = {}, {}
    for family, loader in (("sql", programs), ("math", derivations)):
        rows, counts = [], Counter()
        for row, kind in loader():
            counts[kind] += 1
            if row is not None:
                rows.append(row)
        assert len(rows) == counts["distinct"] == len(set(row["id"] for row in rows))
        print(family, "checked", counts, flush=True)
        ready, exclusions = {}, {}
        for name, tk in tokenizers.items():
            ready[name], invalid = eligible(tk, rows)
            exclusions[name] = len(invalid)
            print(family, name, "invalid", len(invalid), flush=True)
        pool = [row for row in rows if all(row["id"] in src for src in ready.values())]
        assert pool and len(pool) <= len(rows)
        selected = sorted(pool, key=order)[:CEILING]
        ids = [row["id"] for row in selected]
        raw[family] = selected
        assert len(ids) == min(len(pool), CEILING)
        identities = {m: hx([(k, src[k]) for k in ids]) for m, src in ready.items()}
        summary[family] = dict(considered=sum(counts.values()), counts=dict(counts),
            tokenizer_exclusions=exclusions, eligible=len(pool), selected=len(ids),
            identity=hx(ids), contents=hx(selected), rows=identities)
        print("enrolled", family, len(ids), identities, flush=True)
    return raw, dict(families=summary, weights={k:list(v) for k, v in WEIGHTS.items()}, sources=sources())


def checked():
    stamp, plan = load(CHECK), load(INDEX)
    assert stamp["job"] != plan["job"] and stamp["receipt"] == sha(INDEX)
    assert plan["private"] == sha(PRIVATE) and plan["sources"] == sources()
    assert plan["weights"] == {k:list(v) for k, v in WEIGHTS.items()}
    return plan


def training(tk, model, family, seed, policy):
    enrollment = checked()["families"][family]
    rows = load(PRIVATE)[family]
    assert hx(rows) == enrollment["contents"] and len(rows) == enrollment["selected"]
    rows.sort(key=lambda t0: hx([1241, seed, t0["id"]]))
    ids = [z["id"] for z in rows]
    steps = l.tokenize(tk, [fields(row, policy) for row in rows])
    fingerprint = {row["id"]: inspect(tk, row, step, policy)
                   for row, step in zip(rows, steps, strict=True)}
    original = [t0["id"] for t0 in sorted(rows, key=order)]
    assert hx(original) == enrollment["identity"]
    assert hx([(k, fingerprint[k]) for k in original]) == enrollment["rows"][model]
    stats = l.summarize(steps)
    assert stats["n"] == 18*len(rows) and stats["steps"] == len(rows) and stats["mass"] == 36*len(rows)
    fixed = dict(family=family, steps=len(rows), enrollment=enrollment, order=hx(ids), tokenized=hx(fingerprint),
                 counts={k: v for k, v in stats.items() if k != "nonzero"})
    return steps, dict(fixed=fixed, policy=policy, weights=list(WEIGHTS[policy]), nonzero=stats["nonzero"],
                       history=hx(steps))


def main(repeat):
    raw, doc = enroll()
    job = os.environ["SLURM_JOB_ID"]
    if repeat:
        assert load(PRIVATE) == raw
        prior = load(INDEX)
        assert prior.pop("job") != job and prior.pop("private") == sha(PRIVATE)
        assert prior == doc
        freeze(CHECK, dict(receipt=sha(INDEX), job=job))
    else:
        CACHE.mkdir(exist_ok=True, parents=True)
        freeze(PRIVATE, raw)
        freeze(INDEX, dict(**doc, private=sha(PRIVATE), job=job))


if __name__ == "__main__":
    os.umask(0o077)
    assert sys.argv[1] in ("enroll", "repeat")
    main(sys.argv[1] == "repeat")
