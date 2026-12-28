"""Check how two public preference policies rank conflicting rubrics with varying exposure."""

import argparse
from array import array
from collections import defaultdict, Counter
import json
import sys
import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import ROOT, RUN, REPORT
from . import fourway as fw, rubric_design as r

t = fw.t
f = fw.f
MODELS = fw.MODELS
NAME = "rubric"
OUT = REPORT / NAME
LOCK = OUT / "enrollment.json"
DATA = RUN / NAME / "inputs"
PROTOCOL = "e1f9a7a0e9e211da1ac2c2ff46268a21afeea15490aba03d4994200c8e9c361d"


def register():
    m = sys.modules[__name__]
    assert f.BANKS.setdefault(NAME, m) is m


def spec():
    assert sha256_file(ROOT / "prereg/v4_rubric.md") == PROTOCOL
    return dict(
        protocol=PROTOCOL,
        parent=fw.spec(),
        design=sha256_file(r.__file__),
        method=sha256_file(__file__),
    )


def index():
    idx, _ = t.records.original(t.STORAGE, "revised-original")
    matches = defaultdict(dict)
    for name, bank in fw.sibling.omitted.BANKS.items():
        for q, a, b, *_ in t.records.read(t.STORAGE, bank)[0]:
            v = matches[q]
            v[name] = (a, b) if name not in v else None
    keep = {q: v for q, opts in idx.items() if (v := r.eligible(opts, matches.get(q)))}
    print("unfiltered", r.tally(keep), len(keep), flush=True)
    return keep


def raw(rows):
    pool = {}
    source = {}
    for item in t.records.rows("revised-original", t.STORAGE):
        prompt = item["instruction"]
        q = t.records.identifier(prompt)
        if q not in rows:
            continue
        assert q not in pool
        opts = item["completions"]
        assert len(opts) == 4
        a = tuple(z["response"] for z in opts)
        assert len(set(a)) == 4
        u = tuple(
            sum(float(x["annotations"][y]["Rating"]) for y in t.records.AXES) / 4
            for x in opts
        )
        v = tuple(float(x["overall_score"]) for x in opts)
        assert rows[q].grade == (u, v)
        assert rows[q].names == tuple(x["model"] for x in opts)
        pool[q] = (prompt, a)
        source[q] = str(item["source"])
    assert set(pool) == set(rows)
    return pool, source


def check_raw(rows, pool):
    """Independently check every selected role by exact string comparison."""
    present = {}
    present_answers = set()
    query = {prompt: q for q, (prompt, _) in pool.items()}
    for index, name in enumerate(r.SOURCES):
        exact = {}
        path = t.records.get(t.STORAGE, t.heads.models()[name]["pairs"])
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                (question, a), (other, b) = row["chosen"], row["rejected"]
                assert question == other and question["role"] == "user"
                assert a["role"] == b["role"] == "assistant"
                p = question["content"]
                present[r.group(p)] = p
                present_answers.update(r.group(v["content"]) for v in (a, b))
                if p in query:
                    q = query[p]
                    assert q not in exact
                    exact[q] = (a["content"], b["content"])
        for q, rec in rows.items():
            if rec.role is None:
                assert q not in exact
            else:
                opts = pool[q][1]
                assert tuple(opts[j] for j in rec.role[index]) == exact[q]
    missing = {q: pool[q][0] for q, rec in rows.items() if rec.role is None}
    near = r.aliases(missing, present.values())
    out = {}
    for q, prompt in missing.items():
        seen = any(r.group(pool[q][1][i]) in present_answers for i in set(rows[q].top))
        out[q] = (r.group(prompt) in present, q in near, seen)
    print(
        "checked exact joins",
        len(query),
        "normalized known",
        len(present),
        "near",
        len(near),
        flush=True,
    )
    return out


def filters(panel, excluded):
    # First three flags mean normalized overlap, near-prompt match, any winner repeated.
    result = {}
    for code, tag in enumerate(("absent", "common")):
        use = panel[:, code]
        clean = use.copy()
        out = {"all": int(use.sum())}
        for i, name in enumerate(("normalized", "no_similar", "no_winner_repeat")):
            clean = clean & ~excluded[:, i]
            out[name] = int(clean.sum())
        result[tag] = out
    return result


def pack(rows, pool, source, flags, sp, threads):
    schedule = sorted(rows)
    ok = []
    totals = Counter()
    storage = array("i")
    offset = [0]
    prefix = []
    for q, (why, v) in zip(
        schedule, fw.encode(sp, [pool[q] for q in schedule], threads), strict=True
    ):
        totals[why] += 1
        if v is None:
            continue
        ok.append(q)
        n, seq = v
        for s in seq:
            storage.extend(s)
            offset.append(len(storage))
            prefix.append(n)
    authors, grade, generators, role = r.design(rows, ok)
    panel = r.screen(role, grade)
    sources = sorted(set(source[q] for q in ok))
    g = {}
    excluded = np.array([flags.get(q, (True, True, True)) for q in ok], dtype=bool)
    arr = dict(
        offset=np.array(offset, np.int64),
        tokens=np.asarray(storage, np.int32),
        q=np.array(prefix, np.int32),
    )
    extra = dict(
        query_group=np.array([g.setdefault(r.group(pool[q][0]), len(g)) for q in ok]),
        role=role,
        grade=grade,
        generator=generators,
        chars=np.array([[len(z) for z in pool[q][1]] for q in ok], int),
        origin=np.array([sources.index(source[q]) for q in ok], int),
        exclude=excluded,
    )
    summary = dict(
        before=r.tally(rows),
        lists=len(ok),
        requested=len(schedule),
        groups=len(g),
        tokens=len(storage),
        eligibility=dict(totals),
        authors=authors,
        sources=sources,
        after=dict(zip(r.GROUPS, panel.sum(axis=0).tolist(), strict=True)),
        filters=filters(panel, excluded),
        double=int((panel.sum(1) == 2).sum()),
    )
    return arr, extra, summary


def validate(a, b, stats):
    off = a["offset"]
    prefix = a["q"]
    x = a["tokens"]
    n = stats["lists"]
    assert (
        len(prefix) == n * 4
        and len(off) == n * 4 + 1
        and off[0] == 0
        and off[-1] == len(x) == stats["tokens"]
    )
    assert np.all(x[off[:-1]] == 1) and np.all(x[off[1:] - 1] == 2)
    assert np.all(np.diff(off) > prefix + 1) and np.all(np.diff(off) <= 2048)
    assert np.all(np.ptp(prefix.reshape(n, 4), axis=1) == 0)
    if not b:
        return
    has = r.screen(b["role"], b["grade"])
    assert filters(has, b["exclude"]) == stats["filters"]
    assert list(has.shape) == [n, len(r.GROUPS)]
    assert dict(zip(r.GROUPS, has.sum(axis=0).tolist(), strict=True)) == stats["after"]
    for k in range(0, n * 4, 4):
        assert all(
            np.array_equal(
                x[off[k] : off[k] + prefix[k]], x[off[i] : off[i] + prefix[i]]
            )
            for i in range(k + 1, k + 4)
        )
        assert len({x[off[i] : off[i + 1]].tobytes() for i in range(k, k + 4)}) == 4


def enroll(threads):
    if LOCK.exists():
        load()
        return
    conf = spec()
    rows = index()
    pool, source = raw(rows)
    flags = check_raw(rows, pool)
    a, b, summary = pack(rows, pool, source, flags, t.tokenizer(), threads)
    validate(a, b, summary)
    DATA.mkdir(parents=True, exist_ok=True)

    def dump(arr):
        return {k: t.record(DATA, k, v) for k, v in arr.items()}

    print(summary, flush=True)
    print(
        save_json(LOCK, dict(spec=conf, summary=summary, arr=dump(a), extra=dump(b))),
        flush=True,
    )
    load()


def load(include=True):
    manifest = load_json(LOCK)
    assert manifest["spec"] == spec()

    def read(key):
        out = {}
        for k, h in manifest[key].items():
            p = DATA / (k + ".npy")
            assert sha256_file(p) == h
            out[k] = np.load(p, mmap_mode="r", allow_pickle=False)
        return out

    a = read("arr")
    b = read("extra") if include else {}
    validate(a, b, manifest["summary"])
    return a, b, manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", *MODELS))
    p.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    p.add_argument("--precision", choices=f.PREC, default=f.PREC[0])
    opt = p.parse_args()
    register()
    if opt.action == "enroll":
        enroll(opt.threads)
    else:
        f.run(opt.action, opt.precision, kinds=[NAME])
