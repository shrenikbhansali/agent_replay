"""Construct and score public lists under matched and altered questions."""

import argparse
from array import array
from collections import Counter
from itertools import combinations
import json
import sys
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import (
    ROOT,
    RUN,
    REPORT,
    fine_score as f,
    tulu_data as t,
    sibling_data as sibling,
)
from . import fourway_design as design
from .fourway_design import PANELS, FILES, CONTEXTS

MODELS = ("mean", "overall", "base")
NAME = "fourway"
OUT = REPORT / NAME
LOCK = OUT / "enrollment.json"
DATA = RUN / NAME / "inputs"
PREREG = "a48d1fa220815a7b7889d1dadc46f1205f846c5d410ae93708fbdb9b4ce2ef16"


def register():
    m = sys.modules[__name__]
    assert f.BANKS.setdefault(NAME, m) == m


def spec():
    assert sha256_file(ROOT / "prereg/v4_fourway.md") == PREREG
    return dict(
        protocol=PREREG,
        parent=sibling.spec(),
        script=sha256_file(__file__),
        eligibility=sha256_file(design.__file__),
        scorer=sha256_file(f.__file__),
    )


def select():
    index, _ = t.records.original(t.STORAGE, "revised-original")
    pool = {}
    for q, pair in sibling.omitted.lookup(t.STORAGE).items():
        row = design.identify(index[q], pair)
        if row:
            pool[q] = row
    del index
    assert len(pool) == 42260
    assert (
        sum(s.split for s in pool.values()) == 12632
        and sum(s.double for s in pool.values()) == 484
    )
    chosen = design.enroll(pool)
    raw = {}
    norm = {}
    # Compare against all four options of the actual source. The frozen indices
    # above contain only hashes, ratings and categorical fields.
    for doc in t.records.rows("revised-original", t.STORAGE):
        q = t.records.identifier(doc["instruction"])
        if q not in pool:
            continue
        assert q not in norm
        norm[q] = t.normalize(doc["instruction"])
        if q not in chosen:
            continue
        opts = doc["completions"]
        assert len(opts) == 4
        answers = tuple(x["response"] for x in opts)
        assert len(set(answers)) == 4
        g = tuple(
            sum(float(z["annotations"][a]["Rating"]) for a in t.records.AXES) / 4
            for z in opts
        )
        h = tuple(float(z["overall_score"]) for z in opts)
        assert (g, h) == pool[q].grades
        assert tuple(x["model"] for x in opts) == pool[q].authors
        raw[q] = doc["instruction"], answers
    assert set(raw) == set(chosen) and set(norm) == set(pool)
    # Independently rejoin exact prompt and answer strings via Python's JSON parser.
    lookup = {v[0]: q for q, v in raw.items()}
    for idx, name in enumerate(FILES):
        path = t.records.get(t.STORAGE, t.heads.models()[name]["pairs"])
        seen = set()
        with path.open("rb") as stream:
            for line in stream:
                r = json.loads(line)
                a, b = r["chosen"], r["rejected"]
                if len(a) != 2 or a[0]["content"] not in lookup:
                    continue
                q = lookup[a[0]["content"]]
                assert a[0] == b[0] and a[0]["role"] == "user" and len(b) == 2
                assert a[1]["role"] == b[1]["role"] == "assistant" and q not in seen
                w, l = pool[q].roles[idx]
                assert (
                    raw[q][1][w] == a[1]["content"] and raw[q][1][l] == b[1]["content"]
                )
                seen.add(q)
        assert seen == set(chosen)
    pred, n = design.predict(pool, chosen, norm)
    print("source verified", len(chosen), "metadata fit", n, flush=True)
    return chosen, {q: pool[q] for q in chosen}, raw, pred, n


def encode(sp, rows, threads):
    inputs = []
    for p, opts in rows:
        for txt in opts:
            inputs.append((p, txt))
    for j in range(0, len(inputs), 256):
        codes = list(t.encode(sp, inputs[j : j + 256], threads))
        for pos in range(0, len(codes), 4):
            part = codes[pos : pos + 4]
            assert len(part) == 4
            bad = sorted(set(e for e, _ in part) - {"keep"})
            if bad:
                yield "_".join(bad), None
                continue
            seq = [z[0] for _, z in part]
            n = part[0][1][1]
            assert all(x[:n] == seq[0][:n] for x in seq) and all(
                v[1] == n for _, v in part
            )
            if len({tuple(x) for x in seq}) != 4:
                yield "collision", None
                continue
            yield "keep", (n, seq)


def pack(chosen, pool, raw, pred, sp, threads):
    count = Counter()
    qs = []
    orig = {}
    for q, (why, v) in zip(
        chosen, encode(sp, [raw[q] for q in chosen], threads), strict=True
    ):
        count["original_" + why] += 1
        if v is not None:
            qs.append(q)
            orig[q] = v
    norm = {q: t.normalize(raw[q][0]) for q in qs}
    alt = design.shifts({q: v[0] for q, v in orig.items()}, norm)
    offsets = [0]
    prefix = []
    tokens = array("i")
    assigned = np.full((len(qs), 3, 4), -1, np.int32)

    def add(row, kind, n, seq):
        for j, ids in enumerate(seq):
            assigned[row, kind, j] = len(prefix)
            prefix.append(n)
            tokens.extend(ids)
            offsets.append(len(tokens))

    for row, q in enumerate(qs):
        add(row, 0, *orig[q])
    for kind, name in enumerate(CONTEXTS[1:], 1):
        wanted = [(row, q) for row, q in enumerate(qs) if kind == 1 or q in alt]
        pairs = [("" if kind == 1 else raw[alt[q]][0], raw[q][1]) for _, q in wanted]
        count[name + "_unmatched"] = len(qs) - len(wanted)
        for (row, q), (why, tup) in zip(
            wanted, encode(sp, pairs, threads), strict=True
        ):
            if why != "keep":
                count[name + "_" + why] += 1
                continue
            n, seq = tup
            n0, prior = orig[q]
            if kind == 2:
                assert n == n0
            if seq[0][:n] == prior[0][:n0]:
                count[name + "_same"] += 1
                continue
            if any(a[n:] != b[n0:] for a, b in zip(seq, prior, strict=True)):
                count[name + "_suffix"] += 1
                continue
            count[name + "_keep"] += 1
            add(row, kind, n, seq)
    g = {}
    panels = np.asarray([chosen[q] for q in qs], np.bool_)
    a = dict(
        q=np.asarray(prefix, np.int32),
        tokens=np.asarray(tokens, np.int32),
        offset=np.asarray(offsets, np.int64),
    )
    extra = dict(
        panel=panels,
        query_group=np.asarray([g.setdefault(norm[q], len(g)) for q in qs], np.int32),
        role=np.asarray([pool[q].roles for q in qs], np.int8),
        grade=np.asarray([pool[q].grades for q in qs], np.float64),
        metadata=np.asarray([pred[q] for q in qs], np.float64),
        doc=assigned,
    )
    stats = dict(
        enrolled=len(chosen),
        eligible=len(qs),
        distinct=len(g),
        counts=dict(count),
        tokens=len(tokens),
        documents=len(prefix),
        requested=dict(
            zip(PANELS, np.sum(list(chosen.values()), axis=0).tolist(), strict=True)
        ),
        groups=dict(zip(PANELS, panels.sum(axis=0).tolist(), strict=True)),
        overlap={
            "_".join([PANELS[i], PANELS[j]]): int((panels[:, i] & panels[:, j]).sum())
            for i, j in combinations(range(3), 2)
        },
    )
    return a, extra, stats


def validate(a, extra):
    off = a["offset"]
    n = a["q"]
    x = a["tokens"]
    assert len(n) + 1 == len(off) and off[0] == 0 and off[-1] == len(x)
    assert np.all(np.diff(off) <= 2048) and np.all(np.diff(off) > n + 1) and n.min() > 0
    assert np.all(x[off[:-1]] == 1) and np.all(x[off[1:] - 1] == 2)
    if not extra:
        return
    doc = extra["doc"]
    assert doc.shape == (len(extra["query_group"]), 3, 4)
    assert (doc[:, 0, :] >= 0).all() and np.all(
        (doc >= 0).any(-1) == (doc >= 0).all(-1)
    )
    assert np.array_equal(np.sort(doc[doc >= 0]), np.arange(len(n)))
    r = extra["role"]
    grade = extra["grade"]
    assert r.min() >= 0 and r.max() < 4
    assert np.array_equal(r[:, :, 0], grade.argmax(axis=2))
    assert (np.take_along_axis(grade, r[:, :, 1:], 2)[:, :, 0] < np.max(grade, 2)).all()
    mask = extra["panel"]
    assert np.all(mask.any(axis=1))
    shared = mask[:, 1] | mask[:, 2]
    assert np.all(r[shared, 0, 0] == r[shared, 1, 0]) and np.all(
        r[shared, 0, 1] != r[shared, 1, 1]
    )
    for j in range(2):
        a, b = np.take_along_axis(grade[:, j], r[:, :, 1], axis=1).T
        assert np.all(np.maximum(a, b)[shared] < grade[:, j, :].max(axis=1)[shared])
        assert np.array_equal(a[mask[:, 2]], b[mask[:, 2]])
    for original, empty, shift in doc:
        for kind, alt in enumerate([empty, shift], 1):
            if alt[0] < 0:
                continue
            for i, j in zip(original, alt, strict=True):
                if kind == 2:
                    assert n[i] == n[j]
                assert np.array_equal(
                    x[off[i] + n[i] : off[i + 1]], x[off[j] + n[j] : off[j + 1]]
                )
                assert not np.array_equal(
                    x[off[i] : off[i] + n[i]], x[off[j] : off[j] + n[j]]
                )


def enroll(threads):
    if LOCK.is_file():
        load()
        return
    conf = spec()
    chosen, pool, raw, pred, n = select()
    a, b, stats = pack(chosen, pool, raw, pred, t.tokenizer(), threads)
    validate(a, b)
    DATA.mkdir(parents=True, exist_ok=True)

    def dump(vals):
        return {k: t.record(DATA, k, v) for k, v in vals.items()}

    rc = dict(spec=conf, summary=stats, metadata_fit=n, arr=dump(a), extra=dump(b))
    print(stats, flush=True)
    print(save_json(LOCK, rc), flush=True)
    load()


def load(include=True):
    r = load_json(LOCK)
    assert spec() == r["spec"]

    def get(group):
        out = {}
        for k, v in r[group].items():
            path = DATA / (k + ".npy")
            assert sha256_file(path) == v
            out[k] = np.load(path, allow_pickle=False, mmap_mode="r")
        return out

    a, b = get("arr"), get("extra") if include else {}
    validate(a, b)
    return a, b, r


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
