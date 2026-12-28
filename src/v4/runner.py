"""Reconstruct strictly graded top-to-bottom lists with two documented rejections."""

import argparse
from array import array
from collections import Counter
import json
import sys
import numpy as np

from tiebench import hx, sha256_file, save_json, load_json
from . import ROOT, REPORT, RUN
from . import fourway as fw, rubric_design as norm

f, t = fw.f, fw.t
MODELS = fw.MODELS
NAME = "runner"
OUT = REPORT / NAME
LOCK = OUT / "enrollment.json"
DATA = RUN / NAME / "inputs"
PROTOCOL = "ea566f758c3e581672aef3f9198befa2216ee4e34cd8a26972ffdda7aa54174d"


def register():
    m = sys.modules[__name__]
    assert f.BANKS.setdefault(NAME, m) is m


def spec():
    assert sha256_file(ROOT / "prereg/v4_runner.md") == PROTOCOL
    return dict(
        protocol=PROTOCOL,
        parent=fw.spec(),
        method=sha256_file(__file__),
        group=sha256_file(norm.__file__),
    )


def ranks(opts, pairs):
    if not opts or len(opts) != 4 or not pairs or any(k not in pairs for k in fw.FILES):
        return
    ids = [v[0] for v in opts]
    if len(set(ids)) != 4:
        return
    grades = [[v[i] for v in opts] for i in (2, 1)]
    if any(None in row or len(set(row)) != 4 for row in grades):
        return
    order, other = [
        sorted(range(4), key=row.__getitem__, reverse=True) for row in grades
    ]
    if order != other:
        return
    ranking = [ids[j] for j in order]
    roles = []
    for name in fw.FILES:
        p = pairs[name]
        if not p or p[0] != ranking[0] or p[1] not in ranking[1:]:
            return
        roles.append(ranking.index(p[1]))
    return order, roles, [[v[i] for i in order] for v in grades]


def select():
    index, _ = t.records.original(t.STORAGE, "revised-original")
    pairs = fw.sibling.omitted.lookup(t.STORAGE)
    keep = {q: a for q, p in pairs.items() if (a := ranks(index[q], p))}
    assert len(keep) == 3039
    assert fw.FILES == ("mean", "overall")
    print(
        "grade agreements",
        len(keep),
        grid([row[1] for row in keep.values()]),
        flush=True,
    )
    return keep


def original(keep):
    raw, aspects, authors = {}, {}, {}
    for doc in t.records.rows("revised-original", t.STORAGE):
        q = t.records.identifier(doc["instruction"])
        if q not in keep:
            continue
        assert q not in raw
        order, _, (means, overall) = keep[q]
        records = [doc["completions"][j] for j in order]
        answers = tuple(r["response"] for r in records)
        assert len(set(answers)) == 4
        scores = [
            [float(r["annotations"][k]["Rating"]) for k in t.records.AXES]
            for r in records
        ]
        assert [sum(z) / 4 for z in scores] == means
        assert [float(r["overall_score"]) for r in records] == overall
        raw[q] = doc["instruction"], answers
        aspects[q] = scores
        authors[q] = [r["model"] for r in records]
    assert set(raw) == set(keep)
    # Verify the exact assignments from the original chat-format files, independently
    # of the file indexes. Only hashes and aggregate diagnostics leave the private cache.
    for k, name in enumerate(fw.FILES):
        dest = t.records.get(t.STORAGE, t.heads.models()[name]["pairs"])
        seen = set()
        with dest.open("rb") as stream:
            for line in stream:
                r = json.loads(line)
                a, b = r["chosen"], r["rejected"]
                q = t.records.identifier(a[0]["content"])
                if q not in keep:
                    continue
                p, answers = raw[q]
                assert q not in seen and len(a) == len(b) == 2
                assert a[0] == b[0] and a[0]["role"] == "user" and a[0]["content"] == p
                assert a[1]["role"] == b[1]["role"] == "assistant"
                assert (
                    a[1]["content"] == answers[0]
                    and b[1]["content"] == answers[keep[q][1][k]]
                )
                seen.add(q)
        assert seen == set(keep)
    return raw, aspects, authors


def grid(roles):
    x = np.array(roles, int)
    assert x.shape == (len(x), 2) and (x >= 1).all() and (x <= 3).all()
    return (
        np.bincount((x[:, 0] - 1) * 3 + x[:, 1] - 1, minlength=9).reshape(3, 3).tolist()
    )


def pack(keep, raw, aspects, authors, sp, threads):
    keys = sorted(keep, key=lambda q: hx(["runner", q]))
    storage = array("i")
    offset, prefix, ok = [0], [], []
    total = Counter()
    inputs = []
    order = {}
    for q in keys:
        p, a = raw[q]
        order[q] = sorted(range(4), key=lambda i: hx(["runner-view", q, a[i]]))
        inputs.append((p, [a[i] for i in order[q]]))
    for q, (reason, enc) in zip(keys, fw.encode(sp, inputs, threads), strict=True):
        total[reason] += 1
        if enc is None:
            continue
        n, bodies = enc
        ok.append(q)
        for z in bodies:
            storage.extend(z)
            prefix.append(n)
            offset.append(len(storage))
    arr = dict(
        offset=np.array(offset, np.int64),
        q=np.array(prefix, np.int32),
        tokens=np.asarray(storage, np.int32),
    )
    names = sorted({a for q in ok for a in authors[q]})
    group = {}
    extra = dict(
        query_group=np.array(
            [group.setdefault(norm.group(raw[q][0]), len(group)) for q in ok]
        ),
        read=np.argsort(np.array([order[q] for q in ok], int), axis=1),
        role=np.array([keep[q][1] for q in ok], int),
        grade=np.array([keep[q][2] for q in ok], float),
        axes=np.array([aspects[q] for q in ok], float),
        generator=np.array([[names.index(a) for a in authors[q]] for q in ok]),
        chars=np.array([[len(a) for a in raw[q][1]] for q in ok], int),
    )
    summary = dict(
        before=grid([row[1] for row in keep.values()]),
        cells=grid(extra["role"]),
        authors=names,
        lists=len(ok),
        tokens=len(storage),
        eligibility=dict(total),
        groups=len(group),
    )
    return arr, extra, summary


def validate(a, b, st):
    off, x, p = a["offset"], a["tokens"], a["q"]
    n = st["lists"]
    assert (
        off[0] == 0
        and off[-1] == len(x) == st["tokens"]
        and len(p) == 4 * n == len(off) - 1
    )
    assert (x[off[:-1]] == 1).all() and (x[off[1:] - 1] == 2).all()
    assert (np.diff(off) <= 2048).all() and (np.diff(off) > p + 1).all()
    assert (np.ptp(p.reshape(n, 4), axis=1) == 0).all()
    if not b:
        return
    assert grid(b["role"]) == st["cells"] and len(set(b["query_group"])) == st["groups"]
    assert b["read"].shape == (n, 4) and np.all(
        np.sort(b["read"], axis=1) == np.arange(4)
    )
    assert (np.diff(b["grade"], axis=2) < 0).all()
    np.testing.assert_allclose(b["grade"][:, 0], b["axes"].mean(-1))
    for i in range(0, n * 4, 4):
        assert len({x[off[j] : off[j] + p[j]].tobytes() for j in range(i, i + 4)}) == 1
        assert len({x[off[j] : off[j + 1]].tobytes() for j in range(i, i + 4)}) == 4


def enroll(threads):
    if LOCK.exists():
        load()
        return
    conf = spec()
    keep = select()
    a, b, st = pack(keep, *original(keep), t.tokenizer(), threads)
    validate(a, b, st)
    DATA.mkdir(parents=True, exist_ok=True)

    def dump(arr):
        return {k: t.record(DATA, k, v) for k, v in arr.items()}

    print(st, flush=True)
    print(
        save_json(LOCK, dict(spec=conf, summary=st, arr=dump(a), extra=dump(b))),
        flush=True,
    )
    load()


def load(include=True):
    z = load_json(LOCK)
    assert z["spec"] == spec()

    def fetch(name):
        out = {}
        for k, v in z[name].items():
            p = DATA / (k + ".npy")
            assert sha256_file(p) == v
            out[k] = np.load(p, allow_pickle=False, mmap_mode="r")
        return out

    a, b = fetch("arr"), fetch("extra") if include else {}
    validate(a, b, z["summary"])
    return a, b, z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enroll", *MODELS))
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--precision", choices=f.PREC, default=f.PREC[0])
    args = parser.parse_args()
    register()
    if args.action == "enroll":
        enroll(args.threads)
    else:
        f.run(args.action, args.precision, kinds=[NAME])
