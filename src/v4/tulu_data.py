"""Prepare anonymous held and exposed comparisons for the public 13B readout."""

from collections import Counter, defaultdict
from itertools import combinations
import argparse
import sys
import numpy as np

from tiebench import hx, sha256_file, load_json, save_json
from . import ROOT, NEW, REPORT, RUN
from . import uf_external_data as arenas

DEMO = ROOT / "demo/preference"
sys.path.insert(0, str(DEMO))
import heads
import orientation as hs
import records
from fetch import get

STORAGE = NEW / "lineage/cache"
OUT = REPORT / "public_orientation"
LOCAL = RUN / "public_orientation"
DATA = LOCAL / "inputs"
LOCK = OUT / "enrollment.json"
PROTO = "93c1664a9bac2d3229b0335735fa95c570ad544bedf463a58449ee6b66947883"
DIRECT = "57741e3c0ac4bebeab4e71eba9757b763cd8d71670b2337b5a4cd8b5d965b74a"
SOURCE = "35e72f31862e6028e9c4f2a42df3ccbd9a9d7e1702fbae9a6ccfa61854525af9"
ARENA = "8cfab3ae6d67d1c2edba390e50eeea8971834f58db481e4b9bf1d25ba72f9e90"
MODELS = ("base", "help", "prm", "mean", "overall", "arena23", "arena24", "hh")
MAX = 2048


def spec():
    assert sha256_file(ROOT / "prereg/v4_head_readout.md") == PROTO
    assert sha256_file(ROOT / "prereg/v4_direct_public.md") == DIRECT
    assert sha256_file(REPORT / "history/orientation.json") == SOURCE
    assert sha256_file(arenas.LOCK) == ARENA
    assert sorted(MODELS) == sorted(heads.models())
    return dict(
        protocol=PROTO,
        direct=DIRECT,
        models=heads.ROOT,
        scope=SOURCE,
        max_tokens=MAX,
        arena=ARENA,
        annotation=hs.RAW,
        pair=records.SIGNATURE,
        program=sha256_file(__file__),
        code={n: sha256_file(DEMO / (n + ".py")) for n in ("heads", "orientation", "records", "fetch")},
    )


def normalize(s):
    return hx(" ".join(s.split()))


class Pool:
    def __init__(self):
        self.lookup = {}
        self.docs = []
        self.queries = []
        self.comps = []
        self.exposed = set()
        self.count = Counter()

    def add_document(self, q, a):
        k = hx([q, a])
        if k not in self.lookup:
            self.lookup[k] = len(self.docs)
            self.docs.append((q, a))
            self.queries.append(normalize(q))
        return self.lookup[k]

    def pair(self, k, q, a, b, external=False):
        self.count[k + "_requested"] += 1
        if external and normalize(q) in self.exposed:
            self.count[k + "_overlap"] += 1
            return
        if a == b:
            self.count[k + "_same"] += 1
            return
        if not a or not b or not q:
            self.count[k + "_empty"] += 1
            return
        i, j = self.add_document(q, a), self.add_document(q, b)
        assert self.queries[i] == self.queries[j]
        self.comps.append((k, i, j))


def main_release(pool):
    data = hs.ratings(STORAGE, False)
    pairs = list(hs.lines(get(STORAGE, heads.models()["help"]["pairs"])))
    pool.exposed = {normalize(hs.pair(r)[0]) for r in pairs}
    for r in pairs:
        q, a, b = hs.pair(r)
        g = data.get(q)
        state, loc = hs.match(g, a, b)
        pool.count["source_" + state] += 1
        if state != "distinct":
            continue
        i, j = loc
        A, B = g[i][1][:4], g[j][1][:4]
        scores = [sum(v[:4]) for _, v, _ in g]
        assert scores[i] == min(scores)
        if scores[i] == scores[j]:
            pool.pair("ties", q, a, b)
            continue
        pool.pair("inverted", q, a, b)
        if all(v < z for v, z in zip(A, B)):
            pool.pair("dominated", q, a, b)
        for n, item in enumerate(g):
            if n not in (i, j):
                if scores[n] == scores[i]:
                    pool.pair("picked_min", q, a, item[0])
                if scores[n] == scores[j]:
                    pool.pair("picked_neg", q, b, item[0])
        for n, s in enumerate(scores):
            if s == max(scores):
                pool.pair("max_instead", q, g[n][0], a)
    assert (
        pool.count["inverted_requested"],
        pool.count["ties_requested"],
        pool.count["dominated_requested"],
    ) == (7168, 955, 1478)
    for q, g in data.items():
        if {r[-1] for r in g} != {"validation"} or len(g) != len({r[0] for r in g}):
            continue
        s = [sum(r[1][:4]) for r in g]
        for i, j in combinations(range(len(g)), 2):
            if s[i] == s[j]:
                continue
            if s[i] < s[j]:
                i, j = j, i
            a, b = g[i][0], g[j][0]
            pool.pair("valid", q, a, b, True)
            if s[i] == max(s) and s[j] == min(s) and s.count(s[i]) == s.count(s[j]) == 1:
                pool.pair("valid_extremes", q, a, b, True)


def other(pool):
    for r in records.rows("helpsteer2-preference", STORAGE):
        a, b = r["response_1"], r["response_2"]
        vote = r["preference_strength"]
        assert vote in range(-3, 4) and r["split"] in ("train", "val")
        if vote > 0:
            a, b = b, a
        if vote == 0:
            pool.pair("hs2_draw", r["prompt"], a, b, True)
        else:
            pool.pair("hs2", r["prompt"], a, b, True)
            if r["split"] == "val":
                pool.pair("hs2_valid", r["prompt"], a, b, True)
    for r in records.rows("revised-test", STORAGE):
        pair = hs.pair(r)
        if pair is not None and r["score_chosen"] > r["score_rejected"]:
            pool.pair("h4", *pair, True)
    docs = arenas.load_frame("arena", "docs")
    for r in arenas.load_frame("arena", "pairs"):
        k = r["vote"]
        if k == 2:
            continue
        assert k in (0, 1)
        l, h = [docs[ix] for ix in r["which"]]
        assert l["q"] == h["q"]
        a, b = (l, h) if k == 0 else (h, l)
        pool.pair("arena", l["q"], a["a"], b["a"], True)
    for r in records.rows("tulu-prm", STORAGE):
        pool.pair("prm", *hs.pair(r), True)


def tokenizer():
    import sentencepiece

    sp = sentencepiece.SentencePieceProcessor(
        model_file=str(heads.small(STORAGE, "base", "tokenizer.model", False))
    )
    assert (sp.bos_id(), sp.eos_id(), len(sp)) == (1, 2, 32000)
    return sp


def encode(sp, batch, threads):
    prefixes = [f"<|user|>\n{q}\n<|assistant|>\n" for q, _ in batch]
    full = [p + a for p, (_, a) in zip(prefixes, batch, strict=True)]
    lengths = sp.encode(prefixes, out_type=int, num_threads=threads)
    ids = sp.encode(full, out_type=int, num_threads=threads)
    for q, t in zip(lengths, ids, strict=True):
        if not q or len(t) == len(q):
            yield "empty", None
        elif len(t) + 2 > MAX:
            yield "long", None
        elif t[: len(q)] != q:
            yield "prefix", None
        else:
            yield "keep", ([1, *t, 2], len(q) + 1)


def filtered(pool, enc):
    idx = {}
    groups = defaultdict(list)
    counts = defaultdict(Counter)
    keep = []
    for k, i, j in pool.comps:
        a, x = enc[i]
        b, y = enc[j]
        if a != "keep" or b != "keep":
            counts[k]["excluded_" + "_".join(sorted({a, b} - {"keep"}))] += 1
            continue
        assert x[1] == y[1] and x[0][: x[1]] == y[0][: y[1]]
        if x[0] == y[0]:
            counts[k]["token_equal"] += 1
            continue
        for v in (i, j):
            if v not in idx:
                idx[v] = len(keep)
                keep.append(v)
        groups[k].append([idx[i], idx[j]])
        counts[k]["eligible"] += 1
    assert sum(sum(x.values()) for x in counts.values()) == len(pool.comps)
    return keep, groups, counts


def pack(pool, enc):
    keep, groups, counts = filtered(pool, enc)
    qmap = {}
    records_id = [qmap.setdefault(pool.queries[i], len(qmap)) for i in keep]
    for k, v in groups.items():
        counts[k]["prompts"] = len({records_id[i] for i, j in v})
        assert all(records_id[i] == records_id[j] for i, j in v)
    token = []
    offsets = [0]
    prefix = []
    for j in range(0, len(keep), 256):
        block = []
        for i in keep[j : j + 256]:
            text, n = enc[i][1]
            block.extend(text)
            prefix.append(n)
            offsets.append(offsets[-1] + len(text))
        token.append(np.asarray(block, np.int32))
    arrays = dict(
        tokens=np.concatenate(token),
        offset=np.asarray(offsets, np.int64),
        q=np.asarray(prefix, np.int32),
        query=np.asarray(records_id, np.int32),
    )
    ids = {k: np.asarray(v, np.int64) for k, v in groups.items()}
    assert len(arrays["tokens"]) == arrays["offset"][-1]
    return (
        arrays,
        ids,
        dict(
            input=dict(pool.count),
            retained={k: dict(s) for k, s in counts.items()},
            docs=len(keep),
            ids=len(qmap),
            tokens=int(offsets[-1]),
            before=len(pool.docs),
        ),
    )


def record(root, name, a):
    target = root / (name + ".npy")
    np.save(target, a, allow_pickle=False)
    return sha256_file(target)


def enroll(threads):
    cfg = spec()
    if LOCK.exists():
        load()
        return
    pool = Pool()
    main_release(pool)
    other(pool)
    print("documents", len(pool.docs), "comparisons", len(pool.comps), flush=True)
    sp = tokenizer()
    enc = []
    for start in range(0, len(pool.docs), 512):
        enc.extend(encode(sp, pool.docs[start : start + 512], threads))
    arrays, groups, report = pack(pool, enc)
    assert all(
        k in groups
        for k in (
            "inverted",
            "dominated",
            "ties",
            "picked_min",
            "picked_neg",
            "valid",
            "valid_extremes",
            "hs2",
            "hs2_draw",
            "hs2_valid",
            "arena",
            "h4",
            "prm",
        )
    )
    DATA.mkdir(parents=True, exist_ok=True)
    rc = dict(
        spec=cfg,
        stats=report,
        arr={k: record(DATA, k, v) for k, v in arrays.items()},
        panels={k: record(DATA, k, v) for k, v in groups.items()},
    )
    print(report, flush=True)
    print("enrollment", save_json(LOCK, rc), flush=True)
    load()


def load(include=True):
    r = load_json(LOCK)
    assert r["spec"] == spec()

    def data(k, v):
        f = DATA / (k + ".npy")
        assert sha256_file(f) == v
        return np.load(f, allow_pickle=False, mmap_mode="r")

    z = {k: data(k, v) for k, v in r["arr"].items() if include or k != "query"}
    groups = {k: data(k, v) for k, v in r["panels"].items()} if include else {}
    n = r["stats"]["docs"]
    assert len(z["q"]) == n and len(z["offset"]) == n + 1 and z["offset"][0] == 0
    assert z["offset"][-1] == len(z["tokens"]) and np.all(z["q"] + 2 <= np.diff(z["offset"]))
    assert np.all(np.diff(z["offset"]) <= MAX)
    assert np.all(z["tokens"][z["offset"][:-1]] == 1) and np.all(z["tokens"][z["offset"][1:] - 1] == 2)
    return z, groups, r


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--threads", type=int, default=1, choices=(1, 2, 3, 4))
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    if args.check:
        print(load()[2]["stats"])
    else:
        enroll(args.threads)
