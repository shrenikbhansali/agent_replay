"""Same question and answers, different orientation in two public preference datasets."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from tiebench import sha256_file, save_json, load_json
from . import ROOT, RUN, REPORT
from . import tulu_data as t
from .tulu_data import records, heads, STORAGE

import omitted
from omitted import d, dec

OUT = REPORT / "sibling"
LOCAL = RUN / "sibling"
DATA = LOCAL / "inputs"
LOCK = OUT / "enrollment.json"
PROTOCOL = "d9e6aeafbb003b6c9cbb82568b2df849dc1958217517feae612d3ad79398d170"
REF = REPORT / "history/head_readout.json"
READER = REPORT / "history/conflict.json"
MODELS = ("base", "mean", "overall", "prm", "help")
KEYS = (
    "conflict",
    "same",
    *(a + "_" + b for a in ("mean", "overall") for b in ("positive", "negative", "unused")),
)


def spec():
    assert sha256_file(ROOT / "prereg/v4_sibling.md") == PROTOCOL
    assert sha256_file(REF) == d.CENSUS
    return dict(
        protocol=PROTOCOL,
        projection=sha256_file(READER),
        parent=t.spec(),
        method=sha256_file(__file__),
        graph={
            Path(k.__file__).name: sha256_file(k.__file__)
            for k in (omitted, d, dec, d.exposure, dec.prior)
        },
    )


def release(name):
    table = {}
    seen = defaultdict(set)
    path = records.get(STORAGE, heads.models()[name]["pairs"])
    for r in records.streams(path):
        label, texts = d.exposure.pair(r)
        if texts is None or label != "different_text":
            continue
        pre = r["chosen"][:-1]
        assert len(pre) == 1 and pre[0]["role"] == "user"
        q = pre[0]["content"]
        x, y = (records.identifier(v) for v in texts)
        uid = records.identifier(q)
        for i, u in enumerate((x, y)):
            seen[uid, u].add(1 if i == 0 else -1)
        k = d.key("group", pre), min(x, y), max(x, y)
        table[k] = None if k in table else (q, *texts)
    return table, seen


def project(rows, sp):
    """Calculate independently and reproduce the frozen prediction at every pair."""
    h = d.join(rows, sp)
    n = d.counts(h)[0].sum(0)
    cal, proj = omitted.cached(STORAGE, REF)
    f = d.features(h)

    def one(name):
        z = dec.direction(proj, cal, name, "tail", ("mean", "overall"))
        return dec.value(h, f, dec.influence(n, z, "tail"))

    y = one("mean") - one("overall")
    ref = load_json(READER)["panels"]["reverse_mean_overall"]["score"]["tail"]["interaction"]
    for k in ("all", "near", "equal", "left_short", "left_long"):
        mask = dec.indicators(h)[k]
        assert mask.sum() == ref[k]["accuracy"]["n"]
        assert abs(dec.wins(y[mask]).mean() - ref[k]["accuracy"]["value"]) < 1e-8
    return y, h["length"]


def sources(sp):
    panels = defaultdict(list)
    a, b = release("mean"), release("overall")
    others = {"mean": b[1], "overall": a[1]}
    for key, (q, x, y) in ((k, v) for k, v in a[0].items() if v is not None):
        match = b[0].get(key)
        if match is None:
            continue
        assert match[0] == q and match[1:] in ((x, y), (y, x))
        panels["same" if match[1] == x else "conflict"].append((q, x, y))
    assert (len(panels["conflict"]), len(panels["same"])) == (2872, 10706)
    rows = [(records.identifier(q), 0, x, y, ()) for q, x, y in panels["conflict"]]
    pre, ln = project(rows, sp)
    assert len(set(x[0] for x in rows)) == len(rows)
    print("common comparisons and projection reproduced", len(rows), flush=True)
    _, equal = omitted.select(STORAGE)
    chosen = {
        k: sorted(v, key=lambda z: records.identifier("sibling-1|" + z[0]))[:2048]
        for k, v in equal.items()
    }
    ids = {r[0] for v in chosen.values() for r in v}
    prompts = {
        records.identifier(raw["instruction"]): raw["instruction"]
        for raw in records.rows("revised-original", STORAGE)
        if records.identifier(raw["instruction"]) in ids
    }
    assert len(prompts) == len(ids)
    flags = defaultdict(list)
    for k, v in chosen.items():
        seen = others[k.split("_")[0]]
        for q, _, x, y, _ in v:
            panels[k].append((prompts[q], x, y))
            flags[k].append(
                [
                    int(sign in seen.get((q, records.identifier(text)), ()))
                    for text in (x, y)
                    for sign in (1, -1)
                ]
            )
    assert set(panels) == set(KEYS)
    print("other comparisons", len(ids), flush=True)
    return panels, pre, ln, flags


def compile_bank(pool, sp, threads):
    """Map filtered document pairs back to the unfiltered signed scores."""
    panels, pre, ln, flags = sources(sp)
    look = {}
    for k in KEYS:
        look[k] = {}
        for j, (q, x, y) in enumerate(panels[k]):
            n = len(pool.comps)
            pool.pair(k, q, x, y)
            if n != len(pool.comps):
                entry = pool.comps[-1][1:]
                assert entry not in look[k]
                look[k][entry] = j
    enc = []
    for start in range(0, len(pool.docs), 512):
        enc.extend(t.encode(sp, pool.docs[start : start + 512], threads))
    keep, _, _ = t.filtered(pool, enc)
    data, groups, report = t.pack(pool, enc)
    aux = {}
    for k, v in groups.items():
        orig = [look[k][keep[i], keep[j]] for i, j in v]
        assert orig == sorted(set(orig))
        if k == "conflict":
            aux["trace"] = pre[orig]
            aux["length"] = ln[orig]
        if k in flags:
            aux["seen_" + k] = np.asarray(flags[k], np.int8)[orig]
    return data, groups, report, aux


def enroll(threads):
    cfg = spec()
    if LOCK.exists():
        load()
        return
    data, groups, stats, aux = compile_bank(t.Pool(), t.tokenizer(), threads)
    DATA.mkdir(parents=True, exist_ok=True)
    assert set(groups) == set(KEYS)

    def record(mapping):
        return {k: t.record(DATA, k, v) for k, v in mapping.items()}

    rc = dict(spec=cfg, stats=stats, arr=record(data), panels=record(groups), extra=record(aux))
    print(stats, flush=True)
    print("enrollment", save_json(LOCK, rc), flush=True)
    load()


def load(include=True):
    r = load_json(LOCK)
    assert spec() == r["spec"]

    def read(k, v):
        path = DATA / (k + ".npy")
        assert sha256_file(path) == v
        return np.load(path, allow_pickle=False, mmap_mode="r")

    z = {k: read(k, v) for k, v in r["arr"].items() if include or k != "query"}
    groups = {k: read(k, v) for k, v in r["panels"].items()} if include else {}
    aux = {k: read(k, v) for k, v in r["extra"].items()} if include else {}
    n = r["stats"]["docs"]
    assert len(z["q"]) == n and len(z["offset"]) == n + 1 and z["offset"][0] == 0
    assert z["offset"][-1] == len(z["tokens"]) and np.all(z["q"] + 2 <= np.diff(z["offset"]))
    assert np.all(np.diff(z["offset"]) <= t.MAX) and np.all(z["tokens"][z["offset"][:-1]] == 1)
    assert np.all(z["tokens"][z["offset"][1:] - 1] == 2)
    for k, v in groups.items():
        assert len(v) == r["stats"]["retained"][k]["eligible"] and np.all(
            np.ptp(z["query"][v], axis=1) == 0
        )
    return z, groups, r, aux


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=1)
    opt = p.parse_args()
    enroll(opt.threads)
