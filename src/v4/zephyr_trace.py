"""An output-layer test with independent H4 prompts and disjoint token halves."""

from collections import Counter
import argparse
import json
import struct
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as sp

from tiebench import model_path, sha256_file, save_json, load_json, hx
from . import ROOT, REPORT
from . import uf_negative as n, uf_revision as v
from .tulu_data import DEMO
import decisions as dec
from decisions import d

PROTO = "cde811c05207771709e986cc7199c1fd5f205177e0d3db195751f4b4522f3ba2"
TOKENIZER = "dadfd56d766715c61d2ef780a525ab43b8e6da4de6865bda3d95fdef5e134055"
PATH = REPORT / "history/zephyr_trace.json"
V = 32000


def readout(tag):
    folder = model_path(tag)
    meta = load_json(folder / "model.safetensors.index.json")
    name = meta["weight_map"]["lm_head.weight"]
    target = folder / name
    assert sha256_file(target) == v.verify()["models"][tag]["weights"][name]
    with target.open("rb") as f:
        count = struct.unpack("<Q", f.read(8))[0]
        assert 0 < count < 32 * 1024**2
        spec = json.loads(f.read(count))["lm_head.weight"]
    lo, hi = spec["data_offsets"]
    assert spec["shape"] == [V, 4096] and spec["dtype"] == "BF16" and hi - lo == 2 * V * 4096
    a = np.memmap(target, dtype="<u2", mode="r", offset=8 + count + lo, shape=(V, 4096))
    mat = np.empty(a.shape, dtype=np.float32)
    for j in range(0, V, 512):
        mat[j : j + 512] = (a[j : j + 512].astype("<u4") << 16).view("<f4")
    assert np.isfinite(mat).all()
    return mat, dict(
        file=name,
        sha256=v.verify()["models"][tag]["weights"][name],
        offset=8 + count + lo,
        digest=d.sha256(a).hexdigest(),
    )


def data(tag, split):
    filename = v.VERS[tag].format(split) + ".parquet"
    path = v.locate(filename)
    assert sha256_file(path) == v.verify()["files"][filename]["sha256"]
    names = ("prompt", "chosen", "rejected", "score_chosen", "score_rejected")
    for batch in pq.ParquetFile(path).iter_batches(512, columns=names, use_threads=False):
        for r in batch.to_pylist():
            q, a, b, x, y = (r[c] for c in names)
            assert a[:-1] == b[:-1] and len(a) == len(b) == 2 and a[0]["content"] == q
            yield q, a[-1]["content"], b[-1]["content"], x, y


def panels():
    groups = n.read()
    docs = n.read(answers=True)
    scored = set()
    rows = {}
    for k in (
        "exchange_train_train",
        "reversal",
        "original",
        "lower_oct24_train",
        "lower_current_train",
        "lower_oct24_test",
        "lower_current_test",
    ):
        panel = []
        for z in groups[k]:
            # The seven comparisons missing in one revised seed are outside the same-sample contrast.
            if k == "exchange_train_train" and len(z["new_batches"]) != 3:
                continue
            for i, j in z["pairs"]:
                x, y = docs[i], docs[j]
                assert x["q"] == y["q"] and x["a"] != y["a"]
                key = v.norm(x["q"])
                scored.add(key)
                tags = ("strict",) if z.get("strict", False) else ()
                if k.startswith("lower"):
                    x, y = y, x
                # Exchange stores revised reject then historical reject.
                panel.append((key, 0, x["a"], y["a"], tags))
        rows[k] = panel
    assert len(rows["exchange_train_train"]) == 6954 and len(rows["reversal"]) == 229
    forbidden = {v.norm(q) for tag in n.SETS for q, *_ in data(tag, "test")}
    maps = {}
    for tag in n.SETS:
        by_q = {}
        for q, a, b, x, y in data(tag, "train"):
            key = v.norm(q)
            if key in forbidden or not key:
                continue
            by_q[key] = None if key in by_q or a == b or not x > y else (q, a, b)
        maps[tag] = by_q
    anchors = []
    held = []
    stats = Counter()
    for k, pair in maps[n.OLD].items():
        if pair is None or maps[n.NEW].get(k) != pair:
            continue
        stats["strict_identical"] += 1
        if k in scored:
            stats["also_tested"] += 1
            continue
        dest = held if v.key("z-check-1|" + k)[0] < 51 else anchors
        dest.append((k, 0, *pair[1:], ()))
    assert anchors and held
    rows["stable"] = held
    assert not {x[0] for x in anchors}.intersection(r[0] for values in rows.values() for r in values)
    assert len({r[0] for r in anchors}) == len(anchors)
    stats["stable_anchors"] = len(anchors)
    stats["stable_held"] = len(held)
    print(dict(stats), flush=True)
    return anchors, rows, dict(stats)


def calc(heads, h):
    cpos, cneg = d.counts(h)[0]
    pieces = dec.piece_groups(V)
    c = np.column_stack([dec.coordinates(cpos, cneg, "tail", pieces != side) for side in (0, 1)])
    assert (c[pieces == 0, 0] == 0).all() and (c[pieces == 1, 1] == 0).all()
    projs = {}
    for name, a in heads.items():
        hidden = dec.units(a.T @ c)
        score = a @ hidden
        projs[name] = score[np.arange(V), pieces]
    projs["lexical"] = (cpos - cneg) / np.maximum(cpos + cneg, 1)
    return pieces, projs


def analyze(h, pieces, coefs):
    length = h["length"][:, 0] - h["length"][:, 1]
    f = d.features(h)
    total = d.counts(h)[0].sum(0)

    def score(key, z):
        if key == "lexical":
            return dscore(z)
        parts = [dec.influence(total, z, "tail", pieces == half) for half in (0, 1)]
        assert (parts[0][pieces == 1] == 0).all() and (parts[1][pieces == 0] == 0).all()
        return dscore(parts[0] + parts[1])

    def dscore(z):
        return dec.value(h, f, z)

    values = {key: score(key, z) for key, z in coefs.items()}
    values.update(longer=length, shorter=-length)
    result = {}
    for k, x in values.items():
        a = dec.describe(h, x)
        for name, sel in dec.indicators(h).items():
            if not sel.any():
                continue
            _, ix = np.unique(h["group"][sel], return_inverse=True)
            means = np.bincount(ix, weights=dec.wins(x[sel])) / np.bincount(ix)
            a[name]["by_prompt"] = dec.stats(means, np.arange(len(means)))
        result[k] = a
    paired = {k: dec.compare(h, values["change"], val) for k, val in values.items() if k != "change"}
    return dict(scores=result, paired=paired)


def run(check):
    assert sha256_file(ROOT / "prereg/v4_zephyr_trace.md") == PROTO
    assert d.heads.digest(DEMO / "decisions.py") == sha256_file(dec.__file__)
    assert all(sha256_file(model_path(k) / "tokenizer.model") == TOKENIZER for k in ("zs", "zd"))
    tok = sp.SentencePieceProcessor(model_file=str(model_path("zs") / "tokenizer.model"))
    assert len(tok) == V
    rows, records, counts = panels()
    h = d.join(rows, tok)
    weights = {}
    a, weights["zs"] = readout("zs")
    b, weights["zd"] = readout("zd")
    pieces, coefs = calc({"change": b - a, "sft": a, "dpo": b}, h)
    out = {}
    for k, rec in records.items():
        z = d.join(rec, tok)
        out[k] = analyze(z, pieces, coefs)
        print(
            k,
            {j: round(x["all"]["by_prompt"]["value"], 5) for j, x in out[k]["scores"].items()},
            flush=True,
        )
    envelope = dict(
        protocol=PROTO,
        negative=sha256_file(n.CARD),
        anchor=hx([v.key(r[0]).hex() for r in rows]),
        weights=weights,
        counts=counts,
        panels=out,
        program=sha256_file(__file__),
        engine=[sha256_file(x.__file__) for x in (dec, d, dec.prior, d.exposure)],
        tokenizer=TOKENIZER,
    )
    if check or PATH.exists():
        dec.prior.verify(envelope, load_json(PATH))
    else:
        print(save_json(PATH, envelope), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
