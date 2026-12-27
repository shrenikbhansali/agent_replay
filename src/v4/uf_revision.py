"""Public split overlap, alternative selection and weight provenance for H4."""

import argparse
import gzip
from hashlib import sha256
import subprocess

from tiebench import versions as ver, load_json, save_json, sha256_file, model_path, hx
from . import ORAL, ARCHIVE, ROOT, REPORT, NEW
from . import uf_join as u
from . import hidden_preference as h

PATH = REPORT / "history"
PRE = "2d01226e5120810f7b7c0fbc693c721e60f4bad3d32e422a2086f0307be6c665"
MANIFEST = PATH / "files.json"
PIN = "49db8c3ea316262ea07ddee306fd566bb92876cdbaf1f97ee46f9eac58ae46bd"
HOME = NEW / "revisions"
CARD = PATH / "overlap.json"
CACHE = HOME / "roles.json"
VERS = {"oct24": "24_{}", "oct27": "6_{}_prefs", "current": "0_{}_prefs"}


def verify():
    assert sha256_file(ROOT / "prereg/v4_version_check.md") == PRE
    assert sha256_file(MANIFEST) == PIN
    return load_json(MANIFEST)


def locate(filename):
    if filename.startswith("0_"):
        cur = ORAL / "h4" / filename[2:]
        if cur.exists():
            return cur
    return HOME / filename


def fetch():
    HOME.mkdir(parents=True, exist_ok=True)
    for name, meta in verify()["files"].items():
        dest = locate(name)
        if not dest.is_file():
            stage = dest.with_suffix(".partial")
            subprocess.run(
                ["curl", "-fsSL", "--max-time", "380", "--retry", "2", meta["url"], "-o", str(stage)],
                check=True,
            )
            assert stage.stat().st_size == meta["n"] and sha256_file(stage) == meta["sha256"]
            stage.replace(dest)
        assert dest.stat().st_size == meta["n"] and sha256_file(dest) == meta["sha256"]
    print("verified", len(verify()["files"]), "public files")


def weights():
    info = verify()
    out = {}
    for tag, z in info["models"].items():
        values = {}
        for key, val in z["weights"].items():
            p = model_path(tag) / key
            values[key] = sha256_file(p)
            assert values[key] == val
            print(tag, key, flush=True)
        out[tag] = dict(shards=len(values), match=True, release=z["release"], digest=hx(values))
    path = PATH / "weights.json"
    card = dict(manifest=PIN, status=out)
    if path.exists():
        assert load_json(path) == card
    else:
        print(save_json(path, card))


def key(text):
    return sha256(text.encode("utf-8")).digest()


def norm(text):
    return " ".join(text.split())


def load_file(tag, part):
    import pyarrow.parquet as pq

    f = locate(VERS[tag].format(part) + ".parquet")
    cols = ["prompt", "chosen", "rejected", "score_chosen", "score_rejected"]
    raw, normalized = [], []
    for batch in pq.ParquetFile(f).iter_batches(1024, columns=cols, use_threads=False):
        for z in batch.to_pylist():
            q, a, b, x, y = [z[col] for col in cols]
            assert a[0]["content"] == q == b[0]["content"]
            assert len(a) == len(b) == 2
            assert a[1]["role"] == b[1]["role"] == "assistant"
            s = (q, a[1]["content"], b[1]["content"])
            raw.append(tuple(map(key, s)) + (x, y))
            normalized.append(tuple(key(norm(w)) for w in s) + (x, y))
    print(tag, part, len(raw), flush=True)
    return dict(exact=raw, normalized=normalized)


def original(historical):
    from orjson import loads

    info = load_json(u.CARD)
    values = {}
    for label in u.FILES:
        if historical:
            path = locate(label + ".jsonl")
            op = open
        else:
            path = ARCHIVE / ".bench/ac1231" / (label + ".jsonl.gz")
            assert sha256_file(path) == info["files"][label]
            op = gzip.open
        with op(path, "rb") as stream:
            for line in stream:
                r = loads(line)
                k = key(r["instruction"])
                if k in values:
                    values[k] = None
                else:
                    values[k] = [
                        (float(c["overall_score"]), key(c["response"]), c["model"])
                        for c in r["completions"]
                    ]
    return values


def matricize(data):
    results = {}
    for method in ("exact", "normalized"):
        by_source = {}
        for source, bank in data.items():
            index = ver.index(bank[method])
            by_source[source] = {
                target: ver.overlap(y[method], index) for target, y in data.items() if source != target
            }
        results[method] = by_source
    return results


def roles(data):
    result = {}
    for t in ("strict", "ties", "related"):
        rows, items, groups, _, _ = h.load_pairs(t)
        assert len(rows) == len(items) == len(groups)
        for v in VERS:
            lookup = ver.index(data[v + "_train"]["exact"])
            items0 = []
            for row, (left, right) in zip(rows, items, strict=True):
                pair = tuple(map(key, [row["prompt"], left, right]))
                r = ver.role(pair, lookup)
                if r["status"] not in ("absent", "multiple", "identical"):
                    train = lookup[pair[0]][0]
                    r["training_tie"] = train[3] == train[4]
                items0.append(r)
            result.setdefault(t, {})[v] = items0
    return result


def run():
    fetch()
    data = {v + "_" + s: load_file(v, s) for v in VERS for s in ("test", "train")}
    overlaps = matricize(data)
    print("oct24 -> current test", overlaps["exact"]["oct24_train"]["current_test"], flush=True)
    print("oct24 -> oct27", overlaps["exact"]["oct24_train"]["oct27_train"], flush=True)
    idx = roles(data)
    replay = {}
    for v in (True, False):
        raw = original(v)
        for sample, tab in data.items():
            if sample.startswith("oct") != v:
                continue
            rec = ver.replay(tab["exact"], raw)
            print(sample, rec["n"], rec["counts"]["match_scores"], rec["positions"]["all"], flush=True)
            replay[sample] = rec
        del raw
    summary = dict(
        plan=PRE,
        manifest=PIN,
        helper=sha256_file(ver.__file__),
        source=sha256_file(__file__),
        current=sha256_file(u.CARD),
        pairs=sha256_file(REPORT / "hidden_preference.json"),
        overlap=overlaps,
        replay=replay,
        signature=hx(idx),
    )
    if CARD.exists():
        assert load_json(CARD) == summary
    else:
        print(save_json(CARD, summary), flush=True)
    save_json(CACHE, idx, overwrite=True)


def read():
    verify()
    data = load_json(CARD)
    assert data["plan"] == PRE and data["manifest"] == PIN
    assert sha256_file(ver.__file__) == data["helper"] and data["source"] == sha256_file(__file__)
    assert sha256_file(u.CARD) == data["current"] and data["pairs"] == sha256_file(
        REPORT / "hidden_preference.json"
    )
    rec = load_json(CACHE)
    assert hx(rec) == data["signature"]
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "weights", "audit"])
    args = p.parse_args()
    {"fetch": fetch, "weights": weights, "audit": run}[args.stage]()
