"""Prepare additional published key/name pairs. Save digests and counts, never private text."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time
import zlib

import numpy as np
import orjson
import sentencepiece as sp

import heads
import fetch
import exposure
import records

PINS = "8a5de835d9879b82fc53af4b873d5839cd794636ccdfabae27b5741b9b61b96e"
TOKEN = heads.models()["base"]["files"]["tokenizer.model"]["sha256"]
PARENT = {"nectar_60k": "nectar", "stack_exchange_60k": "stack_exchange_paired", "hh_rlhf_60k": "hh"}


def manifest():
    path = Path(__file__).with_name("more.json")
    if heads.digest(path) != PINS:
        raise ValueError("Use the frozen second model list")
    z = json.loads(path.read_bytes())
    assert len(z) == 10 and not set(z) & set(heads.models())
    return z


def metadata(entry, name):
    """Check card, dictionary and index before requesting a shard slice."""

    def get(f):
        v = entry["files"][f]
        assert 0 < v["bytes"] <= 10**7
        buf = heads.segment(heads.url(entry, f), 0, v["bytes"], False)
        if sha256(buf).hexdigest() != v["sha256"]:
            raise ValueError(f)
        return buf

    assert entry["files"]["tokenizer.model"]["sha256"] == TOKEN
    assert sha256(get("tokenizer.model")).hexdigest() == TOKEN
    conf = json.loads(get("config.json"))
    assert (conf["hidden_size"], conf["vocab_size"], conf["tie_word_embeddings"]) == (
        heads.D,
        heads.N,
        False,
    )
    idx = next(k for k in entry["files"] if k.endswith(".index.json"))
    info = json.loads(get(idx))["weight_map"]
    assert info[heads.KEY] == entry["head"]
    card = get("README.md").decode("utf-8")
    if "specifically the " + chr(96) + name + chr(96) + " split" not in card:
        raise ValueError("Card does not identify the release")
    return heads.url(entry, entry["head"]), entry["files"][entry["head"]]["bytes"]


def projection(cache, name, download=False):
    entry = manifest()[name]
    path, receipt = heads.location(cache, name)
    if not (path.is_file() and receipt.is_file()):
        if not download:
            raise FileNotFoundError(path)
        link, size = metadata(entry, name)
        offset, crc = heads.pointer(link, size)
        assert 0 <= offset <= size - heads.SIZE
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            block = 32 * 2**20
            z = 0
            for start in range(offset, offset + heads.SIZE, block):
                buf = heads.segment(link, start, min(start + block, offset + heads.SIZE))
                z = zlib.crc32(buf, z)
                tmp.write(buf)
            tmp.flush()
            if crc is not None and z != crc:
                raise ValueError("ZIP CRC")
            digest = heads.digest(Path(tmp.name))
            if path.exists():
                if heads.digest(path) != digest:
                    raise ValueError(path)
            else:
                path.hardlink_to(tmp.name)
            receipt.write_text(
                json.dumps(
                    dict(manifest=PINS, model=name, offset=offset, crc=crc, sha256=digest),
                    sort_keys=True,
                )
                + "\n"
            )
    rc = json.loads(receipt.read_bytes())
    if (
        rc["model"] != name
        or rc["manifest"] != PINS
        or path.stat().st_size != heads.SIZE
        or heads.digest(path) != rc["sha256"]
    ):
        raise ValueError(path)
    return rc


def signature(row):
    return sha256(orjson.dumps([row["chosen"], row["rejected"]], option=orjson.OPT_SORT_KEYS)).digest()


def flip(name, i):
    return sha256(f"expanded-null-1|{name}|{i}".encode()).digest()[0] & 1


def histogram(path, name, tok, threads):
    facts = Counter()
    real = np.zeros((2, 2, heads.N), dtype="<i8")
    null = np.zeros_like(real)
    signs = []
    texts = []
    codes = []

    def update():
        if not texts:
            return
        ids = tok.encode(texts, out_type=int, num_threads=threads)
        obs = [[] for i in range(4)]
        perm = [[] for i in range(4)]
        for bit, (a, b) in zip(signs, zip(ids[::2], ids[1::2], strict=True), strict=True):
            x, y = exposure.tail(a, b)
            facts["common"] += len(a) - len(x)
            for i, w in enumerate((x, y)):
                obs[i].extend(w)
                perm[i ^ bit].extend(w)
                if x and y:
                    obs[2 + i].append(w[0])
                    perm[2 + (i ^ bit)].append(w[0])
        for hist, src in ((real, obs), (null, perm)):
            for j, z in enumerate(src):
                if z:
                    hist[j // 2, j % 2] += np.bincount(z, minlength=heads.N)
        signs.clear()
        texts.clear()

    for i, r in enumerate(records.streams(path)):
        codes.append(signature(r))
        facts["rows"] += 1
        tag, xy = exposure.pair(r)
        facts[tag] += 1
        if xy is None:
            continue
        signs.append(flip(name, i))
        texts.extend(xy)
        if len(signs) >= 512:
            update()
    update()
    assert facts["rows"] > 0 and np.array_equal(null.sum(1), real.sum(1))
    return dict(real=real, null=null, codes=np.asarray(codes, dtype="V32")), dict(facts)


def dest(cache, name):
    path = cache / "more" / (name + ".npz")
    return path, path.with_suffix(".json")


def write(cache, name, a, facts):
    path, receipt = dest(cache, name)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    np.savez(path, **a)
    receipt.write_text(
        json.dumps(
            dict(
                manifest=PINS,
                model=name,
                data=heads.digest(path),
                counts=facts,
                series={k: sha256(x.tobytes()).hexdigest() for k, x in a.items()},
                program=heads.digest(Path(__file__)),
                helper=heads.digest(Path(exposure.__file__)),
            ),
            sort_keys=True,
        )
        + "\n"
    )


def read(cache, name):
    path, receipt = dest(cache, name)
    meta = json.loads(receipt.read_bytes())
    if (meta["manifest"], meta["model"], meta["program"], meta["helper"]) != (
        PINS,
        name,
        heads.digest(Path(__file__)),
        heads.digest(Path(exposure.__file__)),
    ):
        raise ValueError(receipt)
    if heads.digest(path) != meta["data"]:
        raise ValueError(path)
    with np.load(path, allow_pickle=False) as npz:
        a = {k: npz[k] for k in ("real", "null", "codes")}
    assert all(sha256(x.tobytes()).hexdigest() == meta["series"][k] for k, x in a.items())
    assert np.array_equal(a["null"].sum(1), a["real"].sum(1))
    return a, meta


def build(cache, name, tok, threads):
    start = time.monotonic()
    if name != "hh":
        p = projection(cache, name, True)
        print(name, "head", p["sha256"], round(time.monotonic() - start, 1), flush=True)
    if not dest(cache, name)[1].exists():
        entry = (heads.models() if name == "hh" else manifest())[name]
        with tempfile.TemporaryDirectory() as private:
            path = fetch.get(cache if name == "hh" else Path(private), entry["pairs"], True)
            a, facts = histogram(path, name, tok, threads)
            if name == "hh":
                np.testing.assert_array_equal(a["real"], exposure.read(cache, name)[0]["all"])
            write(cache, name, a, facts)
    a, m = read(cache, name)
    print(name, m["counts"], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("names", nargs="*")
    p.add_argument("--threads", type=int, default=2, choices=range(1, 7))
    args = p.parse_args()
    tokenizer = sp.SentencePieceProcessor(
        model_file=str(heads.small(args.cache, "base", "tokenizer.model", False))
    )
    for k in args.names or [*manifest(), "hh"]:
        build(args.cache, k, tokenizer, args.threads)
