"""Private document-contrast indexes for public pair and alternative-credit tests."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import argparse
from pathlib import Path
import time

import numpy as np
import orjson
import sentencepiece as sp

import exposure
import heads
import orientation as hs
from fetch import get

HYP = "0b7678f73591ca163386a0407e903cc8f593fccf6b3caf8b8a7d745bed8b4380"
CENSUS = "6d368de7aae5d29613dbbdd73d43a13aae162bd17d41a36311a930cc8ed9acff"
TAGS = tuple(sorted(set(heads.models()) - {"base"}))
LIMIT = 8192
PROMPT = "choice-prompts-1"
TOKEN = "choice-pieces-1"
SALT = "choice-preview-1"


def key(salt, x):
    return sha256(orjson.dumps([salt, x], option=orjson.OPT_SORT_KEYS)).hexdigest()


def half(salt, x):
    return int(key(salt, x)[-1], 16) % 2


def exposure_digest(cache, k):
    return json.loads(exposure.pathnames(cache, k)[1].read_text())["arrays"]["all"]


def select(cache, k, full):
    candidates = []
    path = get(cache, heads.models()[k]["pairs"])
    read = Counter()
    with path.open("rb") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            r = orjson.loads(line)
            t, out = exposure.pair(r)
            read[t] += 1
            if out is not None:
                ident = key(SALT, r["chosen"][:-1])
                candidates.append((ident, n))
    keep = sorted(candidates)[: None if full else LIMIT]
    which = {n for u, n in keep}
    return (
        path,
        which,
        dict(
            counts=dict(read),
            queries=len({u for u, _ in keep}),
            selected=len(keep),
            order=heads.sha256(np.asarray(sorted(which), dtype="<u8").tobytes()).hexdigest(),
        ),
    )


def load_pairs(cache, k, full):
    path, which, meta = select(cache, k, full)
    raw = hs.ratings(cache, False) if k == "help" else None

    def release():
        with path.open("rb") as f:
            for i, line in enumerate(f):
                if i not in which:
                    continue
                r = orjson.loads(line)
                a, b = exposure.pair(r)[1]
                q = key("group", r["chosen"][:-1])
                tags = exposure.subgroup(r, raw) if raw is not None else ()
                yield q, half(PROMPT, r["chosen"][:-1]), a, b, tags

    return release(), meta


def join(rows, tokenizer, vocab=32000):
    # Numeric index. Zero-length differences get zero scores, with their original
    # prompt and pair retained. No per-row information is part of a report.
    ids = {}
    queries = []
    folds = []
    memo = []
    tag = defaultdict(list)
    lens = []
    steps = [0]
    shared = []
    arrays = []
    text = []

    def emit():
        if not text:
            return
        batch = tokenizer.encode(text, out_type=int, num_threads=1)
        flat = []
        for a, b in zip(batch[::2], batch[1::2], strict=True):
            x, y = exposure.tail(a, b)
            shared.append(len(a) - len(x))
            lens.append((len(a), len(b)))
            flat.extend(x)
            steps.append(steps[-1] + len(x))
            flat.extend(y)
            steps.append(steps[-1] + len(y))
        arrays.append(np.asarray(flat, dtype="<i4"))
        text.clear()

    for i, (q, fold, a, b, tags) in enumerate(rows):
        if q not in ids:
            ids[q] = len(ids)
            memo.append(fold)
        assert memo[ids[q]] == fold
        queries.append(ids[q])
        folds.append(fold)
        for name in tags:
            tag[name].append(i)
        text.extend((a, b))
        if len(text) >= 512:
            emit()
    emit()
    if not lens:
        return {}
    h = dict(
        group=np.asarray(queries, dtype="<i4"),
        fold=np.asarray(folds, "i1"),
        length=np.asarray(lens, dtype="<i4"),
        offset=np.asarray(steps, dtype="<i8"),
        common=np.asarray(shared, dtype="<i4"),
        token=np.concatenate(arrays),
    )
    n = len(lens)
    for k, ix in tag.items():
        h["slice_" + k] = np.zeros(n, dtype=bool)
        h["slice_" + k][ix] = True
    assert np.all(h["token"] < vocab) and np.all(h["token"] >= 0)
    check(h)
    return h


def check(h):
    assert np.array_equal(np.diff(h["offset"]).reshape(-1, 2), h["length"] - h["common"][:, None])
    assert h["offset"][0] == 0 and h["offset"][-1] == len(h["token"])
    assert np.all(np.diff(h["offset"]) >= 0) and len(h["group"]) == len(h["length"])


def features(h, fork=False):
    size = np.diff(h["offset"])
    if fork:
        both = np.all(size.reshape(-1, 2) > 0, axis=1)
        slot = np.flatnonzero(both)
        pos = (slot[:, None] * 2 + np.arange(2)).reshape(-1)
        tok = h["token"][h["offset"][pos]]
    else:
        pos = np.repeat(np.arange(len(size), dtype=np.int32), size)
        tok = h["token"]
    sign = np.where((pos & 1) == 0, 1.0, -1.0)
    return pos // 2, tok, sign


def counts(h, vocab=32000):
    out = []
    for fork in (False, True):
        _, t, z = features(h, fork)
        out.append([np.bincount(t[z == v], minlength=vocab) for v in (1, -1)])
    return np.array(out, dtype="<i8")


def store(cache, key, h, source):
    root = cache / "duels"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / (key + ".npz")
    summary = root / (key + ".json")
    meta = dict(
        source=source,
        protocol=HYP,
        tag=key,
        packer=heads.digest(Path(__file__)),
        arrays={k: sha256(a.tobytes()).hexdigest() for k, a in h.items()},
    )
    if summary.exists() and json.loads(summary.read_bytes()) != meta:
        raise ValueError("Existing panel differs: " + key)
    if not path.exists():
        np.savez(path, **h)
    summary.write_text(json.dumps(meta, sort_keys=True) + "\n")


def read(cache, key):
    path = cache / "duels" / (key + ".npz")
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if (meta["packer"], meta["protocol"], meta["tag"]) != (heads.digest(Path(__file__)), HYP, key):
        raise ValueError("Wrong version: " + key)
    with np.load(path, allow_pickle=False) as f:
        h = {k: f[k] for k in f.files}
    if meta["arrays"] != {k: sha256(a.tobytes()).hexdigest() for k, a in h.items()}:
        raise ValueError("Wrong panel content")
    if h:
        check(h)
    return h, meta


def format_name(k, full):
    return k + ("_full" if full and k not in ("help", "prm") else "_preview")


def build(cache, k, full):
    t = time.monotonic()
    name = format_name(k, full)
    if (cache / "duels" / (name + ".json")).is_file():
        read(cache, name)
        return
    tok = sp.SentencePieceProcessor(
        model_file=str(heads.small(cache, "base", "tokenizer.model", False))
    )
    use_all = full or k in ("help", "prm")
    rows, meta = load_pairs(cache, k, use_all)
    h = join(rows, tok)
    assert len(h["group"]) == meta["selected"]
    if use_all or meta["selected"] < LIMIT:
        assert sha256(counts(h).tobytes()).hexdigest() == exposure_digest(cache, k)
    store(cache, name, h, dict(**meta, model_root=heads.ROOT, exposure=exposure_digest(cache, k)))
    print(name, len(h["group"]), round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache", type=Path)
    arg.add_argument("names", nargs="*")
    arg.add_argument("--full", action="store_true")
    cfg = arg.parse_args()
    for k in cfg.names or TAGS:
        build(cfg.cache, k, cfg.full)
