"""Count token exposure on each side of a chosen/rejected split, without text output."""

from collections import Counter
import argparse
import json
from pathlib import Path
import time

import numpy as np
import sentencepiece as sp

import heads
from fetch import get
from records import streams
import orientation as hs


def tail(a, b):
    start = 0
    for i, j in zip(a, b):
        if i != j:
            break
        start += 1
    return a[start:], b[start:]


def pair(r):
    x, y = r["chosen"], r["rejected"]
    if not x or not y or x[-1]["role"] != "assistant" or y[-1]["role"] != "assistant":
        return "roles", None
    if x[:-1] != y[:-1]:
        return "different_context", None
    a, b = (v[-1]["content"] for v in (x, y))
    if not isinstance(a, str) or not isinstance(b, str):
        return "missing_text", None
    return "same_text" if a == b else "different_text", (a, b)


def subgroup(r, bank):
    z = hs.pair(r)
    if z is None:
        return ("other",)
    q, a, b = z
    group = bank.get(q)
    tag, loc = hs.match(group, a, b)
    if tag != "distinct":
        return ("other",)
    i, j = loc
    c, d = group[i][1][:4], group[j][1][:4]
    if sum(c) == sum(d):
        return ("tie",)
    if sum(c) > sum(d):
        raise ValueError("Source audit changed")
    return ("inverted", "dominated") if all(x < y for x, y in zip(c, d)) else ("inverted",)


def groups(k):
    return ["all"] + (["tie", "inverted", "dominated", "other"] if k == "help" else [])


def compute(cache, k, fetch=False):
    start = time.monotonic()
    spath = heads.small(cache, "base", "tokenizer.model", fetch)
    tok = sp.SentencePieceProcessor(model_file=str(spath))
    assert len(tok) == heads.N
    meta = heads.models()[k]["pairs"]
    path = get(cache, meta, fetch)
    bank = hs.ratings(cache, fetch) if k == "help" else None
    counts = Counter()
    arms = groups(k)
    hist = {s: np.zeros((2, 2, heads.N), dtype="<i8") for s in arms}
    labels = []
    texts = []

    def consume():
        if not texts:
            return
        output = tok.encode(texts, out_type=int, num_threads=1)
        assert len(output) == 2 * len(labels)
        for t in arms:
            pos, neg, first, second = [], [], [], []
            for subset, (a, b) in zip(labels, zip(output[::2], output[1::2], strict=True), strict=True):
                if t != "all" and t not in subset:
                    continue
                u, v = tail(a, b)
                counts[t] += 1
                counts[t + "_common"] += len(a) - len(u)
                pos.extend(u)
                neg.extend(v)
                if u and v:
                    first.append(u[0])
                    second.append(v[0])
            for j, x in enumerate((pos, neg, first, second)):
                if x:
                    hist[t][j // 2, j % 2] += np.bincount(x, minlength=heads.N)
        labels.clear()
        texts.clear()

    for r in streams(path):
        counts["rows"] += 1
        tag, x = pair(r)
        counts[tag] += 1
        if x is None:
            continue
        texts.extend(x)
        labels.append(subgroup(r, bank) if bank is not None else ())
        if len(labels) >= 256:
            consume()
    consume()
    if k == "help":
        assert (counts["inverted"], counts["tie"], counts["dominated"]) == (7168, 955, 1478)
        assert np.array_equal(hist["all"], sum(hist[t] for t in ("inverted", "tie", "other")))
    meta = dict(
        root=heads.ROOT,
        groups=arms,
        counts=dict(counts),
        model=k,
        source=heads.digest(Path(__file__)),
        arrays={t: heads.sha256(v.tobytes()).hexdigest() for t, v in hist.items()},
    )
    print(k, counts, round(time.monotonic() - start, 2), flush=True)
    return hist, meta


def pathnames(cache, k):
    f = cache / "counts" / (k + ".npz")
    return f, f.with_suffix(".json")


def read(cache, k):
    p, j = pathnames(cache, k)
    meta = json.loads(j.read_bytes())
    if (
        meta["root"] != heads.ROOT
        or meta["model"] != k
        or meta["source"] != heads.digest(Path(__file__))
    ):
        raise ValueError("Proof for different input")
    with np.load(p, allow_pickle=False) as data:
        array = {t: data[t] for t in groups(k)}
    for t, x in array.items():
        if (
            x.shape != (2, 2, heads.N)
            or x.dtype != "<i8"
            or heads.sha256(x.tobytes()).hexdigest() != meta["arrays"][t]
        ):
            raise ValueError(f"{k} {t} mismatch")
    return array, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("names", nargs="*")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--check", type=Path)
    cfg = p.parse_args()
    for k in cfg.names or [k for k in heads.models() if k != "base"]:
        path, card = pathnames(cfg.cache, k)
        if not card.exists():
            hist, meta = compute(cfg.cache, k, cfg.fetch)
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            np.savez_compressed(path, **hist)
            card.write_text(json.dumps(meta, sort_keys=True) + "\n")
        _, m = read(cfg.cache, k)
        if cfg.check and json.loads(cfg.check.read_bytes())["exposure"][k] != m:
            raise ValueError(f"Unexpected histograms {k}")


if __name__ == "__main__":
    main()
