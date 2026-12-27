"""Token-count panels and prompt-level overlap for the cross-scale comparison."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import tempfile
import time
import numpy as np

import wide_source as src

LABELS = ("all", "random", "unique", "one", "five", "twenty", "front", "back")
BASE_COUNT = len(LABELS)
LABELS += ("unordered", "new_prompt", "suffix", "first", "later", "longer")
FORMAT = 2


def hx(s):
    return sha256(s).digest()


def normalize(obj):
    """Canonicalize structure only. Preserve literal text, whitespace and prompt roles."""
    pos, neg = obj["chosen"], obj["rejected"]
    if isinstance(pos, str) and isinstance(neg, str):
        text = obj.get("prompt")
        if not isinstance(text, str):
            return "no_prompt", None
        return "plain", ([("user", text)], pos, neg)
    if not all(isinstance(u, list) and u for u in (pos, neg)):
        return "format", None

    def as_chat(items):
        if not all(
            isinstance(y, dict) and isinstance(y.get("role"), str) and isinstance(y.get("content"), str)
            for y in items
        ):
            return None
        return [(y["role"], y["content"]) for y in items]

    x, y = as_chat(pos), as_chat(neg)
    if x is None or y is None:
        return "missing", None
    if x[-1][0] != "assistant" or y[-1][0] != "assistant":
        return "roles", None
    if x[:-1] != y[:-1]:
        return "context", None
    if len(x) == 1:
        q = obj.get("prompt")
        if not isinstance(q, str):
            return "no_prompt", None
        return "separate", ([("user", q)], x[-1][1], y[-1][1])
    return "chat", (x[:-1], x[-1][1], y[-1][1])


def make_keys(prompt, x, y):
    q = hx(json.dumps(prompt, ensure_ascii=False, separators=(",", ":")).encode())
    a, b = hx(x.encode()), hx(y.encode())
    return q, hx(q + a + b), hx(q + b + a)


def unpack(batch, stats):
    prompts = []
    pairs = []
    reverse = []
    pos = []
    neg = []
    for obj in batch:
        case, data = normalize(obj)
        stats[case] += 1
        stats["rows"] += 1
        if data is None:
            continue
        q, x, y = data
        h, a, b = make_keys(q, x, y)
        stats["kept"] += 1
        stats["identical"] += x == y
        stats["multiturn"] += len(q) > 1
        stats["empty"] += not x or not y
        prompts.append(h)
        pairs.append(a)
        reverse.append(b)
        pos.append(x)
        neg.append(y)
    keys = {
        k: np.asarray(v, dtype="V32")
        for k, v in zip(("prompts", "pairs", "reverse"), (prompts, pairs, reverse), strict=True)
    }
    return keys, pos, neg


def batches(cache, tag, fetch=False, batch=384):
    import pyarrow.parquet as pq

    x = src.manifest()[tag]["data"]
    rows = 0
    for file in sorted(x["artifacts"]):
        path = src.complete_file(cache / "parquet", x, file, fetch, True)
        f = pq.ParquetFile(path)
        columns = [v for v in ("chosen", "rejected", "prompt") if v in f.schema_arrow.names]
        assert columns[:2] == ["chosen", "rejected"]
        for r in f.iter_batches(batch_size=batch, columns=columns, use_threads=False):
            rows += r.num_rows
            yield r.to_pylist()
    assert rows == x["rows"]


def fingerprint(x):
    return sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def store(p, arrays):
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        with np.load(p, allow_pickle=False) as f:
            assert set(f.files) == set(arrays)
            for k, v in arrays.items():
                assert np.array_equal(f[k], v), k
    else:
        with tempfile.NamedTemporaryFile(dir=p.parent) as fp:
            np.savez_compressed(fp, **arrays)
            fp.flush()
            os.link(fp.name, p)
    return {k: fingerprint(v) for k, v in arrays.items()}


def load(p, proof):
    with np.load(p, allow_pickle=False) as f:
        obj = dict(f)
    assert set(obj) == set(proof)
    for k, v in obj.items():
        assert fingerprint(v) == proof[k]
    return obj


def record(p):
    return json.loads(p.read_bytes())


def stage_index(cache, root, tag, fetch=False):
    stats = Counter()
    start = time.monotonic()
    arrays = {s: [] for s in ("prompts", "pairs", "reverse")}
    for batch in batches(cache, tag, fetch):
        ix, pos, neg = unpack(batch, stats)
        for k in arrays:
            arrays[k].append(ix[k])
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    assert all(len(v) == stats["kept"] for v in arrays.values()) and stats["kept"] > 0
    proof = store(cache / "index" / (tag + ".npz"), arrays)
    report = dict(
        file=tag, format=FORMAT, manifest=src.MANIFEST, plan=src.PLAN, stats=dict(stats), digest=proof
    )
    src.write_record(root / "index" / (tag + ".json"), report)
    print("Indexed", tag, stats, round(time.monotonic() - start, 2), flush=True)
    return report


def read_index(cache, root, tag):
    doc = record(root / "index" / (tag + ".json"))
    assert doc["file"] == tag and doc["manifest"] == src.MANIFEST and doc["format"] == FORMAT
    return load(cache / "index" / (tag + ".npz"), doc["digest"])


def intersection(a, b):
    # Both vectors are unique and sorted.
    idx = np.searchsorted(b, a)
    return b[idx.clip(max=len(b) - 1)] == a


def overlap(cache, root):
    tags = src.FILES
    matrices = {}
    proofs = {}
    masks = {k: {} for k in tags}
    index = {k: read_index(cache, root, k) for k in tags}
    for field in ("prompts", "pairs", "reverse"):
        vectors = {k: np.unique(v[field]) for k, v in index.items()}
        # For reversed comparisons, compare row originals with column reversals.
        original = "prompts" if field == "prompts" else "pairs"
        block = {}
        for k in tags:
            xs, rev = np.unique(index[k][original], return_inverse=True)
            hit = np.zeros(len(xs), bool)
            row = {}
            for other in tags:
                obs = intersection(xs, vectors[other])
                if k != other:
                    hit |= obs
                row[other] = dict(unique=int(obs.sum()), rows=int(obs[rev].sum()))
            block[k] = dict(unique=len(xs), others=int(hit.sum()), against=row)
            mask = ~hit[rev.reshape(-1)]
            block[k]["only_rows"] = int(mask.sum())
            if field == "prompts":
                masks[k]["new_prompt"] = mask
            if field == "pairs":
                masks[k]["unique"] = mask
            if field == "reverse":
                masks[k]["unordered"] = masks[k]["unique"] & mask
                assert (masks[k]["new_prompt"] <= masks[k]["unordered"]).all()
                block[k]["only_unordered"] = int(masks[k]["unordered"].sum())
                proofs[k] = store(cache / "unique" / (k + ".npz"), masks[k])
            print("Compared", field, k, len(xs), int(hit.sum()), flush=True)
        for i in tags:
            for j in tags:
                assert block[i]["against"][j]["unique"] == block[j]["against"][i]["unique"]
        matrices[field] = block
    out = dict(manifest=src.MANIFEST, plan=src.PLAN, table=matrices, proofs=proofs)
    src.write_record(root / "overlap.json", out)
    return out


def conditions(keys, unique):
    # The split is at the prompt level. A comparison receives one random sign.
    v = keys["prompts"].view("<u8").reshape(-1, 4)[:, 0]
    sign = keys["pairs"].view("<u8").reshape(-1, 4)[:, 0] % 2 == 1
    b = v % 100
    return (sign, unique, b < 1, b < 5, b < 20, b < 50, b >= 50)


def tokenize(engine, texts):
    v = engine.encode_batch_fast(texts, add_special_tokens=False)
    seq = [i.ids for i in v]
    size = np.fromiter(map(len, seq), count=len(seq), dtype=np.int32)
    ids = np.fromiter((t for s in seq for t in s), count=int(size.sum()), dtype=np.int32)
    return ids, size


def increment(arr, side, tokens, sizes, masks):
    count = arr.shape[2]
    keep = tokens < count
    if len(tokens) > 0 and np.min(tokens) < 0:
        raise ValueError("Negative token")
    ids = tokens[keep]
    origin = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)[keep]

    def add(k, orient, vec):
        if len(vec) > 0:
            arr[k, orient] += np.bincount(vec, minlength=count)

    add(0, side, ids)
    flip = masks[0][origin]
    add(1, side, ids[~flip])
    add(1, 1 - side, ids[flip])
    for j, m in enumerate(masks[1:], 2):
        add(j, side, ids[m[origin]])
    return int(len(tokens) - len(ids))


def prefix_lengths(tokens, sizes):
    small = np.minimum(*sizes)
    starts = np.cumsum(small) - small
    owner = np.repeat(np.arange(len(small)), small)
    pos = np.arange(len(owner)) - starts[owner]
    left, right = [seq[(np.cumsum(n) - n)[owner] + pos] for n, seq in zip(sizes, tokens, strict=True)]
    valid = small > 0
    first = small.copy()
    if valid.any():
        first[valid] = np.minimum.reduceat(np.where(left != right, pos, small[owner]), starts[valid])
    return first


def supplement(hist, rows, tokens, sizes, lengths):
    shared = prefix_lengths(tokens, sizes)
    both = shared < np.minimum(*sizes)
    any_left = shared < np.maximum(*sizes)
    lengths.update(
        dict(
            prefix=int(shared.sum()),
            both=int(both.sum()),
            one_side=int((any_left & ~both).sum()),
            identical_tokens=int((~any_left).sum()),
        )
    )
    k = LABELS.index("suffix")
    later = (np.maximum(*sizes) - shared) > both.astype(int)
    rows[k:] += np.array([any_left.sum(), both.sum(), later.sum(), len(shared)])
    v = hist.shape[-1]
    for side, (x, n) in enumerate(zip(tokens, sizes, strict=True)):
        offset = np.cumsum(n) - n
        ix = x[(offset + shared)[both]]
        hist[k + 1, side] += np.bincount(ix[ix < v], minlength=v)
        orig = np.repeat(np.arange(len(n)), n)
        pos = np.arange(len(x)) - offset[orig]
        mask = x < v
        hist[k, side] += np.bincount(x[mask & (pos >= shared[orig])], minlength=v)
        delta = np.sign(n - sizes[1 - side])[orig[mask]]
        eligible = x[mask]
        for target, sign in enumerate((1, -1)):
            hist[k + 3, target] += np.bincount(eligible, weights=1 + sign * delta, minlength=v).astype(
                np.int64
            )


def validate(hist):
    assert hist.ndim == 3 and hist.shape[:2] == (len(LABELS), 2) and hist.min() >= 0
    a, r, u, t1, t5, t20, f, b = hist[:BASE_COUNT]
    unord, new, suffix, first, later, longer = hist[BASE_COUNT:]
    assert (new <= unord).all() and (unord <= u).all()
    assert np.array_equal(suffix, first + later) and (suffix <= a).all()
    assert np.array_equal(a[0] - a[1], suffix[0] - suffix[1])
    # Ties in the length predictor are credited equally. Work in half-counts.
    assert np.array_equal(2 * a.sum(0), longer.sum(0))
    assert np.array_equal(a.sum(0), r.sum(0))
    assert (
        np.array_equal(a, f + b)
        and (t1 <= t5).all()
        and (t5 <= t20).all()
        and (t20 <= f).all()
        and (u <= a).all()
    )


def length_groups(x, y, sign):
    delta = x.astype(np.int64) - y.astype(np.int64)
    return dict(
        longer=int((delta > 0).sum()),
        shorter=int((delta < 0).sum()),
        equal=int((delta == 0).sum()),
        abs=int(abs(delta).sum()),
        signed=int(delta.sum()),
        random=int((delta * (1 - 2 * sign)).sum()),
    )


def counts(cache, root, tag, group, fetch=False):
    import tokenizers

    start = time.monotonic()
    aux = record(root / "overlap.json")
    assert aux["manifest"] == src.MANIFEST
    unique = load(cache / "unique" / (tag + ".npz"), aux["proofs"][tag])
    x = unique["unique"]
    ix = read_index(cache, root, tag)
    assert len(x) == len(ix["pairs"])
    engine = tokenizers.Tokenizer.from_file(str(src.canonical(cache, group, fetch)))
    engine.no_padding()
    engine.no_truncation()
    hist = np.zeros((len(LABELS), 2, src.TOKENS[group]), np.int64)
    status = Counter()
    dropped = np.zeros(2, np.int64)
    rows = np.zeros(len(LABELS), np.int64)
    lengths = Counter()
    offset = 0
    for s, batch in enumerate(batches(cache, tag, fetch)):
        keys, pos, neg = unpack(batch, status)
        if not pos:
            continue
        k = slice(offset, offset + len(pos))
        for h, u in keys.items():
            assert np.array_equal(ix[h][k], u)
        masks = conditions(keys, x[k])
        masks += tuple(unique[q][k] for q in ("unordered", "new_prompt"))
        rows[: BASE_COUNT + 2] += np.asarray([len(pos)] * 2 + [int(m.sum()) for m in masks[1:]])
        sizes = []
        tokens = []
        for side, texts in enumerate((pos, neg)):
            ids, n = tokenize(engine, texts)
            dropped[side] += increment(hist, side, ids, n, masks)
            sizes.append(n)
            tokens.append(ids)
        lengths.update(length_groups(*sizes, masks[0]))
        supplement(hist, rows, tokens, sizes, lengths)
        offset += len(pos)
        if s % 50 == 0:
            print(tag, group, offset, round(time.monotonic() - start, 2), flush=True)
    hist[LABELS.index("later")] = hist[LABELS.index("suffix")] - hist[LABELS.index("first")]
    validate(hist)
    assert offset == len(x) == status["kept"]
    assert status == record(root / "index" / (tag + ".json"))["stats"]
    assert rows[2] == int(x.sum())
    assert lengths["longer"] + lengths["shorter"] + lengths["equal"] == offset
    output = tag + "_" + group
    proof = store(cache / "stats" / (output + ".npz"), dict(counts=hist))
    result = dict(
        tag=tag,
        group=group,
        manifest=src.MANIFEST,
        plan=src.PLAN,
        labels=list(LABELS),
        rows=rows.tolist(),
        counts=hist.sum(2).tolist(),
        filtered=dropped.tolist(),
        prefix_lengths=dict(lengths),
        proof=proof,
        tokenizers=tokenizers.__version__,
        code=src.digest(Path(__file__)),
    )
    src.write_record(root / "stats" / (output + ".json"), result)
    print("Verified", tag, group, offset, round(time.monotonic() - start, 2), flush=True)


def totals(cache, root, tag, group):
    code = tag + "_" + group
    j = record(root / "stats" / (code + ".json"))
    assert (j["tag"], j["group"], j["manifest"], j["plan"]) == (tag, group, src.MANIFEST, src.PLAN)
    assert j["labels"] == list(LABELS)
    x = load(cache / "stats" / (code + ".npz"), j["proof"])["counts"]
    validate(x)
    assert x.sum(2).tolist() == j["counts"]
    return dict(zip(LABELS, x, strict=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=["index", "overlap", "count"])
    p.add_argument("tags", nargs="*")
    p.add_argument("--group", choices=tuple(src.TOKENS.keys()))
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.tags != ["all"] and not set(a.tags) <= set(src.FILES):
        p.error("Unknown file tag")
    if a.phase == "overlap":
        if a.tags not in ([], ["all"]):
            p.error("Compare all files")
        overlap(a.cache, a.root)
    else:
        if not a.tags:
            p.error("Missing file tag")
        for tag in src.FILES if a.tags == ["all"] else a.tags:
            if a.phase == "index":
                stage_index(a.cache, a.root, tag, a.fetch)
            else:
                for grp in [a.group] if a.group else src.TOKENS:
                    counts(a.cache, a.root, tag, grp, a.fetch)
