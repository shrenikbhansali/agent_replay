"""Pack anonymous training and evaluation documents once per reader."""

import argparse
import hashlib
import os
import time

import numpy as np
from tiebench import hx, load_json, save_json, sha256_file, model_path
from . import RUN, REPORT
from . import uf_design as d
from . import uf_training as train
from . import uf_score as us
from . import uf_external_data as ext
from . import hidden_preference as h

FROZEN = "f7fa32776519fba64030cdf3061e62f0054235b2d9a2d9b4fa1994034c807b4b"
HOME = RUN / "order"
PUBLIC = REPORT / "order"


def file_tag(p):
    s = p.stat()
    return hx([s.st_ino, s.st_mtime_ns, s.st_size])


def configuration(reader):
    d.verify()
    assert reader in d.MODELS and sha256_file(d.LOCK) == FROZEN
    root = model_path(reader)
    weights = {p.name: file_tag(p) for p in sorted(root.glob("*.safetensors"))}
    assert weights
    files = {
        p.name: sha256_file(p)
        for p in sorted(root.iterdir())
        if p.suffix in {".json", ".jinja", ".txt"}
    }
    assert "config.json" in files and "tokenizer.json" in files and "tokenizer_config.json" in files
    return dict(
        reader=reader,
        design=FROZEN,
        source_digest=sha256_file(__file__),
        boundary=sha256_file(us.__file__),
        weights=weights,
        assets=files,
    )


def sha_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).data).hexdigest()


def add_batch(tokens, q_len, clip_len, offset, pairs, cuts):
    """Compact flat int32 token ids. Each document starts with its prompt."""
    assert len(pairs) == len(cuts)
    chunk = []
    for (x, y), c in zip(pairs, cuts, strict=True):
        assert x and y and len(x) <= 512 and len(x) + len(y) <= 1024
        chunk.extend(x)
        chunk.extend(y)
        q_len.append(len(x))
        clip_len.append(int(c))
        offset.append(offset[-1] + len(x) + len(y))
    block = np.array(chunk, dtype=np.int32)
    assert (block >= 0).all()
    tokens.append(block)


def selected():
    assert sha256_file(train.TRAIN) == load_json(train.CARD)["exact"]
    targets = {}
    for domain in d.DOMAINS:
        for z in d.read(domain):
            assert targets.setdefault(z["id"], z["key"]) == z["key"]
    items = {}
    for i, pid, q, a, b, x, y, tie in train.rows():
        if i in targets:
            assert targets[i] == hx(train.ordered_key(pid, a, b, tie))
            items[i] = (q, a, b)
    assert set(items) == set(targets)
    return items


def test_docs(t):
    if t in ext.FRAMES:
        return ext.load_frame(t, "docs")
    rows, items, _, _, source = h.load_pairs(t)
    assert source == load_json(d.origin.CARD)["summary"][t]["inputs"]
    return [dict(q=r["prompt"], a=z) for r, pair in zip(rows, items, strict=True) for z in pair]


def part(t, ids, arr):
    """Integrity certificate and number of clipped or identical pairs."""
    q = arr["q"]
    offset = arr["offset"]
    cuts = arr["clip"]
    total = np.diff(offset)
    assert ids.ndim == 2 and ids.shape[1] == 2
    assert np.array_equal(q[ids[:, 0]], q[ids[:, 1]])
    n_same = 0
    for a, b in ids:
        x = offset[a]
        y = offset[b]
        assert np.array_equal(arr["tokens"][x : x + q[a]], arr["tokens"][y : y + q[b]])
        if total[a] == total[b] and np.array_equal(
            arr["tokens"][x + q[a] : offset[a + 1]], arr["tokens"][y + q[b] : offset[b + 1]]
        ):
            n_same += 1
    return dict(
        pairs=len(ids),
        unique_docs=len(np.unique(ids)),
        map_digest=sha_array(ids),
        clipped=int(cuts[ids].any(1).sum()),
        identical=n_same,
        output_tokens=int((total - q)[ids].sum()),
        prompt_tokens=int(q[ids].sum()),
    )


def prepare(reader):
    from transformers import AutoTokenizer

    start = time.monotonic()
    folder = HOME / reader / "data"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = configuration(reader)
    if (folder / "complete.json").is_file():
        load(reader)
        print("Data already built", reader)
        return
    job = os.environ["SLURM_JOB_ID"]
    tok = AutoTokenizer.from_pretrained(str(model_path(reader)), use_fast=True, local_files_only=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print("Loading frozen bank", reader, pad, flush=True)
    assert pad is not None
    tokens, q_len, cuts, offset = [], [], [], [0]
    arrays = {}

    def encode(docs):
        for start in range(0, len(docs), 512):
            rows, bb = us.tokenize(tok, docs[start : start + 512], reader)
            add_batch(tokens, q_len, cuts, offset, rows, bb)

    items = selected()
    loc = {i: 2 * k for k, i in enumerate(sorted(items))}
    encode([dict(q=items[i][0], a=items[i][j]) for i in sorted(items) for j in (1, 2)])
    del items
    sizes = dict(train=len(q_len))
    for t in d.DOMAINS:
        arrays[t] = np.array([[loc[z["id"]], loc[z["id"]] + 1] for z in d.read(t)], np.int64)
    print("Tokenized training documents", len(q_len), time.monotonic() - start, flush=True)
    for t in d.TASKS:
        first = len(q_len)
        docs = test_docs(t)
        encode(docs)
        assert len(q_len) - first == len(docs)
        sizes[t] = len(docs)
        if t in ext.FRAMES:
            idx = np.array([z["which"] for z in ext.load_frame(t, "pairs")], np.int64)
        else:
            idx = np.arange(len(docs), dtype=np.int64).reshape(-1, 2)
        assert 0 <= idx.min() <= idx.max() < len(docs)
        arrays[t] = first + idx
        print(t, sizes[t], time.monotonic() - start, flush=True)
    arrays.update(
        tokens=np.concatenate(tokens),
        q=np.array(q_len, np.int32),
        clip=np.array(cuts, bool),
        offset=np.array(offset, np.int64),
    )
    check(arrays, sizes)
    report = {t: part(t, arrays[t], arrays) for t in (*d.DOMAINS, *d.TASKS)}
    metadata = dict(
        config=cfg,
        sizes=sizes,
        job=job,
        pad=int(pad),
        reports=report,
        digest={k: sha_array(a) for k, a in arrays.items()},
        base={k: sha256_file(model_path(reader) / k) for k in cfg["weights"]},
    )
    tmp = folder / f"pack-{job}.npz"
    np.savez(tmp, **arrays)
    tmp.replace(folder / "pack.npz")
    assert cfg == configuration(reader)
    metadata["wall"] = time.monotonic() - start
    print("Validated pack", reader, metadata["wall"], report, flush=True)
    save_json(folder / "complete.json", metadata)


def check(x, sizes):
    lengths = np.diff(x["offset"])
    assert x["offset"][0] == 0 and x["offset"][-1] == len(x["tokens"])
    assert len(lengths) == sum(sizes.values()) == len(x["q"]) == len(x["clip"])
    assert (x["q"] > 0).all() and (x["q"] < lengths).all() and (lengths <= 1024).all()
    assert (x["q"] <= 512).all() and (x["tokens"] >= 0).all()
    assert set(x) == {"tokens", "offset", "clip", "q", *d.DOMAINS, *d.TASKS}
    covered = np.unique(np.concatenate([x[t].reshape(-1) for t in d.DOMAINS]))
    assert np.array_equal(covered, np.arange(sizes["train"]))
    pos = sizes["train"]
    for t in d.TASKS:
        assert x[t].min() >= pos and x[t].max() < pos + sizes[t]
        pos += sizes[t]


def load(reader, certify=False):
    folder = HOME / reader / "data"
    rec = load_json(folder / "complete.json")
    assert rec["config"] == configuration(reader)
    data = dict(np.load(folder / "pack.npz", allow_pickle=False))
    check(data, rec["sizes"])
    assert rec["digest"] == {k: sha_array(a) for k, a in data.items()}
    digest = sha256_file(folder / "complete.json")
    if certify:
        assert rec["job"] != os.environ["SLURM_JOB_ID"]
        assert rec["reports"] == {t: part(t, data[t], data) for t in (*d.DOMAINS, *d.TASKS)}
        audit = PUBLIC / reader / "data.json"
        out = dict(record=rec, input=digest, verified=True)
        if audit.exists():
            assert load_json(audit) == out
        else:
            save_json(audit, out)
    return data, rec, digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", choices=d.MODELS)
    prepare(p.parse_args().reader)
