"""Enroll direct answer choices. Never append an answer to the evaluation message."""

import argparse
from hashlib import sha256
from itertools import islice
import os

import numpy as np
from tiebench import load_json, sha256_file

from . import order_bench as o


def path(who):
    assert who in o.MODELS
    return next(
        p / "models" / who
        for p in (o.ROOT, o.ARCHIVE)
        if (p / "models" / who / "tokenizer.json").is_file()
    )


def pin(who):
    return o.ROOT / "env" / (who + ".json")


def identifier(who, part):
    assert who in o.MODELS and part in o.SPLITS
    return who + "_" + part


def destination(who, part):
    return o.BASE / "inputs" / (identifier(who, part) + ".json")


def backing(who, part):
    return o.HIDDEN / (identifier(who, part) + ".npz")


def provenance(who):
    assert sha256_file(o.PLAN) == o.HASH
    f = pin(who)
    ref = load_json(o.INVENTORY)
    assert sha256_file(f) == ref["models"][who]
    assert sha256_file(o.__file__) == ref["implementation"]
    info = load_json(f)
    base = path(who)
    for filename, detail in info["files"].items():
        if not filename.endswith(".safetensors"):
            assert sha256_file(base / filename) == detail["sha256"], filename
    return dict(
        config=sha256_file(f),
        repo=info["repo"],
        revision=info["revision"],
        data=sha256_file(o.INVENTORY),
        study=o.HASH,
        preparation=sha256_file(__file__),
    )


def chat_options(who):
    opts = dict(add_generation_prompt=True)
    if who in ("qwen3", "q314", "gemma412"):
        opts["enable_thinking"] = False
    return opts


def token_lists(who, tokenizer, items):
    opts = chat_options(who)
    stream = iter(o.prompts(items))
    ids = None
    while True:
        batch = list(islice(stream, 256))
        if not batch:
            break
        dialogs = [[{"role": "user", "content": text}] for text in batch]
        formatted = [
            tokenizer.apply_chat_template(d, tokenize=False, **opts) for d in dialogs
        ]
        sequences = tokenizer(
            formatted,
            padding=False,
            truncation=False,
            return_token_type_ids=False,
            return_attention_mask=False,
            add_special_tokens=False,
        )["input_ids"]
        assert len(sequences) == len(batch)
        anchor = tokenizer.apply_chat_template(dialogs[0], tokenize=True, **opts)
        if hasattr(anchor, "input_ids"):
            anchor = anchor.input_ids
        assert list(anchor) == sequences[0]
        if ids is None:
            ids = []
            for char in o.LETTERS:
                ex = tokenizer.encode(formatted[0] + char, add_special_tokens=False)
                assert (
                    ex[:-1] == sequences[0]
                    and tokenizer.decode([ex[-1]]).strip() == char
                )
                ids.append(ex[-1])
            assert len(set(ids)) == 5
        for j, s in enumerate(sequences):
            assert len(s) > 0 and s[-1] == sequences[0][-1]
            if j == 0 or j == len(sequences) - 1:
                ex = tokenizer(
                    [formatted[j] + char for char in o.LETTERS],
                    add_special_tokens=False,
                    return_token_type_ids=False,
                    return_attention_mask=False,
                )["input_ids"]
                assert all(t == s + [i] for i, t in zip(ids, ex, strict=True))
        yield (
            ids,
            [len(s) for s in sequences],
            np.fromiter((i for s in sequences for i in s), dtype=np.int32),
        )


def digest(arr):
    h = sha256()
    for k, v in sorted(arr.items()):
        h.update(str((k, v.shape, str(v.dtype))).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def enroll(who, part, tokenizer, provenance, check):
    records = o.select(part)
    manifest = load_json(o.INVENTORY)["sets"][part]["all"]
    assert o.details(records) == manifest
    totals = []
    token = []
    expected = None
    for ids, counts, flat in token_lists(who, tokenizer, records):
        if expected is None:
            expected = ids
        assert expected == ids
        totals.extend(counts)
        token.append(flat)
    assert len(totals) == manifest["permutations"] and min(totals) > 0
    raw = dict(
        tokens=np.concatenate(token), offset=np.cumsum([0, *totals], dtype=np.int64)
    )
    assert len(raw["tokens"]) == sum(totals)
    disk = backing(who, part)
    if not check and not disk.exists():
        o.HIDDEN.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp = disk.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(tmp, **raw)
        tmp.replace(disk)
    result = dict(
        anchors=provenance,
        set=part,
        model=who,
        order=manifest["digest"],
        n=len(totals),
        longest=max(totals),
        total=sum(totals),
        label_ids=expected,
        arrays=digest(raw),
    )
    o.record(destination(who, part), result, check)
    fresh, _ = read(who, part)
    assert all(np.array_equal(fresh[k], v) for k, v in raw.items())
    print(
        "enrolled",
        who,
        part,
        len(totals),
        sum(totals),
        max(totals),
        expected,
        flush=True,
    )


def read(who, part):
    obj = load_json(destination(who, part))
    assert obj["anchors"] == provenance(who)
    with np.load(backing(who, part), allow_pickle=False) as f:
        assert set(f.files) == {"tokens", "offset"}
        raw = {k: f[k] for k in f}
    assert digest(raw) == obj["arrays"]
    assert raw["offset"][0] == 0 and raw["offset"][-1] == obj["total"] == len(
        raw["tokens"]
    )
    assert len(raw["offset"]) == obj["n"] + 1 and np.diff(raw["offset"]).min() > 0
    return raw, obj


if __name__ == "__main__":
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("who", choices=o.MODELS)
    p.add_argument("part", nargs="+", choices=o.SPLITS)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    meta = provenance(a.who)
    tok = AutoTokenizer.from_pretrained(path(a.who), local_files_only=True)
    for phase in a.part:
        enroll(a.who, phase, tok, meta, a.check)
