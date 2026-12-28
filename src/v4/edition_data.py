"""Frozen inputs for the same-family replication and the Zephyr token correction.

The model weights for the new Qwen pair live only in node-local scratch.
All prompt IDs are pinned separately from the A/B continuation audit.
"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import numpy as np
from tiebench import load_json, save_json, sha256_file
from . import ROOT, ARCHIVE
from . import refresh_data as parent, swap_data as d

PLAN = ROOT / "prereg/v4_refresh_replication.md"
PROTOCOL = "7af2ea64f8b5019d83b6aa82b30a5e615f13da207f20cfce315ef6deef3481f0"
PAIRS = {"scale": ("q257", "q2514"), "boundary": ("zs", "zd")}
PHASES = ("prior", "earlier", "later")
TASKS = parent.TASKS
PUBLIC = d.VISIBLE / "edition"
LOCAL = d.NEW / "edition"
JOBS = d.OUTPUT / "edition"


def prior_name(arm, phase):
    assert arm in PAIRS and phase in PHASES
    return PAIRS[arm][int(phase == "later")]


def config(name):
    assert name in PAIRS["scale"] + PAIRS["boundary"]
    return ROOT / "env" / (name + ".json")


def path(name):
    for base in (ROOT, ARCHIVE):
        p = base / "models" / name
        if (p / "tokenizer.json").is_file():
            return p
    raise FileNotFoundError(name)


def manifest(name):
    return PUBLIC / "inputs" / (name + ".json")


def provenance(name):
    assert sha256_file(PLAN) == PROTOCOL
    info = load_json(config(name))
    p = path(name)
    assert info["repo"] in (
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
        "HuggingFaceH4/mistral-7b-sft-beta",
        "HuggingFaceH4/zephyr-7b-beta",
    )
    for k, v in info["files"].items():
        assert Path(k).name == k
        if not k.endswith(".safetensors"):
            assert sha256_file(p / k) == v["sha256"]
    files = [
        __file__,
        config(name),
        parent.__file__,
        d.__file__,
        d.d.__file__,
        d.d.ppe.__file__,
    ]
    return dict(
        plan=PROTOCOL,
        implementation=[sha256_file(k) for k in files],
        repo=info["repo"],
        revision=info["revision"],
    )


def continuation(tok, name, docs):
    """An isolated letter can encode a preceding space when the actual reply would not."""
    out = None
    n = 0
    for items in (docs[i : i + 32] for i in range(0, len(docs), 32)):
        texts = [
            tok.apply_chat_template(
                d.messages(*row), tokenize=False, add_generation_prompt=True
            )
            for row in items
        ]
        tokens = tok(
            [s + c for s in texts for c in ("", "A", "B")],
            padding=False,
            truncation=False,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        assert len(tokens) == 3 * len(items)
        for i in range(0, len(tokens), 3):
            base, a, b = tokens[i : i + 3]
            assert base and a[:-1] == base == b[:-1] and a[-1] != b[-1]
            pair = [a[-1], b[-1]]
            if out is None:
                out = pair
            assert out == pair
            n += 1
    assert n == len(docs) > 0
    assert out == ([32, 33] if name in PAIRS["scale"] else [28741, 28760])
    return dict(n=n, ids=out, isolated=d.labels(tok))


def store(name, t):
    return LOCAL / "inputs" / name / (t + ".npz")


def enroll(name, check):
    from transformers import AutoTokenizer

    p = path(name)
    inputs = provenance(name)
    assert sha256_file(d.d.PPE / "data.zip") == d.d.ppe.SOURCES["data.zip"][1]
    tok = AutoTokenizer.from_pretrained(
        p, local_files_only=True, trust_remote_code=False
    )
    cap = load_json(p / "config.json")["max_position_embeddings"]
    tables = {}
    for t in TASKS:
        arrays, meta = d.build(tok, name, t, cap)
        docs, _ = d.documents(d.data(t), 5)
        assert all(np.isfinite(v).all() for v in arrays.values())
        assert meta["complete"] == meta["rows"] and meta["exceeds"] == 0
        meta["continuation"] = continuation(tok, name, docs)
        assert meta["continuation"]["n"] == meta["distinct_texts"]
        if name in PAIRS["boundary"]:
            same, z = parent.read(name, t)
            assert meta["continuation"]["isolated"] == z["labels"]
            assert all(np.array_equal(v, same[k]) for k, v in arrays.items())
            meta["old"] = sha256_file(parent.manifest(name))
        else:
            assert meta["continuation"]["isolated"] == meta["continuation"]["ids"]
            f = store(name, t)
            if not (check or f.exists()):
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(f".{os.getpid()}.npz")
                np.savez_compressed(tmp, **arrays)
                assert not f.exists()
                tmp.replace(f)
            with np.load(f, allow_pickle=False) as prev:
                assert all(np.array_equal(v, prev[k]) for k, v in arrays.items())
        tables[t] = meta
    card = dict(**inputs, checkpoint=name, maximum=cap, tables=tables)
    out = manifest(name)
    if not (out.exists() or check):
        save_json(out, card)
    assert load_json(out) == card
    for t in TASKS:
        read(name, t)
    print(name, "prepared", sha256_file(out))


def read(name, t):
    info = load_json(manifest(name))
    assert info["checkpoint"] == name and all(
        info[k] == v for k, v in provenance(name).items()
    )
    card = info["tables"][t]
    if name in PAIRS["boundary"]:
        x = parent.read(name, t)[0]
        assert card["old"] == sha256_file(parent.manifest(name))
    else:
        with np.load(store(name, t), allow_pickle=False) as src:
            x = dict(src)
    assert {k: sha256(v.tobytes()).hexdigest() for k, v in x.items()} == card["digest"]
    assert x["ref"].shape == (card["rows"], 5, 5, 2)
    assert x["ref"].min() == 0 and x["ref"].max() == len(x["offset"]) - 2
    assert np.diff(x["offset"]).min() > 0 and len(x["tokens"]) == x["offset"][-1]
    return x, card


def authority(arm, phase):
    assert arm in PAIRS and phase in PHASES
    if phase == "prior":
        return "release-only"
    f = PUBLIC / arm / "locked.json"
    doc = load_json(f)
    assert (
        doc["protocol"] == PROTOCOL
        and doc["arm"] == arm
        and set(doc["choices"]) == set(TASKS)
    )
    for t, z in doc["choices"].items():
        assert sha256_file(PUBLIC / arm / "policy" / (t + ".json")) == z["policy"]
        assert sha256_file(LOCAL / arm / "policy" / (t + ".npz")) == z["choices"]
        assert len(z["batches"]) == 8 and z["n"] == 199 and z["coins"] == 199
    return sha256_file(f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=sum(PAIRS.values(), ()))
    cli.add_argument("--check", action="store_true")
    a = cli.parse_args()
    enroll(a.name, a.check)
