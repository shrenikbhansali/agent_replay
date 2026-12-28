"""Prospective judges on the frozen PPE committee tests."""

import argparse
from hashlib import sha256
import os
import numpy as np
from tiebench import load_json, model_path, save_json, sha256_file
from . import ROOT
from . import swap_data as d, committee_lock as lock

PROTOCOL = lock.PLAN
PRIMARY = ("phi14", "gemma412")
TASKS = ("gpqa", "ifeval")
FROZEN = {
    "gpqa": "6c77eb319130ca7e44f0447fea88a09446a6aa4cd59aaaf51a78a3a67936eaac",
    "ifeval": "5d071525b30d3515521b952e9a204ab20a2b2540eb3f774a7686badd7e9ebe26",
}
ROOTOUT = lock.FOLDER
RAW = lock.PRIVATE / "inputs"
JOBS = d.OUTPUT / "committee"


def manifest(who):
    return ROOTOUT / "inputs" / (who + ".json")


def identity(who, weights=False):
    assert who in PRIMARY
    p = model_path(who)
    files = [
        "tokenizer.json",
        "config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "model.safetensors.index.json",
        "generation_config.json",
    ]
    if weights:
        files.extend(sorted(k.name for k in p.glob("*.safetensors")))
    info = {k: sha256_file(p / k) for k in files if (p / k).is_file()}
    spec = load_json(ROOT / "env" / (who + ".json"))
    if weights:
        got = {k: v for k, v in info.items() if k.endswith(".safetensors")}
        assert got and got == {
            k: v["sha256"]
            for k, v in spec["files"].items()
            if k.endswith(".safetensors")
        }
    return info


def contract():
    for t in TASKS:
        assert sha256_file(lock.manifest(t)) == FROZEN[t]
        lock.get(t)
    return [
        sha256_file(f) for f in (__file__, d.__file__, d.d.__file__, d.d.ppe.__file__)
    ]


def source(who, task):
    return RAW / who / (task + ".npz")


def enroll(who, check):
    from transformers import AutoTokenizer

    code = contract()
    assert sha256_file(d.d.PPE / "data.zip") == d.d.ppe.SOURCES["data.zip"][1]
    p = model_path(who)
    tok = AutoTokenizer.from_pretrained(
        p, local_files_only=True, trust_remote_code=False
    )
    labels = d.labels(tok)
    cfg = load_json(p / "config.json")
    cap = cfg.get("text_config", cfg)["max_position_embeddings"]
    meta = dict(
        name=who,
        protocol=PROTOCOL,
        assignments=FROZEN,
        implementation=code,
        labels=labels,
        limit=cap,
        identity=identity(who),
        weights=identity(who, True),
        tables={},
    )
    for t in TASKS:
        arrays, summary = d.build(tok, who, t, cap)
        f = source(who, t)
        if check or f.exists():
            with np.load(f, allow_pickle=False) as saved:
                assert set(saved) == set(arrays)
                for k, a in arrays.items():
                    np.testing.assert_array_equal(saved[k], a)
        else:
            f.parent.mkdir(exist_ok=True, parents=True)
            tmp = f.with_suffix(f".{os.getpid()}.npz")
            np.savez_compressed(tmp, **arrays)
            tmp.replace(f)
        meta["tables"][t] = summary
    file = manifest(who)
    if not check and not file.exists():
        save_json(file, meta)
    assert load_json(file) == meta
    for t in TASKS:
        read(who, t)
    print("committed", who, sha256_file(file))


def read(who, task):
    assert who in PRIMARY and task in TASKS
    m = load_json(manifest(who))
    assert m["protocol"] == PROTOCOL and m["name"] == who and m["assignments"] == FROZEN
    assert m["implementation"] == contract() and m["identity"] == identity(who)
    with np.load(source(who, task), allow_pickle=False) as raw:
        x = dict(raw)
    a = m["tables"][task]
    assert {k: sha256(v.tobytes()).hexdigest() for k, v in x.items()} == a["digest"]
    assert x["ref"].shape == (a["rows"], 5, 5, 2)
    assert np.unique(x["ref"][x["ref"] >= 0]).size == a["distinct_tokens"]
    assert np.all(np.diff(x["offset"]) > 0) and len(x["tokens"]) == x["offset"][-1]
    return x, m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("who", choices=PRIMARY)
    parser.add_argument("--check", action="store_true")
    enroll(**vars(parser.parse_args()))
