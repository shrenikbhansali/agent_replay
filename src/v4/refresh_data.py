"""Separate inputs and prior-only exposure for grading an unseen checkpoint change."""

import argparse
from hashlib import sha256
import os
import numpy as np
from tiebench import load_json, model_path, save_json, sha256_file
from . import ROOT
from . import swap_data as d

PROTOCOL = "d703bd58a733a57e06c07e0f6ff8ce7516f5fcf9d1c491e64cb8b454e5506b67"
PRIMARY = ("zs", "zd")
PHASES = ("prior", *PRIMARY)
TASKS = d.PPE
ROOTOUT = d.VISIBLE / "refresh"
RAW = d.NEW / "refresh"
JOBS = d.OUTPUT / "refresh"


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
    assert sha256_file(ROOT / "prereg/v4_refresh.md") == PROTOCOL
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
        provenance=sha256_file(ROOT / "env" / (who + ".json")),
        implementation=code,
        labels=labels,
        limit=cap,
        identity=identity(who),
        weights=identity(who, True),
        tables={},
    )
    for t in TASKS:
        arrays, summary = d.build(tok, who, t, cap)
        assert summary["rows"] == summary["complete"] and (arrays["ref"] >= 0).all()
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
    assert (
        m["protocol"] == PROTOCOL
        and m["name"] == who
        and m["provenance"] == sha256_file(ROOT / "env" / (who + ".json"))
    )
    assert m["implementation"] == contract() and m["identity"] == identity(who)
    with np.load(source(who, task), allow_pickle=False) as raw:
        x = dict(raw)
    a = m["tables"][task]
    assert {k: sha256(v.tobytes()).hexdigest() for k, v in x.items()} == a["digest"]
    assert x["ref"].shape == (a["rows"], 5, 5, 2)
    assert np.unique(x["ref"][x["ref"] >= 0]).size == a["distinct_tokens"]
    assert np.all(np.diff(x["offset"]) > 0) and len(x["tokens"]) == x["offset"][-1]
    return x, m


def diagonal(x):
    """Build a standalone token store for original comparisons only."""
    p = np.arange(5)
    release = x["ref"][:, p, p, :][:, :, None, :]
    ix = np.unique(release)
    assert ix[0] >= 0
    ref = np.searchsorted(ix, release)
    lengths = np.diff(x["offset"])[ix]
    assert np.array_equal(ix[ref], release)
    return dict(
        ref=ref,
        offset=np.r_[0, np.cumsum(lengths)],
        tokens=np.concatenate(
            [x["tokens"][x["offset"][i] : x["offset"][i + 1]] for i in ix]
        ),
    )


def design_root():
    return ROOTOUT / "locked.json"


def authority(phase):
    assert phase in PHASES
    if phase == "prior":
        return "released-only"
    f = design_root()
    pack = load_json(f)
    assert pack["plan"] == PROTOCOL and set(pack["policies"]) == set(TASKS)
    for t in TASKS:
        v = pack["policies"][t]
        assert v["active"] == sha256_file(ROOTOUT / "policies" / (t + ".json"))
        assert v["checksum"] == sha256_file(RAW / "policies" / (t + ".npz"))
        assert v["controls"] == 199 and len(v["batches"]) >= 1
        for group, h in v["batches"].items():
            assert h == sha256_file(RAW / "shams" / t / (group + ".npz"))
    return sha256_file(f)


def subset(phase, task):
    assert phase in PHASES
    m = "zs" if phase == "prior" else phase
    token = authority(phase)
    x, z = read(m, task)
    if phase == "prior":
        x = diagonal(x)
    return x, z, token, m


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("who", choices=PRIMARY)
    parser.add_argument("--check", action="store_true")
    enroll(**vars(parser.parse_args()))
