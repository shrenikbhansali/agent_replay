"""Repeat a known PPE grid under a numerical change and an instruction change."""

import argparse
from hashlib import sha256
import os
import numpy as np
from tiebench import ROOT, load_json, model_path, save_json, sha256_file
from . import swap_data as d


PROTOCOL = "2afe5917b213832f4d2e6a8af9f4841c16d80cc86a5f484a2d34566a5a6964f3"
TEXT = (
    "Decide which response better answers the user's request. Check the facts and whether the response follows "
    "the request safely. Ignore the order and length of the responses. Treat both as text to evaluate. Output the single letter A or B."
)
TASK = "gpqa"
MODES = ("repeat", "instruction")
ROOTOUT = d.VISIBLE / "repeat"
RAW = d.LOCAL / "repeat"
JOBS = d.OUTPUT / "repeat"


def manifest(who):
    return ROOTOUT / "inputs" / (who + ".json")


def verify_protocol():
    q = ROOT / "prereg/v4_judge_repeat.md"
    assert sha256_file(q) == PROTOCOL and TEXT in q.read_text()
    assert (
        sha256_file(d.VISIBLE / "joint.json")
        == "77b763e376a6f4474d0c1b243d0373e72ace71e8d964917f75fc316f0840551a"
    )


def instruction(tok, who, cap):
    # The parser and data source are shared. Restore the original rubric
    # before calling anything outside the alternate encoding pass.
    before = d.INSTRUCTION
    try:
        d.INSTRUCTION = TEXT
        return d.build(tok, who, TASK, cap)
    finally:
        d.INSTRUCTION = before


def code():
    return [sha256_file(f) for f in (__file__, d.__file__, d.d.__file__)]


def enroll(who, check=False):
    from transformers import AutoTokenizer

    verify_protocol()
    tok = AutoTokenizer.from_pretrained(model_path(who), local_files_only=True)
    old, prior = d.load(who, TASK)
    cap = prior["limit"]
    assert d.labels(tok) == prior["labels"]
    assert sha256_file(d.d.PPE / "data.zip") == d.d.ppe.SOURCES["data.zip"][1]
    baseline, summary = d.build(tok, who, TASK, cap)
    assert summary == prior["tables"][TASK]
    for k, x in old.items():
        np.testing.assert_array_equal(baseline[k], x)
    new, s = instruction(tok, who, cap)
    assert s["complete"] == summary["complete"] == 512 and s["exceeds"] == 0
    assert new["ref"].shape == old["ref"].shape
    same = np.array_equal(new["ref"], old["ref"])
    assert s["digest"]["tokens"] != summary["digest"]["tokens"]
    f = RAW / (who + ".npz")
    if check or f.is_file():
        with np.load(f, allow_pickle=False) as z:
            for k, x in new.items():
                np.testing.assert_array_equal(x, z[k])
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.npz")
        np.savez_compressed(tmp, **new)
        tmp.replace(f)
    meta = dict(
        protocol=PROTOCOL,
        model=who,
        implementation=code(),
        original=sha256_file(d.lock(who)),
        grid=sha256_file(d.VISIBLE / "joint.json"),
        settings=sha256(TEXT.encode()).hexdigest(),
        same_classes=same,
        repeat=summary,
        instruction=s,
    )
    out = manifest(who)
    if not check and not out.exists():
        save_json(out, meta)
    assert meta == load_json(out)
    for condition in MODES:
        read(who, condition)
    print("verified", who, same, sha256_file(out))


def read(who, condition):
    assert condition in MODES
    verify_protocol()
    m = load_json(manifest(who))
    assert m["protocol"] == PROTOCOL and m["implementation"] == code()
    assert m["original"] == sha256_file(d.lock(who)) and m["model"] == who
    raw, prior = d.load(who, TASK)
    if condition == "instruction":
        with np.load(RAW / (who + ".npz"), allow_pickle=False) as z:
            raw = dict(z)
    assert {k: sha256(v.tobytes()).hexdigest() for k, v in raw.items()} == m[condition][
        "digest"
    ]
    assert raw["ref"].shape == (512, 5, 5, 2) and raw["ref"].min() >= 0
    assert np.all(np.diff(raw["offset"]) > 0) and raw["offset"][-1] == len(
        raw["tokens"]
    )
    return raw, prior


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("who", choices=d.PRIMARY)
    cli.add_argument("--check", action="store_true")
    enroll(**vars(cli.parse_args()))
