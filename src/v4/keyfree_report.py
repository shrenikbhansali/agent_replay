"""Freeze statistics from the source model alone. Grade on the designated panel afterward."""

from argparse import ArgumentParser
from hashlib import sha256
import numpy as np
from tiebench import load_json, sha256_file, save_json
from . import NEW, REPORT, ROOT
import keyfree as k
import binary_law
import binary_report
import score_columns

PIN = "c8f91b079676b7a54484b4952e107d483c98116f9d373f4b41beeeec0828f3b4"


def files(name, tag):
    meta = REPORT / name / "panels" / (tag + ".json")
    data = NEW / name / "panels" / (tag + ".npz")
    info = load_json(meta)
    assert info["panel"] == tag and info["archive"] == sha256_file(data)
    return info, meta, data


def run(tag, source, destination, subset, check):
    assert sha256_file(ROOT / "prereg/v4_without_keys.md") == PIN
    x, ref, raw = files(source, tag)
    ids = NEW / source / "identities" / (tag + ".npy")
    path = REPORT / source / "identities" / (tag + ".json")
    proof = load_json(path)
    assert (
        proof["verified"]
        and proof["panel"] == sha256_file(ref)
        and proof["protocol"] == PIN
    )
    assert proof["roster"] == x["roster"] and sha256_file(ids) == proof["stored"]
    m = np.load(ids, allow_pickle=False)
    assert sha256(m.tobytes()).hexdigest() == proof["identities"]
    with np.load(raw, allow_pickle=False) as f:
        sizes = f["sizes"]
    target = x["roster"].index("ms24")
    frozen, stamps = k.design(m, sizes)
    # No access to the destination table until the design is fixed.
    y, lbl, arr = files(destination, tag)
    assert x["roster"] == y["roster"]
    assert x["lengths"]["digest"] == y["lengths"]["digest"]
    z = binary_report.read(arr, len(x["roster"]))
    assert np.array_equal(z["sizes"], sizes)
    row = k.analyze(z, frozen, subset, target, full=subset == "all")
    doc = dict(
        inputs=sha256_file(path),
        outcomes=sha256_file(lbl),
        designs=stamps,
        roster=x["roster"],
        source=source,
        destination=destination,
        subset=subset,
        tag=tag,
        protocol=PIN,
        answer=row,
        code={
            mod.__name__: sha256_file(mod.__file__)
            for mod in (k, binary_report, binary_law, score_columns)
        },
        program=sha256_file(__file__),
    )
    dst = REPORT / "keyfree" / (source + "-" + destination) / f"{tag}_{subset}.json"
    if not dst.exists() and not check:
        save_json(dst, doc)
    assert load_json(dst) == doc
    print(
        "verified",
        tag,
        source,
        destination,
        subset,
        "pass",
        row["laws"][str(target)]["test"],
        flush=True,
    )


if __name__ == "__main__":
    a = ArgumentParser()
    names = ["answer_order", "answer_retest"]
    a.add_argument("tag")
    a.add_argument("--source", choices=names, default=names[0])
    a.add_argument("--destination", choices=names, default=names[0])
    a.add_argument("--check", action="store_true")
    a.add_argument(
        "--subset", choices=["all", "unflagged", "clean", "every"], default="every"
    )
    p = a.parse_args()
    for subset in ["all", "unflagged", "clean"] if p.subset == "every" else [p.subset]:
        run(p.tag, p.source, p.destination, subset, p.check)
