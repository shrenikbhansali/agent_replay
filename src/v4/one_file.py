"""Prepare and score separate visible-file populations with a shared GPU pass."""

import argparse
import sys
import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import ROOT, REPORT, RUN, one_design as design
from . import tulu_data as t, fine_score as f

NAME = "one_file"
OUT = REPORT / NAME
LOCK = OUT / "enrollment.json"
DATA = RUN / NAME / "inputs"
PROTOCOL = "b7e9c2b1b21991f129614e075cf6feb21525a81794c7b4807720cde66c9d9dbe"
MODELS = ("base", "mean", "overall", "prm")


def register():
    m = sys.modules[__name__]
    assert f.BANKS.setdefault(NAME, m) is m


def spec():
    assert sha256_file(ROOT / "prereg/v4_one_file.md") == PROTOCOL
    return dict(
        protocol=PROTOCOL,
        parent=t.spec(),
        script=sha256_file(__file__),
        rules=sha256_file(design.__file__),
        scorer=sha256_file(f.__file__),
        roles=list(design.KINDS),
    )


def raw(name):
    path = t.get(t.STORAGE, t.heads.models()[name]["pairs"])
    for entry in t.records.streams(path):
        a, b = entry["chosen"], entry["rejected"]
        assert len(a) == len(b) == 2 and a[0] == b[0]
        assert a[0]["role"] == "user" and a[1]["role"] == b[1]["role"] == "assistant"
        yield a[0]["content"], a[1]["content"], b[1]["content"]


def population():
    samples, look, stats = {}, {}, {}
    for name, tag in design.FILES.items():
        ids, header = t.records.read(t.STORAGE, tag)
        selected, parts = design.enroll(raw(name), ids)
        look[name] = design.lookup(ids)
        samples[name] = selected
        stats[name] = dict(n=len(ids), sample=parts, index=header["sha256"])
    return samples, look, stats


def enroll(threads):
    if LOCK.exists():
        load()
        return
    initial = spec()
    samples, look, stats = population()
    p = t.Pool()
    ix = {}
    for name, subset in samples.items():
        print(name, stats[name], flush=True)
        before = len(p.comps)
        for key in sorted(subset):
            q, a, b = subset[key]
            p.pair(name, q, a, b)
            i, j = p.comps[-1][1:]
            assert (name, i, j) not in ix
            ix[name, i, j] = key
        assert len(p.comps) - before == len(subset)
    sp = t.tokenizer()
    enc = []
    for start in range(0, len(p.docs), 512):
        enc.extend(t.encode(sp, p.docs[start : start + 512], threads))
    keep = t.filtered(p, enc)[0]
    x, pairs, summary = t.pack(p, enc)
    del enc
    assert len(keep) == len(x["q"])
    visible, truth = {}, {}
    for name, mat in pairs.items():
        uids = [ix[name, keep[i], keep[j]] for i, j in mat]
        assert uids == sorted(set(uids))
        visible[name] = mat
        visible[name + "_uid"] = np.asarray(uids, dtype="S64")
        stats[name]["transcripts"] = summary["retained"][name]
        assert summary["retained"][name]["eligible"] == len(uids)
    # Only now consult the other file's index, with no effect on scoring enrollment.
    for name in design.FILES:
        (other,) = design.FILES.keys() - {name}
        flags = design.assess(
            (samples[name][b.decode()] for b in visible[name + "_uid"]), look[other]
        )
        truth[name + "_truth"] = flags
        stats[name]["evaluation"] = design.count(flags)
    DATA.mkdir(parents=True, exist_ok=True)

    def dump(arr):
        return {k: t.record(DATA, k, v) for k, v in arr.items()}

    receipt = dict(
        spec=initial,
        stats=stats,
        summary=summary,
        arr=dump(x),
        visible=dump(visible),
        truth=dump(truth),
    )
    print(stats, summary, flush=True)
    print(save_json(LOCK, receipt))
    load()


def load(include=True):
    z = load_json(LOCK)
    assert z["spec"] == spec()

    def fetch(key):
        out = {}
        for label, digest in z[key].items():
            path = DATA / (label + ".npy")
            assert sha256_file(path) == digest
            out[label] = np.load(path, allow_pickle=False, mmap_mode="r")
        return out

    x = fetch("arr")
    n = z["summary"]["docs"]
    assert len(x["q"]) == n and len(x["query"]) == n and x["offset"][0] == 0
    assert len(x["offset"]) == n + 1 and x["offset"][-1] == len(x["tokens"])
    size = np.diff(x["offset"])
    assert (size > x["q"] + 1).all() and size.max() <= t.MAX
    v = fetch("visible") if include else {}
    if include:
        for name in design.FILES:
            i, j = v[name].T
            ids = v[name + "_uid"]
            assert len(i) == len(ids) == z["stats"][name]["transcripts"]["eligible"]
            assert np.all(ids[1:] > ids[:-1])
            assert v[name].min() >= 0 and v[name].max() < n and (i != j).all()
            assert np.all(x["query"][i] == x["query"][j])
            assert np.all(x["q"][i] == x["q"][j])
    return x, v, z


def labels(name, z):
    key = name + "_truth"
    path = DATA / (key + ".npy")
    assert sha256_file(path) == z["truth"][key]
    flags = np.load(path, allow_pickle=False)
    assert design.count(flags) == z["stats"][name]["evaluation"]
    return flags


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("enroll", *MODELS))
    p.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    p.add_argument("--precision", choices=f.PREC, default="fp16")
    args = p.parse_args()
    register()
    if args.action == "enroll":
        enroll(args.threads)
    else:
        f.run(args.action, args.precision, kinds=[NAME])
