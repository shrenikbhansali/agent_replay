"""Check two pinned numerical reports under a second NumPy runtime.

Only intervals and estimated standard errors receive a 1e-12 absolute
tolerance. Compare prompts' counts, point estimates and digests exactly.
The historical results and their generating programs remain unchanged.
"""

import argparse
from pathlib import Path
import tempfile
import math
from collections import Counter

import numpy as np

from tiebench import load_json, save_json, sha256_file
from . import split_checks as sp, report_fine as fine


def compare(rebuilt, old):
    changes = Counter()
    max_diff = 0.0

    def walk(a, b, place):
        nonlocal max_diff
        if type(a) != type(b):
            raise AssertionError((place, type(a), type(b)))
        if isinstance(a, dict):
            assert a.keys() == b.keys(), place
            for k in a:
                walk(a[k], b[k], (*place, k))
        elif isinstance(a, list):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, (*place, i))
        elif a != b:
            kind = (
                place[-1]
                if place[-1] in ("se", "paired_se")
                else ("ci95" if "ci95" in place else None)
            )
            if (
                kind is None
                or not isinstance(a, float)
                or not math.isclose(a, b, rel_tol=0, abs_tol=1.0e-12)
            ):
                raise AssertionError((place, a, b))
            max_diff = max(max_diff, abs(a - b))
            changes[kind] += 1

    walk(rebuilt, old, ())
    return dict(tolerance=1.0e-12, maximum=max_diff, entries=dict(changes))


def persist(dest, x):
    if dest.exists():
        compare(x, load_json(dest))
    else:
        print("wrote", save_json(dest, x))


def siblings():
    out = fine.f.OUT
    seen = {}
    # Redirect only the directory for newly generated reports. All score
    # arrays, receipts, and analytical code are the original frozen objects.
    with tempfile.TemporaryDirectory() as temp:
        try:
            fine.f.OUT = Path(temp)
            for key in ("sibling_core", "sibling_all"):
                old = out / "fp16" / (key + ".json")
                fine.run(key, "fp16")
                p = fine.f.OUT / "fp16" / (key + ".json")
                proof = compare(load_json(p), load_json(old))
                seen[key] = dict(archive=sha256_file(old), **proof)
        finally:
            fine.f.OUT = out
    return seen


def splits():
    source = sp.v.PATH / "split_reversal.json"
    assert sha256_file(source) == sp.SOURCE
    groups = load_json(source)["groups"]

    def prior(key):
        return {
            k: groups[j][key]
            for k, j in (
                ("all", "all"),
                ("absent", "clean"),
                ("all_uncut", "unclipped"),
            )
        }

    new = sp.current()
    old = sp.history()
    archived = sp.v.PATH / "split_current.json"
    a = load_json(archived)
    assert (
        a["analysis"] == sha256_file(sp.__file__)
        and a["source"] == sp.SOURCE
        and a["draws"] == sp.split.BOOT
    )
    info = compare(sp.summarize(new, prior("current")), a["current"])
    joined = dict(
        **a, oct24=sp.summarize(old, prior("oct24")), swing=sp.swing(old, new)
    )
    assert joined["swing"]["shared_only"]["n"] == 201
    print(joined["swing"], flush=True)
    dest = sp.v.PATH / "split_joined.json"
    persist(dest, joined)
    return dict(archive=sha256_file(archived), joined=sha256_file(dest), **info)


def run(key):
    out = sp.v.PATH / ("numerical_" + key + "_" + sha256_file(__file__)[:10] + ".json")
    rec = siblings() if key == "sibling" else splits()
    d = dict(replay=rec, program=sha256_file(__file__), numpy=np.__version__)
    print(d)
    persist(out, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("sibling", "split"))
    run(p.parse_args().key)
