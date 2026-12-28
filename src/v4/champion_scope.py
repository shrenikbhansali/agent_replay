"""Do the fixed-marginal majority certificates generalize to other score tables?"""

import argparse
from fractions import Fraction as Q

import numpy as np
from . import champion_cohort as bank
from tiebench import load_json, save_json, sha256_file
import majority as m
import dependence
from row_draws import odds


def differences(rows, b):
    return [np.asarray(z[:, b : b + 1] - z, np.int64) for z in rows]


def summarize(key, check):
    assert not key.startswith(("repeat_", "instruction_"))
    rows, meta = bank.load(key)
    grid = bank.DEST / "grids" / (key + ".json")
    arrays = bank.LOCAL / (key + "_chosen.npz")
    path = bank.DEST / "cases" / (key + ".json")
    first, second = meta["order"][:2]
    x = [(row[:, second] - row[:, first]).tolist() for row in rows]
    law = dependence.block_draw(x, range(len(x)))
    primary = {
        k: odds(dependence.chance(law, g))
        for k, g in [("strict", 1), ("not_losing", 0)]
    }
    primary.update(
        mean=str(dependence.expectation(law)),
        old=meta["reference"][second] - meta["reference"][first],
    )
    certs = {}
    chosen = {}
    known = None
    if check:
        known = load_json(path)
        with np.load(arrays, allow_pickle=False) as f:
            chosen = {k: f[k] for k in f.files}
    for j in range(len(meta["names"])):
        n = str(j)
        v = differences(rows, j)
        proof = m.upper(v, j)
        assert proof["weights"][j] == 0
        p = Q(proof["bound"])
        case = "ruled_out"
        if p > Q(1, 2):
            if check:
                cols = chosen.get(n)
                rec = (
                    None
                    if cols is None
                    else m.check(v, j, cols, known["targets"][n]["positive"]["den"])
                )
            else:
                rec, cols = m.search(v, j)
            if rec is not None:
                assert Q(1, 2) < Q(rec["lower"]) <= p
                chosen[n] = cols
                case = "verified"
                proof.update(positive=rec)
            else:
                case = "unresolved"
        assert (n in chosen) == (case == "verified")
        certs[n] = dict(proof, status=case)
        print("classified", key, meta["names"][j], case, round(float(p), 6), flush=True)
    categories = {
        c: sum(v["status"] == c for v in certs.values())
        for c in ["ruled_out", "verified", "unresolved"]
    }
    assert sum(categories.values()) == len(meta["names"])
    obj = dict(
        key=key,
        grid=sha256_file(grid),
        reporter=sha256_file(__file__),
        code={
            p: sha256_file(bank.ROOT / "demo/matching" / (p + ".py"))
            for p in (
                "majority",
                "balanced_files",
                "uniform_bound",
                "dependence",
                "row_draws",
            )
        },
        primary=primary,
        targets=certs,
        classes=categories,
    )
    assert all(v in certs for v in chosen)
    if not check and not path.exists():
        np.savez_compressed(arrays, **chosen)
        save_json(path, obj)
    assert load_json(path) == obj
    print("results", key, categories, flush=True)


def readout(check):
    orig = "joint_gpqa"
    source = bank.DEST / "cases" / (orig + ".json")
    rec = load_json(source)
    path = bank.DEST / "replay.json"
    tables, header = bank.load(orig)
    results = {}
    with np.load(bank.LOCAL / (orig + "_chosen.npz"), allow_pickle=False) as data:
        for mode in ["repeat", "instruction"]:
            alt, meta = bank.load(mode + "_gpqa")
            assert header["names"] == meta["names"]
            assert all(v.shape == w.shape for v, w in zip(alt, tables, strict=True))
            trials = {}
            for n, x in rec["targets"].items():
                if x["status"] != "verified":
                    continue
                b = int(n)
                idx = data[n]
                T = x["positive"]["den"]
                assert m.check(differences(tables, b), b, idx, T) == x["positive"]
                trials[n] = m.transfer(differences(alt, b), b, idx, T)
            results[mode] = dict(proof=meta["grid"], unchanged=trials)
    out = dict(
        results=results, original=sha256_file(source), reporter=sha256_file(__file__)
    )
    if not check and not path.exists():
        save_json(path, out)
    assert load_json(path) == out
    print(results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", nargs="+")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for key in args.key:
        if key == "replay":
            readout(args.check)
        else:
            summarize(key, args.check)
