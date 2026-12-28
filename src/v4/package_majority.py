"""Transfer compact witnesses and individual option totals, with no benchmark text."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from . import champion_cohort as bank
from tiebench import load_json, save_json, sha256_file
from balanced_files import columns
import verify_majority as audit

ROOT = bank.LOCAL / "anonymous"
RESULT = bank.DEST / "diagnostic.json"


def package(key, root, check):
    rows, meta = bank.load(key)
    record = {
        z: meta[z]
        for z in (
            "records",
            "names",
            "denominator",
            "file",
            "expectation",
            "reference",
            "order",
        )
    }
    template = bank.LOCAL / (key + ".npz")
    with np.load(template, allow_pickle=False) as r:
        pieces = {k: v.astype(np.int16) for k, v in r.items()}
        assert set(pieces) == {"options", "sizes", "index"}
        assert all(np.array_equal(r[k], pieces[k]) for k in r)
    if not key.startswith(("repeat_", "instruction_")):
        rec = load_json(bank.DEST / "cases" / (key + ".json"))
        assert rec["grid"] == sha256_file(bank.DEST / "grids" / (key + ".json"))
        assert not rec["classes"]["unresolved"]
        rules, negatives = {}, {}
        with np.load(bank.LOCAL / (key + "_chosen.npz"), allow_pickle=False) as f:
            for n, info in rec["targets"].items():
                if info["status"] == "ruled_out":
                    assert info["margin"] == sum(info["weights"])
                    negatives[n] = {k: info[k] for k in ("weights", "bound")}
                    continue
                b = int(n)
                mat = f[n]
                data = info["positive"]
                assert sha256(mat.tobytes()).hexdigest() == data["digest"]
                x = [v[:, b, None] - v for v in rows]
                counts = [
                    np.bincount(idx, minlength=len(v))
                    for idx, v in zip(mat, x, strict=True)
                ]
                pieces[n] = np.concatenate(counts).astype(np.uint16)
                # A matching byte string is required, even when ties allow many schedules.
                totals = sum(v.T @ c for v, c in zip(x, counts, strict=True))
                options = np.argsort(totals, kind="stable")
                for k in dict.fromkeys([b] + options.tolist()):
                    if np.array_equal(mat, columns(x, counts, k)):
                        rules[n] = dict(
                            priority=k, den=data["den"], digest=data["digest"]
                        )
                        break
                assert n in rules
            assert set(f.files) == set(rules)
        record.update(rules=rules, exclusions=negatives)
    dst = root / (key + ".npz")
    if not check and not dst.exists():
        np.savez_compressed(dst, **pieces)
    with np.load(dst, allow_pickle=False) as f:
        assert set(f.files) == set(pieces)
        assert all(
            f[k].dtype == v.dtype and np.array_equal(f[k], v) for k, v in pieces.items()
        )
    record["sha"] = sha256_file(dst)
    print("packed", key, flush=True)
    return record


def produce(check):
    keys = [f.stem for f in sorted((bank.DEST / "grids").glob("*.json"))]
    assert len(keys) == 23
    ROOT.mkdir(exist_ok=True)
    manifest = {key: package(key, ROOT, check) for key in keys}
    path = ROOT / "panels.json"
    if not check and not path.exists():
        save_json(path, manifest)
    assert manifest == load_json(path)


def validate(root, check):
    data = audit.verify(root)
    rpt = load_json(bank.DEST / "replay.json")["results"]
    for k, info in data.items():
        old = load_json(bank.DEST / "cases" / (k + ".json"))
        for label, count in old["classes"].items():
            assert info[label] == count
        for n, z in info["targets"].items():
            original = old["targets"][n]
            if z["ruled_out"]:
                assert original["status"] == "ruled_out"
                continue
            assert original["status"] == "verified"
            a = z["witness"]
            b = original["positive"]
            assert (a["files"], a["den"], a["minimum"]) == (
                b["files"],
                b["den"],
                b["min_gap"],
            )
            if k == "joint_gpqa":
                for mode, rec in rpt.items():
                    transfer = a["transfer"][mode]
                    v = rec["unchanged"][n]
                    assert transfer["wins"] == v["wins"]
                    for label, compare in [("low", "lower"), ("high", "upper")]:
                        assert (
                            abs(transfer[label] / transfer["scale"] - v[compare])
                            < 1.01e-12
                        )
    paper = load_json(bank.DEST.parent / "feedback/winner_check.json")
    for k, row in paper.items():
        idx = data["original_" + k]["targets"]
        leader = str(row["info"]["leader"])
        assert "witness" in idx[leader]
        for case, item in row["tests"].items():
            if case.endswith("_1"):
                n = case.split("_")[-2]
                assert ("witness" in idx[n]) == (audit.Q(item["probability"]) * 2 > 1)
    result = dict(
        code={p.name: sha256_file(p) for p in [Path(__file__), Path(audit.__file__)]},
        plan=sha256_file(bank.ROOT / "prereg/v4_majority_diagnostic.md"),
        panels=data,
    )
    if not check and not RESULT.exists():
        save_json(RESULT, result)
    assert result == json.loads(RESULT.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["make", "verify"])
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    if a.action == "make":
        produce(a.check)
    else:
        validate(ROOT, a.check)
