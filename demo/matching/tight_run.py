"""Check exact attainability from one binding rival and unit steps."""

import argparse
from hashlib import sha256
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from pathlib import Path
import json
from tight import compute, merge
from question_run import load, questions


def panel(work):
    root, groupdir, name, entry, whole, all_models = work
    if entry["file"]:
        rows = load(root, name, entry)
    else:
        z = root / (name + ".npz")
        assert sha256(z.read_bytes()).hexdigest() == entry["sha"]
        with np.load(z, allow_pickle=False) as f:
            rows = np.split(f["options"].astype(np.int64), np.cumsum(f["sizes"])[:-1])
        assert all(len(x) == len(rows[0]) for x in rows)
        np.testing.assert_allclose(
            sum(x.mean(0) for x in rows), entry["reference"], atol=1e-9, rtol=0
        )
    if whole:
        rows = merge(rows, questions(groupdir, name.split("_", 1)[1]))
    results = {}
    b = entry["order"][1]
    for j in range(len(entry["names"])) if all_models else [b]:
        ks = [1, 13, 26, 52] if name == "original_gpqa" and b == j else [1]
        for k in ks:
            ans = compute(rows, j, k)
            if k == 1 and not whole:
                majority = str(j) in entry["rules"]
                if ans["status"] != "open":
                    assert (Q(ans["bound"]) > Q(1, 2)) == majority
                if Q(ans["bound"]) <= Q(1, 2):
                    assert not majority
            results[f"{j}_{k}"] = ans
            if j == b:
                print(name, whole, j, k, ans["status"], ans["bound"], flush=True)
    return name, results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    tables = json.loads((a.root / "panels.json").read_bytes())
    whole = a.questions is not None
    todo = [
        (a.root, a.questions, k, v, whole, a.all)
        for k, v in tables.items()
        if k not in ["repeat_gpqa", "instruction_gpqa"]
        and (
            (a.all and not whole)
            or (k.startswith(("original_", "joint_")) and "_rmb_" not in k)
        )
    ]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        z = dict(ex.map(panel, todo))
    print(
        Counter(
            r["status"] for a0 in z.values() for r in a0.values() if r["margin"] == 1
        )
    )
    if a.save:
        if not a.check and not a.save.exists():
            with a.save.open("x") as f:
                f.write(json.dumps(z, indent=1, sort_keys=True) + "\n")
        assert z == json.loads(a.save.read_bytes())
        print("verified", a.save.name)
