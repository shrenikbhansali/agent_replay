"""Search for champion schedules. No optimizer is used to check the results."""

import argparse
from fractions import Fraction as Q
from pathlib import Path
from hashlib import sha256
import json
import time

import numpy as np
import uniform_bound as ub
from winner_counts import enroll
from balanced_files import columns


def build(root, bounds, t, j, k):
    info, rows = ub.table(root, t)
    assert info == bounds[t]["info"]
    a = info["leader"]
    rival = next(x for x in bounds[t]["certificates"][str(j)] if x["k"] == k)
    p = Q(rival["upper"])
    assert len([w for w in rival["weights"] if w]) == 1 and rival["weights"][a]
    v = ub.gaps(rows, j)
    assert p == ub.upper(v, rival["weights"], k)
    if p == 0:
        return dict(task=t, goal=j, margin=k, p="0", schedules=[])
    quotas, spare = enroll(v, a, j, k, p)
    assert spare >= 0
    weights = Q(0)
    out = []
    for q in quotas:
        counts = q["counts"]
        weight = Q(q["weight"])
        assert weight > 0
        weights += weight * q["columns"]
        mat = columns(v, counts, a)
        scores = np.zeros((mat.shape[1], 13), dtype=np.int32)
        for row, arr, hist in zip(mat, rows, counts, strict=True):
            assert np.array_equal(np.bincount(row, minlength=len(arr)), hist)
            scores += arr[row]
        margin = scores[:, j : j + 1] - scores
        deficit = np.maximum(0, k - np.delete(margin, j, axis=1))
        low = int(np.delete(margin, [j, a], axis=1).min())
        assert deficit.max() == 0, (
            t,
            j,
            k,
            "other",
            low,
            "leader range",
            margin[:, a].min(),
            margin[:, a].max(),
            "fail",
            (deficit > 0).sum(),
        )
        assert (margin[:, a] == k).all()
        out.append(
            dict(
                units=q["columns"],
                mass=q["weight"],
                counts=[z.tolist() for z in counts],
                min_other=low,
                sha=sha256(mat.tobytes()).hexdigest(),
            )
        )
    assert weights == p
    return dict(task=t, goal=j, margin=k, p=str(p), schedules=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("bounds", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("task", choices=ub.ppe.TASKS)
    p.add_argument("--target", type=int)
    p.add_argument("--k", type=int)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    ref = json.loads(args.bounds.read_bytes())
    goal = ref[args.task]["info"]["runner"] if args.target is None else args.target
    args.folder.mkdir(parents=True, exist_ok=True)
    for s, tests in ref[args.task]["certificates"].items():
        j = int(s)
        if j != goal and not args.all:
            continue
        for c in tests:
            k = c["k"]
            if args.k and k != args.k:
                continue
            file = args.folder / f"{args.task}_{j}_{k}.json"
            if file.exists():
                continue
            start = time.monotonic()
            rec = build(args.root, ref, args.task, j, k)
            print(
                "certified candidate",
                args.task,
                j,
                k,
                rec["p"],
                [(x["units"], x["min_other"]) for x in rec["schedules"]],
                round(time.monotonic() - start, 2),
                flush=True,
            )
            with file.open("x") as f:
                json.dump(rec, f, sort_keys=True, separators=(",", ":"))
                f.write("\n")
