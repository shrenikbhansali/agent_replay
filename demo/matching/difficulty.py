"""Preserve the reference 13-model committee's empirical difficulty, row by row."""

from pathlib import Path
import argparse
import json
import numpy as np
import match
import ppe
import champion as ch
import margins

PLAN = "05fec46a1fb67e7c7db6b850c091b3d25158be2fe74a7e0752af7b41c67452f1"
HERE = Path(__file__).resolve().parent
TASKS = ppe.TASKS
MODES = ("row", "sorted", "ordered")


def masks(x):
    s = x["scores"][:, :, :13]
    d = match.support(x["y"], x["original"])
    a = match.alternatives(s, x["length"], d)
    r = a["rows"]
    label = d["left"][r]
    ic = d["correct"][r]
    delta = s[r[:, None], ic] - s[r[:, None], a["idx"]]
    wins = (delta > 0) | ((delta == 0) & ~label[:, :, None])
    assert np.array_equal(wins.sum(1), a["count"])
    votes = wins.sum(2)
    before = votes[a["slots"] == 0][r]
    allowed = [
        votes.sum(1) == before.sum(1),
        (np.sort(votes) == np.sort(before)).all(1),
        (votes == before).all(1),
    ]
    for i, key in enumerate(MODES):
        assert allowed[i][a["slots"] == 0].all()
        if i:
            assert (allowed[i] <= allowed[i - 1]).all()
    return a, dict(zip(MODES, allowed, strict=True))


def restrict(a, keep):
    n = np.add.reduceat(keep.astype(np.int64), a["starts"])
    assert n.min() > 0
    return {**{k: a[k][keep] for k in ["count", "slots", "half"]}, "n": n}


def problem(root, tag, mode):
    parts = []
    for task in TASKS if tag == "macro" else [tag]:
        x, m = ppe.load(root, task)
        a, z = masks(x)
        parts.append(restrict(a, z[mode]))
    return m["models"][:-1], ch.merge(parts, "official")


def pairs(b):
    v = b["p"]
    i, j = np.triu_indices(v.shape[1], 1)
    diff = v[:, i] - v[:, j]
    low = np.minimum.reduceat(diff, b["start"], axis=0).sum(0)
    high = np.maximum.reduceat(diff, b["start"], axis=0).sum(0)
    before = diff[b["original"]].sum(0)
    assert (low <= before).all() and (before <= high).all()
    both = (low < 0) & (high > 0)
    return dict(
        both=int(both.sum()),
        strict=int((both & (before != 0)).sum()),
        columns=["a", "b", "before", "low", "high"],
        intervals=np.stack([i, j, before, low, high], 1).tolist(),
    )


def run(root, out, tag, mode):
    assert ppe.digest(HERE.parents[1] / "prereg/v4_difficulty.md") == PLAN
    names, b = problem(root, tag, mode)
    q = b["p"].sum(axis=1)
    assert np.array_equal(q, q[b["original"]][b["rows"]])
    print(tag, mode, len(b["p"]), pairs(b)["both"], flush=True)
    record, witness = ch.solve(names, b)
    release = np.array(record["original"]["points"])
    order = np.argsort(-release, kind="stable")[::-1]
    d = b["p"][:, order[:-1]] - b["p"][:, order[1:]]
    lo, upper, proof = ch.lp(b, d, False)
    test = ch.integer(b, d, lo, False)
    floor = int(d[test].sum(0).min())
    if floor < 1 <= upper:
        candidate = margins.seek(b, d, 1, 24)
        if candidate is not None:
            test = candidate
            floor = int(d[test].sum(0).min())
    assert floor <= upper
    reverse = dict(
        order=order.tolist(),
        lower=floor,
        upper=upper,
        proof=proof,
        result=ch.record(b, test),
    )
    witness["reverse"] = test - b["start"]
    rec = dict(
        **record,
        example=tag,
        mode=mode,
        plan=PLAN,
        script=ppe.digest(__file__),
        matcher=ppe.digest(ch.__file__),
        pairs=pairs(b),
        reverse=reverse,
        options=len(q),
        flexible=int((np.diff(np.r_[b["start"], len(q)]) > 1).sum()),
    )
    for val in witness.values():
        assert np.array_equal(q[val + b["start"]], q[b["original"]])
    slug = f"difficulty_{tag}_{mode}"
    ch.store(root / "proofs", slug, witness)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}_{mode}.json").write_text(
        json.dumps(rec, indent=2, sort_keys=True) + "\n"
    )
    print("done", tag, mode, rec["winners"], floor, upper, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("task", choices=[*TASKS, "macro", "all"])
    p.add_argument("modes", nargs="+", choices=MODES)
    args = p.parse_args()
    for k in (
        ["gpqa", "ifeval", *(t for t in TASKS if t not in ["gpqa", "ifeval"]), "macro"]
        if args.task == "all"
        else [args.task]
    ):
        for mode in args.modes:
            run(args.root, args.out, k, mode)
