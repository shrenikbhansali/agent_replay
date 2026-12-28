"""Check committee constraints, leader witnesses and reversal bounds by enumeration."""

import argparse
from collections import Counter
from itertools import combinations, permutations
import json
from math import lcm
from pathlib import Path
import numpy as np
import ppe
import check_champion as cc
import check_margins as cm


def rows_for(x):
    """Generate legal plays independently. A transposition must preserve side."""
    for i, seq in enumerate(x["original"]):
        good_left = x["y"][i, seq[:, 0]]
        good, bad = np.where(good_left[:, None], seq, seq[:, ::-1]).T
        multiplicity = sorted(Counter(zip(good, bad)).values())
        orders = []
        for alt in sorted(set(permutations(bad))):
            if Counter(zip(alt, good_left)) != Counter(zip(bad, good_left)):
                continue
            if sorted(Counter(zip(good, alt)).values()) == multiplicity:
                orders.append(alt)
        idx = orders.index(tuple(bad))
        changes = (np.asarray(orders) != bad).sum(1)
        a = x["scores"][i, good, :13]
        b = x["scores"][i, np.asarray(orders), :13]
        credit = np.where(good_left[:, None], a > b, b <= a)
        result = credit.sum(1)
        tally = credit.sum(2)
        for mode, code in (
            ("row", tally.sum(1, keepdims=True)),
            ("sorted", np.sort(tally, axis=1)),
            ("ordered", tally),
        ):
            keep = (code == code[idx]).all(1)
            yield mode, (result[keep], int(keep[:idx].sum()), changes[keep])


def verify_each(root, out, task, mode, rows, names, den):
    k = task + "_" + mode
    report = out / (k + ".json")
    r = json.loads(report.read_bytes())
    with np.load(root / "proofs" / ("difficulty_" + k + ".npz")) as f:
        v = dict(f)
    assert r["mode"] == mode and r["example"] == task
    assert r["script"] == ppe.digest(Path(__file__).with_name("difficulty.py"))
    assert r["plan"] == ppe.digest(
        Path(__file__).resolve().parents[2] / "prereg/v4_difficulty.md"
    )
    rev = v.pop("reverse")
    checked = cc.verify(rows, names, den, r, v)
    checked["source"] = ppe.digest(report)
    assert sum(len(p) > 1 for p, _, _ in rows) == r["flexible"]
    assert sum(len(p) for p, _, _ in rows) == r["options"]
    t = r["reverse"]
    orig = r["original"]["points"]
    baseline = [o for _, o, _ in rows]
    assert cc.details(rows, rev, orig, den) == t["result"]
    order = sorted(range(len(orig)), key=lambda j: (-orig[j], j), reverse=True)
    assert t["order"] == order
    score = np.array(t["result"]["points"])
    assert np.min(-np.diff(score[order])) == t["lower"]
    d = np.concatenate([p for p, _, _ in rows])
    first = np.cumsum([len(p) for p, _, _ in rows]) - [len(p) for p, _, _ in rows]
    assert (
        t["lower"]
        <= cm.certificate(-np.diff(d[:, order], axis=1), None, first, t["proof"])
        == t["upper"]
    )
    both = strict = 0
    for (a, b), ref in zip(
        combinations(range(len(names)), 2), r["pairs"]["intervals"], strict=True
    ):
        vals = [p[:, a] - p[:, b] for p, _, _ in rows]
        low, high = sum(map(min, vals)), sum(map(max, vals))
        assert ref == [a, b, orig[a] - orig[b], low, high]
        both += int(low < 0 < high)
        strict += int(low < 0 < high and orig[a] != orig[b])
    assert len(baseline) == r["n"]
    assert both == r["pairs"]["both"] and strict == r["pairs"]["strict"]
    checked.update(reversible=both, strict=strict, reverse_upper=t["upper"])
    return checked


def verify(root, out):
    tables = {}
    modes = ("row", "sorted", "ordered")
    for task in ppe.TASKS:
        x, m = ppe.load(root, task)
        tables[task] = {k: [] for k in modes}
        for mode, row in rows_for(x):
            tables[task][mode].append(row)
    summary = {}
    for task in (*ppe.TASKS, "macro"):
        panels = list(ppe.TASKS) if task == "macro" else [task]
        for mode in modes:
            parts = [tables[t][mode] for t in panels]
            scale = lcm(*map(len, parts))
            rows = [
                (p * (scale // len(part)), j, c) for part in parts for p, j, c in part
            ]
            summary[task + "_" + mode] = verify_each(
                root, out, task, mode, rows, m["models"][:13], 5 * scale * len(parts)
            )
    print("Verified", len(summary), "panels")
    file = out / "check.json"
    x = dict(checked=summary, program=ppe.digest(__file__))
    if file.is_file():
        assert x == json.loads(file.read_bytes())
    else:
        file.write_text(json.dumps(x, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    verify(args.root, args.out)
