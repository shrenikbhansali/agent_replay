"""A single-file check under independent uniform choices, with exact probabilities.

Python 3.10+ standard library. NumPy is used only by the example-panel loader.
This program does not infer how a historical file was made.
"""

import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path


def distribution(values):
    # The integer weights count all equiprobable paths to each total.
    paths = {0: 1}
    for row in values:
        hist = Counter(row)
        new = Counter()
        for t, n in hist.items():
            for k, v in paths.items():
                new[k + t] += n * v
        paths = new
    return paths


def validate(spec):
    names = spec["names"]
    m = len(names)
    if (
        type(names) is not list
        or m < 2
        or not all(type(x) is str and x.strip() for x in names)
        or len(set(names)) != m
    ):
        raise ValueError("Supply at least two distinct model names.")
    if type(spec["rows"]) is not list or not spec["rows"]:
        raise ValueError("No rows.")
    for i, z in enumerate(spec["rows"]):
        k, options = z["chosen"], z["scores"]
        if (
            type(k) is not int
            or type(options) is not list
            or not 0 <= k < len(options)
            or any(
                type(s) is not list or len(s) != m or any(type(v) is not int for v in s)
                for s in options
            )
        ):
            raise ValueError(f"Invalid option credits or chosen index in row {i}")


def test(values, total, cutoff):
    paths = distribution(values)
    weight = sum(paths.values())
    if total not in paths:
        raise ValueError("Unattainable total.")

    # A tail is significant if its *inclusive* probability is <= the cutoff.
    def first_kept(reverse):
        count = 0
        for s in sorted(paths, reverse=reverse):
            count += paths[s]
            if count * cutoff.denominator > weight * cutoff.numerator:
                return s, count - paths[s]
        raise ArithmeticError("Cutoff is too large.")

    lo, left = first_kept(False)
    hi, right = first_kept(True)
    assert lo <= hi and left + right <= 2 * weight * cutoff
    estimate = sum(Q(sum(v), len(v)) for v in values)
    assert estimate == Q(sum(k * w for k, w in paths.items()), weight)
    return dict(
        total=total,
        mean=str(estimate),
        mean_decimal=float(estimate),
        lo=lo,
        hi=hi,
        flag=bool(total < lo or total > hi),
    ), Q(left + right, weight)


def run(spec, alpha=Q(1, 20), comparisons=None, paired=True):
    validate(spec)
    rows = spec["rows"]
    names = spec["names"]
    size = len(names) if comparisons is None else comparisons
    if type(size) is not int or size < len(names) or not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1 and comparisons >= number of models.")
    tail = Q(alpha) / (2 * size)
    entries = {}
    data = []
    bound = Q(0)
    for j, k in enumerate(names):
        trials = [[s[j] for s in e["scores"]] for e in rows]
        total = sum(e["scores"][e["chosen"]][j] for e in rows)
        entry, mass = test(trials, total, tail)
        entries[k] = entry
        data.append(trials)
        bound += mass
    leader = max(names, key=lambda k: Q(entries[k]["mean"]))
    gap = entries[leader]["lo"] - max(
        v["hi"] for k, v in entries.items() if k != leader
    )
    flags = [k for k, h in entries.items() if h["flag"]]
    assert bound <= alpha
    out = dict(
        rows=len(rows),
        alpha=str(alpha),
        comparisons=size,
        one_tail=str(tail),
        models=entries,
        first_by_mean=leader,
        flagged=flags,
        passing_gap_lower=gap,
        passing_strict_leader=leader if gap > 0 else None,
        family_flag_bound_ceiling_1e12=-((-bound * 10**12) // 1),
    )
    if paired:
        a = names.index(leader)
        tied = Q(0)
        beaten = Q(0)
        for j, trials in enumerate(data):
            if j == a:
                continue
            d = [
                [v - u for v, u in zip(x, y, strict=True)]
                for x, y in zip(trials, data[a], strict=True)
            ]
            law = distribution(d)
            positive = Q(sum(n for s, n in law.items() if s > 0), sum(law.values()))
            beaten += positive
            tied += positive + Q(law.get(0, 0), sum(law.values()))
        # Independent uniform rows, common choices across all models.
        out.update(
            strict_overtake_bound_ceiling_1e12=-((-min(Q(1), beaten) * 10**12) // 1),
            loss_of_strict_first_bound_ceiling_1e12=-((-min(Q(1), tied) * 10**12) // 1),
        )
    return out


def panel(root, name):
    import numpy as np

    meta = json.loads((root / "panels.json").read_text())[name]
    if not meta["file"]:
        raise ValueError("An actual selected option per row is required.")
    with np.load(root / (name + ".npz"), allow_pickle=False) as f:
        blocks = np.split(f["options"], np.cumsum(f["sizes"])[:-1])
        return dict(
            names=meta["names"],
            rows=[
                dict(chosen=int(idx), scores=blk.tolist())
                for idx, blk in zip(f["index"], blocks, strict=True)
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--file", type=Path, help="Your score table in the documented JSON format."
    )
    source.add_argument("--panel", help="A bundled worked example, e.g. original_gpqa.")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--alpha", type=Q, default=Q(1, 20))
    p.add_argument("--comparisons", type=int)
    p.add_argument("--skip-paired", action="store_true")
    arg = p.parse_args()
    spec = panel(arg.root, arg.panel) if arg.panel else json.loads(arg.file.read_text())
    print(
        json.dumps(run(spec, arg.alpha, arg.comparisons, not arg.skip_paired), indent=2)
    )
