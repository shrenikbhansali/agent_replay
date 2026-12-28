"""Independently check a table of common leaderboard winners.

No solver and no imports from the optimizer or matching routines. Regenerate every
legal slate by scanning the 120 permutations of the losing slot numbers. Confirm
each integral witness and every dual bound including the cost of reaching first.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
from math import lcm
from pathlib import Path
import json

import numpy as np
import ppe

HERE = Path(__file__).resolve().parent


def comparisons(x, scores, half):
    """Return separate matrices of scores for each row, its original and edit counts."""
    permutations5 = np.array(list(permutations(range(5))))
    r = np.arange(len(x["y"]))[:, None]
    a, b = x["original"].transpose(2, 0, 1)
    left = x["y"][r, a]
    assert np.all(x["y"][r, b] != left)
    pos = np.where(left, a, b)
    neg = np.where(left, b, a)
    legal = (left[:, permutations5] == left[:, None, :]).all(axis=-1)
    for i, (win, loss) in enumerate(zip(pos, neg, strict=True)):

        def freq(v):
            return sorted(Counter(zip(win, v, strict=True)).values())

        old = freq(loss)
        alt = np.array(
            [
                row
                for row in sorted(set(map(tuple, loss[permutations5[legal[i]]])))
                if freq(row) == old
            ]
        )
        edits = (alt != loss).sum(axis=1)
        (idx,) = np.nonzero(edits == 0)[0].tolist()
        first = np.where(left[i], win, alt)
        second = np.where(left[i], alt, win)
        delta = scores[i, first] - scores[i, second]
        if half:
            points = 5 + (
                np.sign(delta).astype(np.int64) * np.where(left[i], 1, -1)[:, None]
            ).sum(1)
        else:
            points = ((delta > 0) == left[i, :, None]).sum(1)
        yield points, idx, edits


def matrices(root, tag, rule, extra=None):
    tasks = ppe.TASKS if tag == "macro" else [tag]
    names = None
    sizes = []
    parts = []
    for task in tasks:
        x, source = ppe.load(root, task)
        if names is None:
            names = source["models"][:13]
        assert names == source["models"][:13] and source["models"][13:] == [
            "NaiveVerbosityModel"
        ]
        scores = x["scores"][:, :, :13]
        if extra is not None:
            scores = np.concatenate([scores, extra[task]], axis=2)
        assert np.isfinite(scores).all()
        rows = list(comparisons(x, scores, rule == "half"))
        sizes.append(len(rows))
        parts.append(rows)
    if extra is not None:
        names = names + extra["names"]
    common = lcm(*sizes)
    den = common * len(tasks) * (10 if rule == "half" else 5)
    rows = [(p * (common // len(part)), o, e) for part in parts for p, o, e in part]
    return rows, names, den


def details(rows, indices, baseline, den, target=None):
    assert len(indices) == len(rows) and all(
        0 <= j < len(a) for j, (a, _, _) in zip(indices, rows, strict=True)
    )
    selected = [(a[j], int(e[j])) for j, (a, _, e) in zip(indices, rows, strict=True)]
    points = sum(a for a, _ in selected).tolist()
    edits = [e for _, e in selected]
    flips = broken = ties = 0
    for i, j in combinations(range(len(points)), 2):
        old = baseline[i] - baseline[j]
        new = points[i] - points[j]
        flips += int(old * new < 0)
        broken += int(old == 0 and new != 0)
        ties += int(old != 0 and new == 0)
    result = dict(
        points=points,
        percent=[100.0 * a / den for a in points],
        row_edits=sum(e != 0 for e in edits),
        slot_edits=sum(edits),
        fingerprint=sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
        winners=[j for j, a in enumerate(points) if a == max(points)],
        flips=flips,
        broken=broken,
        new_ties=ties,
    )
    if target is not None:
        result["margin"] = points[target] - max(points[:target] + points[target + 1 :])
    return result


def bound(rows, j, proof, price):
    """The certificate has one nonnegative integer per rival, in model order."""
    coeff = proof["multipliers"]
    assert all(type(v) is int and v >= 0 for v in coeff)
    m = sum(coeff)
    # Signed dot product is the weighted sum of margins against all rivals.
    weights = [-v for v in coeff]
    weights.insert(j, m)
    assert len(weights) == rows[0][0].shape[1] and sum(weights) == 0
    assert 2 * m * max(int(x.max()) for x, _, _ in rows) + 10**9 < 2**62
    if price:
        denom = 10**9
        num = m + sum(int((denom * (e > 0) - x @ weights).min()) for x, _, e in rows)
        out = -((-num) // denom)
    else:
        assert m > 0
        denom = m
        num = sum(int((x @ weights).max()) for x, _, _ in rows)
        out = num // denom
    assert proof["numerator"] == num and proof["denominator"] == denom
    return out


def verify(rows, names, den, report, vectors):
    original = [o for _, o, _ in rows]
    baseline = sum(x[o] for x, o, _ in rows).tolist()
    assert (
        report["names"] == names and report["den"] == den and report["n"] == len(rows)
    )
    assert report["original"] == details(rows, original, baseline, den)
    c = np.array([len(names) * z - sum(baseline) for z in baseline], dtype=np.int64)
    cov = [int(np.argmin(p @ c)) for p, _, _ in rows]
    assert report["covariance"] == details(rows, cov, baseline, den)
    np.testing.assert_array_equal(vectors["covariance"], cov)
    winners = excluded = tie_only = 0
    required = {"covariance"}
    for j, (name, cell) in enumerate(zip(names, report["targets"], strict=True)):
        required.add(f"best_{j}")
        best = details(rows, vectors[f"best_{j}"], baseline, den, j)
        assert best == cell["best"], name
        upper = bound(rows, j, cell["certificate"], False)
        assert cell["upper"] == upper and best["margin"] <= upper
        if best["margin"] > 0:
            required.add(f"cheap_{j}")
            assert cell["status"] == "winner"
            winners += 1
            cheap = details(rows, vectors[f"cheap_{j}"], baseline, den, j)
            assert cell["cheap"] == cheap and cheap["winners"] == [j]
            minimum = bound(rows, j, cell["cost_certificate"], True)
            assert minimum == cell["lower_cost"] <= cheap["row_edits"]
        elif upper <= 0:
            assert cell["status"] == "impossible"
            excluded += 1
            tie_only += int(upper == best["margin"] == 0)
        else:
            assert cell["status"] == "unresolved"
    assert report["winners"] == winners and report["excluded"] == excluded
    assert set(vectors) == required
    return dict(
        winners=winners,
        excluded=excluded,
        tie_only=tie_only,
        unresolved=len(names) - winners - excluded,
    )


def check(root, output, tag, rule):
    slug = tag + "_" + rule
    file = output / "champions" / (slug + ".json")
    report = json.loads(file.read_bytes())
    assert report["program"] == ppe.digest(HERE / "champion.py")
    assert report["matcher"] == ppe.digest(HERE / "match.py")
    assert report["reference"] == ppe.digest(output / "ppe.json")
    assert report["plan"] == ppe.digest(HERE.parents[1] / "prereg/v4_champion.md")
    assert report["rule"] == rule and report["task"] == tag
    with np.load(root / "champions" / (slug + ".npz"), allow_pickle=False) as vectors:
        out = verify(*matrices(root, tag, rule), report, vectors)
    print(slug, out, flush=True)
    return dict(**out, source=ppe.digest(file))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    results = {}
    for rule in ("official", "half"):
        for tag in (*ppe.TASKS, "macro"):
            results[tag + "_" + rule] = check(args.root, args.output, tag, rule)
    report = dict(
        checked=results, verifier=ppe.digest(__file__), loader=ppe.digest(ppe.__file__)
    )
    out = args.output / "champions" / "check.json"
    if out.is_file():
        assert json.loads(out.read_bytes()) == report
    else:
        out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
