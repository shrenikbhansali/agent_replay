"""Audit sampled PPE comparisons on the 13 shared reward models plus length."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

import bounds as bd
import match
import ppe

P = 5
OVERALL = "macro"
RULES = (
    "released",
    "nearest",
    "farthest",
    "uniform",
    "half_released",
    "half_uniform",
    "within_side",
    "cross32",
    "top32",
)
VARIANTS = ("free", "sides_relaxed", "half", "no_repeated_endpoint", "distinct_texts")


def repeats(a, b):
    return (
        (np.diff(np.sort(a, axis=1), axis=1) == 0)
        | (np.diff(np.sort(b, axis=1), axis=1) == 0)
    ).any(axis=1)


def prepare(root, t):
    x, m = ppe.load(root, t)
    assert m["models"][-1] == ppe.CONTROL
    names = m["models"]
    assert names[:-1] == sorted(names[:-1]) and len(names) == 14
    y = x["y"]
    d = match.support(y, x["original"])

    def score(design, wide=False):
        return match.alternatives(x["scores"], x["length"], design, wide=wide)

    s = score(d)
    free = score(d, True)
    loose = dict(d)
    loose["main"] = [
        match.legal(c.tolist(), w.tolist(), [True] * P)[0]
        for c, w in zip(d["correct"], d["wrong"], strict=True)
    ]
    other = score(loose)
    half = bd.reduction(s["half"], s, np.add) / s["n"][:, None]
    table = dict(
        released=s["released"],
        nearest=s["nearest"],
        farthest=s["farthest"],
        uniform=s["mean"],
        half_released=s["half_original"] / 2.0,
        half_uniform=half / 2.0,
        within_side=free["mean"],
        cross32=match.auc(y, x["scores"]) * P,
        top32=match.utility(y, x["scores"]) * P,
    )
    assert tuple(table) == RULES
    assert [m["files"][k]["wins"] for k in names] == s["released"].sum(0).tolist()
    dup = repeats(d["correct"], d["wrong"])
    info = dict(
        n=len(y),
        prompts=m["prompts"],
        repeated_pairs=m["repeated_pairs"],
        repeated_endpoint=int(dup.sum()),
        shared_text_rows=m["shared_text_rows"],
        pairings=int(s["n"].sum()),
        flexible=int((s["n"] > 1).sum()),
        missing=m["missing"],
        files=m["files"],
        generators=m["generators"],
    )
    return dict(
        task=t,
        names=names,
        x=x,
        d=d,
        stats=s,
        free=free,
        other=other,
        dup=dup,
        table=table,
        info=info,
    )


def take_best(panel, i, j, op):
    """Check an extremizer for a model pair by constructing all five new ordered pairs."""
    s = panel["stats"]
    x = panel["x"]
    d = panel["d"]
    g = s["count"][:, i] - s["count"][:, j]
    ix = bd.first_best(g, s, op)
    c, w, left = d["correct"], d["wrong"], d["left"]
    new = s["idx"][ix]
    pairs = np.stack([np.where(left, c, new), np.where(left, new, c)], axis=-1)
    # The two unsorted presentation columns retain their row-wise multisets.
    assert np.array_equal(np.sort(x["original"], axis=1), np.sort(pairs, axis=1))
    trial = np.arange(len(ix))[:, None, None]
    assert np.array_equal(x["y"][trial, pairs], x["y"][trial, x["original"]])
    assert np.array_equal(np.sort(w, axis=1), np.sort(new, axis=1))
    # A repeated row pair must still have the same group of repeat counts.
    ids = c * 32 + w
    named = c * 32 + new
    freq = lambda a: np.sort((a[:, :, None] == a[:, None, :]).sum(-1), axis=1)
    assert np.array_equal(freq(ids), freq(named))
    first, second = np.moveaxis(pairs, -1, 0)
    row = np.arange(len(ix))[:, None]
    ok = (x["scores"][row, first] > x["scores"][row, second]) == left[..., None]
    assert np.array_equal(ok.sum(1), s["count"][ix])
    return ok.sum(1)


def ranges(panel, k, keep):
    s = panel["stats"]
    a, b = np.triu_indices(k, 1)
    records = []
    for which, key, mul in (
        (panel["free"], "count", 1),
        (panel["other"], "count", 1),
        (s, "half", 2),
        (s, "count", 1),
    ):
        tab = which[key]
        d = tab[:, a] - tab[:, b]
        v = np.stack(
            [bd.reduction(d, which, op) for op in (np.minimum, np.maximum)], axis=1
        )
        records.append(v / mul)
    clean = ~panel["dup"]
    z = dict(
        free=records[0],
        sides_relaxed=records[1],
        half=records[2],
        no_repeated_endpoint=records[3][clean],
        distinct_texts=records[3][keep],
    )
    assert tuple(z) == VARIANTS
    return z


def rank(a):
    return np.argsort(-np.round(a, 10), kind="stable").tolist()


def point(panels):
    return {
        k: np.mean([p["table"][k].mean(0) for p in panels], axis=0) * (100.0 / P)
        for k in RULES
    }


def pair_changes(x, y):
    i, j = np.triu_indices(len(x), 1)
    a = np.sign(np.round(x[i] - x[j], 10))
    b = np.sign(np.round(y[i] - y[j], 10))
    return dict(
        strict=int((a * b < 0).sum()),
        new_tie=int(((a != 0) & (b == 0)).sum()),
        untied=int(((a == 0) & (b != 0)).sum()),
    )


def summary(key, panels, parts, variants):
    vals = point(panels)
    k = len(vals["released"]) - 1
    ixs = rank(vals["released"][:k])
    first, second = ixs[:2]
    pairs = [(int(i), int(j)) for i, j in zip(*np.triu_indices(k, 1))]
    ii = {p: l for l, p in enumerate(pairs)}
    alt = {
        r: np.mean([v[r].mean(0) for v in variants], axis=0) * (100.0 / P)
        for r in VARIANTS
    }
    checks = []
    for u, a in enumerate(ixs):
        for b in ixs[u + 1 :]:
            p = (min(a, b), max(a, b))
            sign = 1 if a < b else -1
            z = bd.ordered(bd.joint([v[p] for v in parts], P), sign)

            def check(f, h):
                assert abs(z[f] - (vals[h][a] - vals[h][b])) < 1.0e-10

            check("released", "released")
            check("expectation", "uniform")
            # Check both endpoints directly from the ordered lists.
            for op, name in ((np.minimum, "lo"), (np.maximum, "hi")):
                counts = np.mean(
                    [take_best(v, a, b, op).mean(0) for v in panels], axis=0
                )
                assert abs((counts[a] - counts[b]) * 100.0 / P - z[name]) < 1.0e-10
                if a == first and b == second:
                    z[name + "_field"] = (counts * 100.0 / P).tolist()
            # Only leaderboard leaders need a minimum cost to flip.
            if a == first:
                front = bd.joint(
                    [bd.contrast(v["stats"], a, b, P, True) for v in panels], P
                )
                z.update({k: front[k] for k in ("flip_rows", "flip_slots")})
                assert (z["lo"] < 0) == (z["flip_rows"] is not None)
            z["alt"] = {
                r: sorted([float(x) * sign for x in alt[r][:, ii[p]]]) for r in VARIANTS
            }
            for r in ("free", "sides_relaxed"):
                lo, hi = z["alt"][r]
                assert lo <= z["lo"] + 1.0e-9 and hi >= z["hi"] - 1.0e-9
            checks.append({"a": a, "b": b, **z})
    assert (
        checks[0]["a"] == first
        and checks[0]["b"] == second
        and len(checks) == k * (k - 1) // 2
    )
    changes = {r: pair_changes(vals["released"][:k], vals[r][:k]) for r in RULES}
    stats = dict(
        task=key,
        rows=sum(len(p["dup"]) for p in panels),
        leader=first,
        runner=second,
        both=sum(z["both"] for z in checks),
        strict_both=sum(z["both"] and z["released"] > 0 for z in checks),
        tied=sum(z["released"] == 0 for z in checks),
        challengers=sum(z["lo"] < 0 for z in checks if z["a"] == first),
        min_flip_rows=min(
            (z["flip_rows"] for z in checks if z.get("flip_rows")), default=None
        ),
        min_flip_slots=min(
            (z["flip_slots"] for z in checks if z.get("flip_slots")), default=None
        ),
        expected_inversions=sum(z["loss"] for z in checks if z["released"] > 0),
        leader_upset_bound=min(1.0, sum(z["loss"] for z in checks if z["a"] == first)),
        leader_upset_floor=max(z["loss"] for z in checks if z["a"] == first),
        by_variant={
            r: sum(
                z["alt"][r][0] < -1.0e-10 and z["alt"][r][1] > 1.0e-10 for z in checks
            )
            for r in VARIANTS
        },
        changes=changes,
        length_rules=pair_changes(vals["nearest"][:k], vals["farthest"][:k]),
        added_change=pair_changes(vals["half_uniform"][:k], vals["cross32"][:k]),
        winners={r: rank(vals[r][:k])[0] for r in RULES},
        values={r: a.tolist() for r, a in vals.items()},
        pairs=checks,
    )
    return stats


def distinct(root, panel):
    from zipfile import ZipFile

    t = panel["task"]
    with ZipFile(root / "data.zip") as z:
        b = z.read(f"data/{t}_best_of_k/{ppe.FIRST}.json")
    from hashlib import sha256

    assert sha256(b).hexdigest() == panel["info"]["files"][ppe.FIRST]["digest"]
    rows = ppe.loads(b)
    _, pairs, _, texts, _ = ppe.standardize(rows, sorted(map(ppe.tag, rows)))
    assert np.array_equal(pairs, panel["x"]["original"])
    keep = np.array([len(set(doc)) == 32 for _, doc in texts], bool)
    assert (~keep).sum() == panel["info"]["shared_text_rows"]
    return keep


def compute(root):
    prepared = []
    parts = []
    variants = []
    for t in ppe.TASKS:
        p = prepare(root, t)
        k = len(p["names"]) - 1
        variants.append(ranges(p, k, distinct(root, p)))
        p.pop("other")
        p.pop("free")
        prepared.append(p)
        parts.append(
            {
                (int(i), int(j)): bd.contrast(p["stats"], i, j, P)
                for i, j in zip(*np.triu_indices(k, 1))
            }
        )
    names = prepared[0]["names"]
    assert all(v["names"] == names for v in prepared)
    result = dict(
        models=names,
        sources={key: val[1] for key, val in ppe.SOURCES.items()},
        data={p["task"]: p["info"] for p in prepared},
        panels={},
    )
    for t, p, c, v in zip(ppe.TASKS, prepared, parts, variants, strict=True):
        result["panels"][t] = summary(t, [p], [c], [v])
    result["panels"][OVERALL] = summary(OVERALL, prepared, parts, variants)
    return result


def print_summary(report):
    names = report["models"]
    print(
        "13 RMs, excluding the length control from ranking. Differences in percentage points."
    )
    for t, s in report["panels"].items():
        c = s["pairs"][0]
        print(
            t,
            names[s["leader"]],
            "vs",
            names[s["runner"]],
            f"{c['released']:+.2f}",
            f"[{c['lo']:+.2f},{c['hi']:+.2f}]",
            f"{s['strict_both']}/{78-s['tied']} strict",
            "challengers",
            s["challengers"],
            "P(runner wins)",
            f"{c['loss']:.4g}",
            "E[flips]",
            f"{s['expected_inversions']:.3f}",
        )


def serialize(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=1) + "\n"


def check_result(actual, path):
    def close(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for k, v in a.items():
                close(v, b[k])
        elif isinstance(a, list):
            assert len(a) == len(b)
            for q, r in zip(a, b, strict=True):
                close(q, r)
        elif isinstance(a, float):
            # Important for the rare-event tails. Avoid a large absolute tolerance.
            assert abs(a - b) <= 1.0e-11 * max(abs(a), abs(b), 1.0e-260), (a, b)
        else:
            assert a == b

    close(actual, json.loads(path.read_bytes()))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python without -O so that all checks run")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    writing = p.add_mutually_exclusive_group()
    writing.add_argument("--output", type=Path)
    writing.add_argument("--check", type=Path)
    opts = p.parse_args()
    report = compute(opts.cache)
    print_summary(report)
    if opts.output:
        opts.output.parent.mkdir(exist_ok=True, parents=True)
        opts.output.write_text(serialize(report))
    if opts.check:
        check_result(report, opts.check)
        print("Verified", opts.check)
