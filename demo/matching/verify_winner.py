"""Certify exact champion probabilities directly from PPE and the compressed files.

Requires NumPy. No solver, random number generator or optimization routine.
The independent legality calculation first partitions occurrences by side.
Every file is evaluated by all 13 models. Assertions must remain enabled.
"""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from balanced_files import columns
import match
import ppe


def assemble(root, task):
    data, meta = ppe.load(root, task)
    labels, original, score = (data[k] for k in ("y", "original", "scores"))
    score = score[:, :, :13]
    design = match.support(labels, original)
    source = np.array(
        [ppe.choices(labels, original, score[:, :, j])[0].sum() for j in range(13)]
    )
    order = np.argsort(-source, kind="stable")
    leader, runner = map(int, order[:2])
    assert source[leader] > source[runner]
    totals = np.zeros(13, dtype=np.int64)
    results = []
    for r, alt in enumerate(design["main"]):
        old = tuple(design["wrong"][r])
        gold = design["correct"][r]
        left = design["left"][r].astype(bool)
        assert list(alt) == sorted(set(alt)) and old in alt
        assert 0 < len(alt) <= 120 and len(gold) == 5
        profile = sorted(Counter(zip(gold, old, strict=True)).values())
        hist = Counter(zip(old, left, strict=True))
        for b in alt:
            assert Counter(zip(b, left, strict=True)) == hist
            assert sorted(Counter(zip(gold, b, strict=True)).values()) == profile
        # Reconstruct the actual left and right indices. A tied score picks right.
        left_id = np.where(left, gold, alt)
        right_id = np.where(left, alt, gold)
        assert np.all(labels[r, left_id] == left) and np.all(
            labels[r, right_id] != left
        )
        scores = (
            (score[r, left_id, :] > score[r, right_id, :]) == left[None, :, None]
        ).sum(axis=1)
        assert scores.shape == (len(alt), 13)
        totals += scores[alt.index(old)]
        results.append(scores)
    assert np.array_equal(totals, source)
    return dict(
        task=task,
        leader=leader,
        runner=runner,
        decisions=totals.tolist(),
        rows=len(results),
        names=meta["models"][:13],
    ), results


def cut_bound(tables, a, b, k, p):
    """For any per-row thresholds c, p(k-sum c) <= sum E[(surplus-c)+]."""
    assert 0 <= p < 1 and k >= 1 and a != b
    excess = Q(0)
    intercept = k
    frequency = Counter()
    for z in tables:
        x = sorted((int(s[b]) - int(s[a]) for s in z), reverse=True)
        cutoff = x[int(p * len(x))]
        frequency[cutoff] += 1
        intercept -= cutoff
        excess += Q(sum(max(v - cutoff, 0) for v in x), len(x))
    assert intercept > 0 and p == excess / intercept
    return dict(
        thresholds={str(i): f for i, f in sorted(frequency.items())},
        numerator=str(excess),
        denominator=intercept,
    )


def shared(tables, leader):
    """Uniform choice of one location in [0,1) for the whole task."""
    breaks = {Q(j, len(z)) for z in tables for j in range(len(z))}
    intervals = sorted(breaks | {Q(1)})
    hits = [Counter() for _ in tables]
    minimum = []
    for low, high in zip(intervals, intervals[1:]):
        s = np.zeros(13, dtype=np.int64)
        for i, z in enumerate(tables):
            k = int(low * len(z))
            assert k < len(z) and high <= Q(k + 1, len(z))
            s += z[k]
            hits[i][k] += high - low
        minimum.append(int(s[leader] - np.delete(s, leader).max()))
    for q, z in zip(hits, tables, strict=True):
        assert len(q) == len(z) and set(q.values()) == {Q(1, len(z))}
    assert min(minimum) > 0
    return dict(minimum=min(minimum), intervals=len(minimum))


def check_schedule(z, b, a, k, s):
    """Expand into a matrix of option indices and evaluate it independently."""
    n = s["units"]
    assert type(n) is int and 0 < n <= 100000
    counts = []
    for v, row in zip(z, s["counts"], strict=True):
        assert len(row) == len(v) and all(type(r) is int and 0 <= r <= n for r in row)
        assert sum(row) == n
        counts.append(np.asarray(row, dtype=np.int64))
    views = [r[:, b : b + 1] - r for r in z]
    x = columns(views, counts, a)
    assert x.dtype == np.uint8 and x.shape == (len(z), n)
    assert sha256(x.tobytes()).hexdigest() == s["sha"]
    totals = np.zeros((n, 13), np.int64)
    used = []
    for r, options, c in zip(x, z, counts, strict=True):
        assert int(r.max()) < len(options)
        measured = np.bincount(r, minlength=len(options))
        assert np.array_equal(measured, c)
        totals += options[r]
        used.append(measured.tolist())
    delta = totals[:, b : b + 1] - totals
    assert np.all(np.delete(delta, b, axis=1) >= k)
    assert np.all(delta[:, a] == k)
    low = int(np.delete(delta, [b, a], axis=1).min())
    assert low == s["min_other"]
    return used, dict(units=n, mass=s["mass"], sha=s["sha"], min_other=low)


def check_masses(lengths, runs, p):
    """The remaining schedule can be completed independently, one row at a time."""
    assert all(w > 0 and n > 0 for w, n, _ in runs)
    assert sum(w * n for w, n, _ in runs) == p
    for i, m in enumerate(lengths):
        used = [Q(0)] * m
        for w, n, counts in runs:
            assert len(counts[i]) == m and sum(counts[i]) == n
            used = [v + w * x for v, x in zip(used, counts[i], strict=True)]
        rest = [Q(1, m) - u for u in used]
        assert min(rest) >= 0
        assert sum(rest) == 1 - p
        # For p<1 use the residual probability rest[j]/(1-p) on option j.
        assert all(v + y == Q(1, m) for v, y in zip(used, rest, strict=True))


def verify(z, info, b, k, record):
    task = info["task"]
    a = info["leader"]
    assert (
        b != a
        and 0 <= b < 13
        and record["goal"] == b
        and record["task"] == task
        and record["margin"] == k
    )
    p = Q(record["p"])
    upper = cut_bound(z, a, b, k, p)
    runs = []
    out = []
    for s in record["schedules"]:
        used, stats = check_schedule(z, b, a, k, s)
        runs.append((Q(s["mass"]), s["units"], used))
        out.append(stats)
    check_masses(list(map(len, z)), runs, p)
    return dict(probability=str(p), bound=upper, witnesses=out)


def tasks(directory, store, names, quick=False):
    certs = {}
    for t in names:
        info, z = assemble(store, t)
        entry = dict(info=info, old_leader=shared(z, info["leader"]), tests={})
        n = 5 * len(z)
        for goal in range(13):
            if goal == info["leader"]:
                continue
            if goal == info["runner"]:
                ks = [1] if quick else [1, *[(n + c - 1) // c for c in (200, 100, 50)]]
            elif t == "gpqa" and not quick:
                ks = [1]
            else:
                continue
            for k in ks:
                name = f"{t}_{goal}_{k}"
                data = json.loads((directory / (name + ".json")).read_bytes())
                output = verify(z, info, goal, k, data)
                if t == "gpqa" and k == 1:
                    assert Q(output["probability"]) > Q(1, 2)
                entry["tests"][name] = output
                print("Verified", t, goal, k, output["probability"], flush=True)
        certs[t] = entry
    return certs


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please keep assertions enabled.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("--directory", type=Path, default=Path(__file__).parent / "winners")
    p.add_argument("--task", choices=ppe.TASKS)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--cached", action="store_true")
    a = p.parse_args()
    ts = [a.task] if a.task else ppe.TASKS
    if not a.cached:
        ppe.cache(a.store, ts, download=a.download)
    out = tasks(a.directory, a.store, ts, a.quick)
    if a.output:
        if not a.output.exists():
            with a.output.open("x") as f:
                json.dump(out, f, indent=2, sort_keys=True)
                f.write("\n")
        assert json.loads(a.output.read_bytes()) == out
