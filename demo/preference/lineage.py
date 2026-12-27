"""Audit exact overlaps, within-list credit and the selection of rejected answers."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import json
import math

import numpy as np

from records import ORIGINAL, PAIRS, PUBLIC, SIGNATURE, original, read, seal


def released(data):
    """Set membership. An evaluation row contributes at most once to each outcome."""
    return (
        {q for q, *_ in data},
        {(q, a) for q, a, *_ in data},
        {(q, b) for q, a, b, *_ in data},
        {(q, a, b) for q, a, b, *_ in data},
    )


def membership(data, refs):
    q, c, r, z = refs
    stats = Counter(n=len(data))
    unique = set()
    for a, b, d, *_ in data:
        stats["prompt"] += a in q
        stats["chosen"] += (a, b) in c
        stats["rejected"] += (a, d) in r
        stats["same"] += (a, b, d) in z
        stats["reverse"] += b != d and (a, d, b) in z
        if a in q:
            unique.add(a)
    stats["shared_prompts"] = len(unique)
    return dict(stats)


def align(r, bank):
    key, a, b, *_ = r
    if key not in bank:
        return "absent", None
    items = bank[key]
    if items is None:
        return "repeated_prompt", None
    if len(items) != 4:
        return "not_four", None
    if a == b:
        return "same_response", None
    aa = [v[0] for v in items]
    if a not in aa or b not in aa:
        return "unmatched_response", None
    if aa.count(a) != 1 or aa.count(b) != 1:
        return "repeated_member", None
    marker = "strict" if len(set(aa)) == 4 else "repeated_unselected"
    return marker, (aa.index(a), aa.index(b), items)


def view(rows, bank):
    states = Counter()
    hits = []
    for row in rows:
        k, x = align(row, bank)
        states[k] += 1
        if x is not None:
            hits.append((row[0], *row[3:5], k == "strict", *x))
    assert sum(states.values()) == len(rows)
    return states, hits


def tv(x, y):
    return float(np.abs(x - y).sum() / 2)


def take(mat, ix):
    return mat[np.arange(len(ix)), ix]


def histogram(obs, weight, n=4):
    total = np.bincount(obs.ravel(), weights=weight.ravel(), minlength=n)
    return total


def choices(mat, probs, slot, keys, weight):
    """Characterize a matched draw with no random sampling."""
    models, lengths = mat
    assert probs.shape == models.shape and np.allclose(probs.sum(1), 1.0)
    pi = probs * weight[:, None]
    expected = histogram(models, pi, len(keys))
    observed = histogram(take(models, slot), weight, len(keys))
    v = histogram(slot, weight)
    w = pi.sum(0)
    assert math.isclose(expected.sum(), 1.0, abs_tol=1e-9) and math.isclose(v.sum(), 1.0, abs_tol=1e-9)
    return dict(
        generator_tv=tv(observed, expected),
        slot_tv=tv(v, w),
        observed=observed.tolist(),
        expected=expected.tolist(),
        observed_slots=v.tolist(),
        expected_slots=w.tolist(),
        actual_length=float(weight @ take(lengths, slot)),
        reference_length=float((pi * lengths).sum()),
        alternatives=float(weight @ ((probs > 0).sum(1) > 1)),
        support=int(((probs > 0).sum(1) > 1).sum()),
    )


def granted(payload, metric, weight=None):
    # Each candidate is (text id, overall score, four-aspect mean, generator, characters).
    # Only observations with all four grades under the current rubric are retained.
    key, lo, hi, i, j, models, chars, global_grade, aspect, roster = payload
    grades = global_grade if metric == "overall" else aspect
    use = np.isfinite(grades).all(1)
    if not use.any():
        return dict(n=0)
    a, b, items, style, grade, given_x, given_y, q = [
        x[use] for x in (i, j, models, chars, grades, lo, hi, key)
    ]
    n = len(q)
    if weight == "prompt":
        counts = np.bincount(q)
        wt = 1 / counts[q]
    else:
        wt = np.ones(n)
    wt = wt / wt.sum()
    notpos = a[:, None] != np.arange(4)
    x, y = take(grade, a), take(grade, b)
    top = grade.max(1)
    winner = grade == top[:, None]
    ties = (x == top) & (winner.sum(1) > 1)
    invited = (grade == y[:, None]) & notpos
    assert take(invited, b).all()
    fired = (x == top) & (a == grade.argmax(1))
    last = (x == top) & (a == 3 - grade[:, ::-1].argmax(1))
    provided = np.isfinite(given_x) & np.isfinite(given_y)
    valid = (
        provided
        & (np.isclose(given_x, x, atol=1e-5, rtol=0))
        & (np.isclose(given_y, y, atol=1e-5, rtol=0))
    )
    restart = np.where(a == 0, 2, 0)
    assert np.all(a != b)

    def freq(z):
        return dict(count=int(z.sum()), share=float(wt @ z))

    contrasts = dict(
        has_reported=freq(provided),
        grades_agree=freq(valid),
        strict=freq(x > y),
        tie=freq(x == y),
        inverted=freq(x < y),
        winner_max=freq(x == top),
        first=freq(fired),
        last=freq(last),
        tied_max=freq(ties),
        first_tied=freq(ties & fired),
        last_tied=freq(ties & last),
        pair_tied_first=freq((x == y) & (a < b)),
        restarted=freq(b == restart),
        first_and_restart=freq(fired & (b == restart)),
        lowest_negative=freq(y == grade.min(1)),
        other_equal_losers=freq((x > y) & (invited.sum(1) > 1)),
        loser_ties_with_winner=freq((x == y) & (x == top)),
    )
    assert sum(contrasts[k]["count"] for k in ("strict", "tie", "inverted")) == n
    z = (items, style)
    random = choices(z, notpos / 3, b, roster, wt)
    fixed = choices(z, invited / invited.sum(1, keepdims=True), b, roster, wt)
    positive_weight = wt * (x == top)
    if positive_weight.sum() > 0:
        win = choices(
            z, winner / winner.sum(1, keepdims=True), a, roster, positive_weight / positive_weight.sum()
        )
    else:
        win = None
    share = float(wt @ ties)
    return dict(
        n=n,
        unique=int(len(np.unique(q))),
        counts=contrasts,
        uniform=random,
        same_grade=fixed,
        winner=win,
        tie_earliest_null=float((wt * ties) @ (1 / winner.sum(1)) / share) if share else None,
        tie_earliest=float(wt @ (ties & fired) / share) if share else None,
        tied_negative_expected=float(wt @ (((grade == x[:, None]) & notpos).sum(1) / 3)),
    )


def inspect(data, bank):
    states, hits = view(data, bank)
    report = dict(states=dict(states), aligned=len(hits))
    if not hits:
        return report
    q, u, v, unique, i, j, quartets = zip(*hits, strict=True)
    raw_ids = {k: n for n, k in enumerate(dict.fromkeys(q))}
    model_ids = sorted({v[3] for r in quartets for v in r})
    roster = {k: n for n, k in enumerate(model_ids)}
    makers = np.asarray([[roster[a[3]] for a in r] for r in quartets])
    g, a, h = [np.array([[p[t] for p in r] for r in quartets], float) for t in (1, 2, 4)]
    arrays = (
        np.array([raw_ids[k] for k in q]),
        np.array(u, float),
        np.array(v, float),
        np.array(i),
        np.array(j),
        makers,
        h,
        g,
        a,
    )
    report["models"] = model_ids
    for key, mask in (("distinct", np.array(unique)), ("both_unique", np.ones(len(hits), bool))):
        x = [p[mask] for p in arrays] + [model_ids]
        section = {}
        if mask.any():
            for typ in ("overall", "aspects"):
                section[typ] = granted(x, typ)
                if section[typ]["n"] > section[typ].get("unique", 0):
                    section[typ + "_by_prompt"] = granted(x, typ, "prompt")
        report[key] = section
    return report


def audit(cache, banks):
    sources = {k: original(cache, k) for k in ORIGINAL}
    cross = {k: read(cache, k) for k in PUBLIC}
    indices = {k: released(v[0]) for k, v in cross.items()}
    single = {k: released(v[0]) for k, v in cross.items() if k.endswith("test")}
    scans = {}
    for k in banks:
        data, meta = cross[k] if k in cross else read(cache, k)
        unique = released(data)
        paircounts = Counter((q, a, b) for q, a, b, *_ in data)
        stats = dict(
            prompts=len(unique[0]),
            oriented=len(unique[3]),
            unchanged=sum(a == b for _, a, b, *_ in data),
            multi_prompt=sum(t > 1 for t in Counter(q for q, *_ in data).values()),
            repeated_triple=sum(t > 1 for t in paircounts.values()),
        )
        membership_all = {k1: membership(data, z) for k1, z in indices.items()}
        test_in = {k1: membership(cross[k1][0], unique) for k1 in single}
        # Both directions use exact membership. A member that occurs twice in the
        # conditioning set never earns a double hit.
        probes = {t: inspect(data, v[0]) for t, v in sources.items()}
        scans[k] = dict(input=meta, rows=stats, against=membership_all, test_in=test_in, origin=probes)
        rev = probes["revised-original"].get("distinct", {}).get("overall", {})
        print(
            k,
            stats["prompts"],
            test_in["revised-test"]["prompt"],
            rev.get("n", 0),
            rev.get("counts", {}).get("restarted", {}).get("count", "-"),
            flush=True,
        )
        del data, unique, paircounts
    return dict(
        releases=SIGNATURE,
        analysis=seal(__file__),
        inputs={k: v[1] for k, v in sources.items()},
        refs={k: v[1] for k, v in cross.items()},
        banks=scans,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "banks", nargs="*", help="Optional manifest keys. Defaults to every comparison collection."
    )
    p.add_argument("--check", action="store_true")
    cfg = p.parse_args()
    if not set(cfg.banks) <= set(PAIRS):
        raise ValueError("A pair collection is required")
    result = audit(cfg.cache, cfg.banks or PAIRS)
    serialized = json.dumps(
        result, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    if cfg.out.exists() or cfg.check:
        if result != json.loads(cfg.out.read_bytes()):
            raise ValueError("Report differs, retain both and check environment")
    else:
        cfg.out.parent.mkdir(parents=True, exist_ok=True)
        with cfg.out.open("x") as f:
            f.write(serialized + "\n")


if __name__ == "__main__":
    main()
