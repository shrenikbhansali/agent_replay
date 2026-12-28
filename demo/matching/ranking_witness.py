"""Attainment tests for all six-judge rankings under exact calibration.

LP multipliers only guide the search. Check every returned assignment on
the two original score arrays, with a separate implementation of edits.
"""

import numpy as np
import champion
import check_champion
import fixed_scores
from ranking_bound import objectives


def select(b, rule, proof, target, seconds):
    order = proof["order"]
    ix, row, starts, r = fixed_scores.residual(b, "aggregate")
    d = -np.diff(b["p"][ix][:, order], axis=1)
    weight = objectives(len(order))[rule]
    base = weight * target + 1 - weight
    den = proof["denominator"]
    gap = proof["numerator"] - den * target
    assert gap >= 0 and target >= 1
    # If this option alone loses more dual value than all the allowable
    # slack, no calibrated test attaining the target can include it.
    value = d @ proof["gaps"] + r @ proof["controls"]
    regret = np.maximum.reduceat(value, starts)[row] - value
    # Restrict very slack cases first. This is just a fast path. Failure
    # of an integer solver or a restricted search never rules out a ranking.
    cuts = [gap] if gap <= 2 * den else [2 * den, gap]
    for cut in cuts:
        keep = np.flatnonzero(regret <= cut)
        rows = row[keep]
        first = np.flatnonzero(np.r_[True, np.diff(rows) != 0])
        assert len(first) == len(starts)
        sol, code = fixed_scores.feasible(rows, first, r[keep], d[keep], base, seconds)
        if sol is not None:
            return ix[keep[sol]] - b["start"], code
    return None, code


def inspect(rows, refs, b, indices, rule, order, target):
    assert sorted(order) == list(range(len(b["p"][0])))
    assert indices.dtype.kind in "iu" and indices.shape == (len(rows),)
    assert target >= 1
    baseline = sum(q[o] for q, o, e in rows)
    audit = check_champion.details(rows, indices, baseline.tolist(), b["den"])
    assert audit == champion.record(b, b["start"] + indices)
    new = sum(q[k] for (q, o, e), k in zip(refs, indices, strict=True))
    old = sum(q[o] for q, o, e in refs)
    assert np.array_equal(old, b["target"]) and np.array_equal(old, new)
    gaps = [
        audit["points"][j] - audit["points"][k] for j, k in zip(order[:-1], order[1:])
    ]
    assert min(gaps) >= 1 and rule in ("all", "lead")
    assert (min(gaps) if rule == "all" else gaps[0]) >= target
    return dict(order=order, gaps=gaps, **audit)


def count(items):
    out = dict(n=len(items))
    if items:
        for key in ("row_edits", "slot_edits"):
            v = [r[key] for r in items]
            out[key] = dict(low=min(v), high=max(v), median=float(np.median(v)))
        out["min_lead"] = min(r["gaps"][0] for r in items)
        out["min_other"] = min(min(r["gaps"][1:]) for r in items)
    return out
