"""Pure HotpotQA cohort assignment. See hotpot_coord.md for law and proof.

One score bank has shape (n, 8, 2). Columns must already follow the same
historical priority in every generation mode, judge and assessment.
The final axis is cold first, retrieved second. No IO or random numbers.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
from itertools import permutations, product
import math

import numpy as np


# Lexicographic bit strings, one means a contextualized generator.
_BITS = tuple(z for z in product((0, 1), repeat=4) if sum(z) == 2)
MASKS = np.array(_BITS, dtype=np.int16)
PERMS = tuple(permutations(range(6)))
SAME = tuple(range(6))
COMPLEMENT = tuple(_BITS.index(tuple(1 - i for i in row)) for row in _BITS)
MASKS.setflags(write=False)
SCHEMA = "hotpot-coordination-1"


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _array(x, grades=False):
    a = np.asarray(x)
    _check(a.ndim == 3 and a.shape[1:] == (8, 2) and len(a) and
           a.dtype.kind in "biuf" and not np.ma.isMaskedArray(x),
           "expected a complete numeric (n,8,2) bank")
    a = a.astype(np.float64, copy=False)
    _check(np.isfinite(a).all(), "nonfinite entry")
    if grades:
        _check(((0 <= a) & (a <= 1)).all(), "grade outside [0,1]")
    return a


def _get(a, slots):
    """Row-aligned gather. Slot = twice historical index + generation mode."""
    flat = np.asarray(a).reshape(len(a), 16)
    return flat[np.arange(len(flat)).reshape((-1,) + (1,) * (slots.ndim - 1)), slots]


def _winners(x, masks=MASKS):
    n = len(x)
    cohorts = []
    for first in (0, 4):
        slots = 2 * (np.arange(4) + first) + masks
        best = x.reshape(n, 16)[:, slots].argmax(2)
        cohorts.append(slots[np.arange(len(slots)), best])
    inc, ent = cohorts
    # All incumbent model indices precede all entrants on exact ties.
    keep = _get(x, inc)[:, :, None] >= _get(x, ent)[:, None, :]
    return inc, ent, np.where(keep, inc[:, :, None], ent[:, None, :])


def _weight_integers(weights, n):
    vals = np.asarray(weights, dtype=object)
    _check(vals.shape == (n,) and not np.ma.isMaskedArray(weights), "wrong weight shape")
    ws = []
    for v in vals:
        if isinstance(v, Fraction):
            w = v
        elif isinstance(v, (int, np.integer)):
            w = Fraction(int(v))
        else:
            _check(isinstance(v, (float, np.floating)) and math.isfinite(v), "invalid weight")
            w = Fraction.from_float(float(v))
        _check(w >= 0, "negative weight")
        ws.append(w)
    d = math.lcm(*(w.denominator for w in ws))
    z = np.array([w.numerator * (d // w.denominator) for w in ws], dtype=object)
    _check(z.sum() > 0, "vanishing total weight")
    return z


def _grade_integers(y):
    if ((y == 0.) | (y == 1.)).all():
        return y.astype(np.int8), 1
    # All supplied binary64 denominators are powers of two.
    vals = [float(v).as_integer_ratio() for v in y.ravel()]
    d = max(k for _, k in vals)
    return np.array([a * (d // k) for a, k in vals], dtype=object).reshape(y.shape), d


def _solution(table, d, role, judges):
    """Exact optimization on a common integer denominator, preserving all ties."""
    _check(role in ("history", "hindsight") and type(judges) is int and judges > 0,
           "invalid optimization scope")
    _check(table.shape == (6, 6) and d > 0 and ((0 <= table) & (table <= d)).all(),
           "invalid utility table")
    vals = [sum(table[i, j] for i, j in enumerate(p)) for p in PERMS]
    max_v, min_v = max(vals), min(vals)
    pi, low = PERMS[vals.index(max_v)], PERMS[vals.index(min_v)]
    return dict(schema=SCHEMA, role=role, judges=judges, masks=MASKS.tolist(),
                pi=list(pi), pi_low=list(low), ties=vals.count(max_v), ties_low=vals.count(min_v),
                high=max_v / (6 * d), low=min_v / (6 * d), spread=(max_v - min_v) / (6 * d),
                uniform=table.sum() / (36 * d),
                gain=(6 * max_v - table.sum()) / (36 * d),
                F=[[v / d for v in row] for row in table],
                numerator=[[str(v) for v in row] for row in table], denominator=str(d))


def _optimize(banks, y, weights, role):
    y = _array(y, True)
    w = _weight_integers(weights, len(y))
    grades, d = _grade_integers(y)
    table = np.zeros((6, 6), dtype=object)
    judges = 0
    for raw in banks:
        x = _array(raw)
        _check(x.shape == y.shape, "unaligned candidate banks")
        winners = _winners(x)[2]
        # Python integer accumulation avoids underflow and tolerance-based ties.
        table += (_get(grades, winners) * w[:, None, None]).sum(0, dtype=object)
        judges += 1
    _check(judges > 0, "one or more score banks required")
    table = np.asarray([[int(v) for v in row] for row in table], dtype=object)
    return _solution(table, int(w.sum()) * d * judges, role, judges)


def fit(history_scores, history_y, weights):
    """Learn a single permutation from one judge's historical R scores and EM."""
    return _optimize([history_scores], history_y, weights, "history")


def fit_shared(score_banks, history_y, weights):
    """One common history permutation maximizing mean payoff across judges."""
    return _optimize(score_banks, history_y, weights, "history")


def global_fit(scores, y, weights):
    """Retrospective best and worst common permutation, one judge."""
    return _optimize([scores], y, weights, "hindsight")


def global_shared(score_banks, y, weights):
    """Retrospective best and worst permutation common across judges and items."""
    return _optimize(score_banks, y, weights, "hindsight")


def _validate(result, role):
    _check(isinstance(result, dict) and result.get("role") == role, "wrong assignment scope")
    try:
        tab = np.asarray([[int(v) for v in row] for row in result["numerator"]], dtype=object)
        exact = _solution(tab, int(result["denominator"]), role, result["judges"])
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("invalid assignment fit") from exc
    _check(result == exact and all(type(v) is int for k in ("pi", "pi_low") for v in result[k]),
           "inconsistent assignment fit")


def _law(pi):
    z = np.ones((6, 6), dtype=np.int16)
    if pi is not None:
        _check(tuple(sorted(pi)) == SAME, "expected a permutation")
        z[:] = 0
        z[np.arange(6), pi] = 6
    _check((z.sum(0) == 6).all() and (z.sum(1) == 6).all(), "invalid cohort marginals")
    return z


def _laws(result):
    _validate(result, "history")
    return dict(uniform=_law(None), history=_law(result["pi"]),
                history_low=_law(result["pi_low"]), same=_law(SAME), complement=_law(COMPLEMENT))


def _mass(winners, law):
    """Integer slot counts out of 36, reshaped to align with y."""
    mass = np.zeros((len(winners), 16), dtype=np.int16)
    np.add.at(mass, (np.arange(len(mass))[:, None], winners.reshape(len(mass), -1)),
              np.asarray(law).reshape(1, -1))
    _check((mass.sum(1) == 36).all(), "lost lottery mass")
    return mass.reshape(-1, 8, 2)


def policies(scores, fit_result):
    """Return (JSONable receipt, private arrays) without accepting any grades."""
    x = _array(scores)
    laws = _laws(fit_result)
    inc, ent, full = _winners(x)
    arrays = dict(inc_slots=inc, ent_slots=ent, slots=full,
                  incumbent=_mass(inc, np.full(6, 6)), entrant=_mass(ent, np.full(6, 6)))
    for name, law in laws.items():
        arrays[name] = _mass(full, law)
    arrays = {k: np.ascontiguousarray(z, dtype="<i2") for k, z in arrays.items()}
    receipt = dict(schema=SCHEMA, n=len(x), masks=MASKS.tolist(), denominator=36,
                   laws={k: z.tolist() for k, z in laws.items()},
                   scores=hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest(),
                   ties=int((_get(x, inc)[:, :, None] == _get(x, ent)[:, None, :]).sum()),
                   arrays={k: dict(shape=list(z.shape), sha=hashlib.sha256(z.tobytes()).hexdigest())
                           for k, z in arrays.items()})
    return receipt, arrays


def _prefix(inc, ent, x, y):
    slots = np.column_stack([inc, ent])
    # Last key is primary. Order copies last by cohort-mask ID for reproducibility.
    copy = np.broadcast_to(np.arange(12), slots.shape)
    order = np.lexsort((copy, slots // 2, -_get(x, slots)), axis=1)
    graded = np.take_along_axis(_get(y, slots), order, axis=1)
    left = np.column_stack([np.zeros(len(order), int), (order < 6).cumsum(1)])
    r = np.arange(13)
    return order, graded, np.maximum(left, r - left)


def _greedy(order, graded, h, high):
    """Optimize a suffix-capacity matroid, then actually construct the matching."""
    visits = np.argsort(-graded if high else graded, axis=1, kind="stable")
    n = len(order)
    chosen = np.zeros_like(order, dtype=bool)
    slack = 6 - h
    rows = np.arange(n)
    suffix = np.arange(13)
    for j in visits.T:
        affected = suffix <= j[:, None]
        accept = ~((slack == 0) & affected).any(1)
        chosen[rows, j] = accept
        slack -= affected & accept[:, None]
    _check((slack >= 0).all() and (chosen.sum(1) == 6).all(), "infeasible winner set")

    # Each loser consumes the first unused earlier winner of the other side.
    free = np.zeros_like(chosen)
    pi = np.full((n, 6), -1, dtype=np.int16)
    for t in range(12):
        loser_rows = rows[~chosen[:, t]]
        current = order[loser_rows, t]
        earlier = order[loser_rows]
        options = free[loser_rows] & ((earlier < 6) != (current[:, None] < 6))
        _check(options.any(1).all(), "prefix constraint violated")
        pos = options.argmax(1)
        win = order[loser_rows, pos]
        pi[loser_rows, np.minimum(current, win)] = np.maximum(current, win) - 6
        free[loser_rows, pos] = False
        free[:, t] = chosen[:, t]
    _check(not free.any() and (np.sort(pi, axis=1) == np.arange(6)).all(), "bad matching")
    return pi, chosen


def _sharp(x, y, winners):
    inc, ent, full = winners
    order, grades, h = _prefix(inc, ent, x, y)
    out = {}
    for key, flag in [("low", False), ("high", True)]:
        pi, chosen = _greedy(order, grades, h, flag)
        ids = np.take_along_axis(full, pi[:, :, None], axis=2)[:, :, 0]
        realized = _get(y, ids).sum(1)
        expected = np.take_along_axis(np.column_stack([inc, ent]), order, axis=1)[chosen]
        _check(np.array_equal(np.sort(ids, axis=1), np.sort(expected.reshape(-1, 6), axis=1)),
               "unattained sharp endpoint")
        out[key] = realized / 6.
        out["pi_" + key] = pi
    if ((grades == 0.) | (grades == 1.)).all():
        c = np.column_stack([np.zeros(len(x)), grades.cumsum(1)])
        lower = (h - (np.arange(13) - c)).max(1)
        upper = 6 - (h - c).max(1)
        _check(np.array_equal(lower / 6., out["low"]) and np.array_equal(upper / 6., out["high"]),
               "binary prefix identity failed")
    return out


def sharp(scores, y):
    """Exact per-question uniform-cohort bounds with attaining permutation witnesses.

    For nonbinary scores of correctness, including F1, use the same matroid
    optimization. Each question can choose a different law with hindsight.
    """
    x, y = _array(scores), _array(y, True)
    _check(x.shape == y.shape, "unaligned candidate banks")
    return _sharp(x, y, _winners(x))


def _expect(cells, law):
    return (cells * law).sum((1, 2)) / 36.


def assess(scores, y, fit_result, *, global_result=None):
    """Flat dict of per-question vectors. Use the identical fit for R, Q and F1.

    Passing global_result from global_fit or global_shared adds clearly
    retrospective per-question outcomes for the fixed common hindsight laws.
    """
    x, y = _array(scores), _array(y, True)
    _check(x.shape == y.shape, "unaligned candidate banks")
    laws = _laws(fit_result)
    if global_result is not None:
        _validate(global_result, "hindsight")
        laws.update(global_high=_law(global_result["pi"]), global_low=_law(global_result["pi_low"]))
    inc, ent, full = _winners(x)
    va, vb, value = (_get(y, a) for a in (inc, ent, full))
    oa, ob, _ = _winners(y)
    ca, cb = _get(y, oa), _get(y, ob)
    coverage = np.maximum(ca[:, :, None], cb[:, None, :])
    change = value - va[:, :, None]
    out = dict(incumbent=va.mean(1), entrant=vb.mean(1), incumbent_oracle=ca.mean(1),
               entrant_oracle=cb.mean(1))
    for name, law in laws.items():
        out[name] = _expect(value, law)
        out[name + "_gain"] = _expect(value, law - laws["uniform"])
        out[name + "_expansion"] = _expect(change, law)
        out[name + "_oracle"] = _expect(coverage, law)
        out[name + "_loss"] = _expect(coverage - value, law)
        out[name + "_opportunity"] = _expect(coverage - ca[:, :, None], law)
        out[name + "_switch"] = _expect(full >= 8, law)
        out[name + "_repair"] = _expect(np.maximum(change, 0.), law)
        out[name + "_damage"] = _expect(np.maximum(-change, 0.), law)
        _check(np.allclose(out[name + "_gain"], out[name + "_expansion"]
                           - out["uniform_expansion"], atol=1.e-15, rtol=0.),
               "marginal invariance failed")
    bound = _sharp(x, y, (inc, ent, full))
    out["item_high"], out["item_low"] = bound["high"], bound["low"]
    out["item_span"] = out["item_high"] - out["item_low"]
    out["item_headroom"] = out["item_high"] - out["uniform"]
    out["history_regret"] = out["item_high"] - out["history"]
    _check((out["item_span"] <= .5 + 1.e-15).all()
           and (out["item_headroom"] <= 1. / 3. + 1.e-15).all()
           and (out["uniform"] - out["item_low"] <= 1. / 3. + 1.e-15).all(),
           "uniform-assignment gain bound failed")
    if global_result is not None:
        out["global_span"] = out["global_high"] - out["global_low"]
    for name in laws:
        _check((out[name] >= out["item_low"] - 1.e-15).all()
               and (out[name] <= out["item_high"] + 1.e-15).all(), "law outside sharp interval")
    return out


def em_bounds(normalized_answers, coefficients):
    """Grade-free sharp EM range for signed slot coefficients on each question.

    Supply caller-normalized n-by-8-by-2 strings. Pool coefficients across
    judges *before* this call. Include the zero case for an unseen reference.
    """
    a = np.asarray(normalized_answers, dtype=object)
    c = _array(coefficients)
    _check(a.shape == c.shape, "unaligned normalized strings")
    out = np.zeros((len(c), 2))
    for i, (row, weights) in enumerate(zip(a.reshape(-1, 16), c.reshape(-1, 16))):
        by_class = {}
        for key, mass in zip(row, weights):
            _check(isinstance(key, str), "expected normalized strings")
            by_class.setdefault(key, []).append(mass)
        values = [0.] + [math.fsum(v) for v in by_class.values()]
        out[i] = min(values), max(values)
    return {"low": out[:, 0], "high": out[:, 1]}


def coin(scores, y):
    """Secondary whole-cohort fair coins, four contextualized calls in expectation."""
    x, y = _array(scores), _array(y, True)
    _check(x.shape == y.shape, "unaligned candidate banks")
    whole = np.repeat(np.arange(2)[:, None], 4, axis=1)
    inc, ent, full = _winners(x, whole)
    oa, ob, _ = _winners(y, whole)
    value = _get(y, full)
    ca, cb = _get(y, oa), _get(y, ob)
    cover = np.maximum(ca[:, :, None], cb[:, None, :])
    result = dict(incumbent=_get(y, inc).mean(1), entrant=_get(y, ent).mean(1))
    for cells, suffix in ((value, ""), (cover, "_oracle")):
        sync = (cells[:, 0, 0] + cells[:, 1, 1]) / 2.
        split = (cells[:, 0, 1] + cells[:, 1, 0]) / 2.
        result["synchronized" + suffix] = sync
        result["split" + suffix] = split
        result["gain" + suffix] = split - sync
    if ((y == 0.) | (y == 1.)).all():
        identity = (ca[:, 1] - ca[:, 0]) * (cb[:, 1] - cb[:, 0]) / 2.
        _check(np.array_equal(result["gain_oracle"], identity), "oracle swap identity failed")
    return result


def marginal_bounds(scores, y, *, two_each=False):
    """Secondary itemwise bounds imposing individual half-exposures only.

    Both variants require exactly four contextualized generations. two_each
    also enforces two per cohort. Neither requires a uniform cohort mask law.
    """
    x, y = _array(scores), _array(y, True)
    _check(x.shape == y.shape and type(two_each) is bool, "invalid marginal-bound request")
    masks = np.array([z for z in product((0, 1), repeat=8) if sum(z) == 4
                      and (not two_each or sum(z[:4]) == 2)])
    slots = masks + 2 * np.arange(8)
    best = x.reshape(len(x), 16)[:, slots].argmax(2)
    won = slots[np.arange(len(slots)), best]
    top = x.reshape(len(x), 16).argmax(1)
    backup = won != top[:, None]
    _check((backup.sum(1) == len(masks) // 2).all(), "marginal top probability failed")
    g = _get(y, won)
    fixed = _get(y, top)
    return dict(low=(fixed + np.where(backup, g, np.inf).min(1)) / 2.,
                high=(fixed + np.where(backup, g, -np.inf).max(1)) / 2.)
