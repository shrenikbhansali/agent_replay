"""Pure replay of solve/check corroboration. See echo.md.

Panel inputs use existing historical priority order. A checker selects only
from the candidate bank. The direct solution is never added to its menu.
The caller must authenticate and seal Actions.receipt before grading test.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from rank2.veto_nq import logistic


SCHEMA = "rank2-echo-1"
MODULES = ("echo", "veto_nq", "helm_controls")
PAIRS = {"same": ((0, 0), (1, 1), (2, 2)),
         "cross": ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))}
RES = 10 ** 9


@dataclass(frozen=True)
class Panel:
    scores: object       # n, 3, k
    direct: object       # n, 3 raw strings
    answers: object      # n, k raw strings
    fallback: object     # n zero-based candidate positions
    groups: object       # n linked component IDs
    passages: object = None  # optional n strings for cheap lexical features
    related: object = None   # optional k bool, True removes that family in sensitivity


@dataclass(frozen=True)
class Gate:
    target: np.ndarray   # n, p slot numbers (k+j for direct)
    rank: np.ndarray     # n, p exact integer priorities for selective release


@dataclass(frozen=True)
class Actions:
    receipt: dict
    tags: tuple
    groups: np.ndarray
    weighting: str
    quota: float
    k: int
    labels: np.ndarray   # n, k+3 with 0 reserved for normalized empty
    support: np.ndarray
    votes: np.ndarray
    winner: np.ndarray
    reduced: object
    gates: dict
    full: dict


@dataclass
class _Bank:
    groups: np.ndarray
    k: int
    labels: np.ndarray
    support: np.ndarray
    votes: np.ndarray
    winner: np.ndarray
    reduced: object
    b: np.ndarray
    d: np.ndarray
    v_feat: np.ndarray
    d_feat: np.ndarray
    b_feat: np.ndarray
    score: np.ndarray
    margin: np.ndarray


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _pick(x, ids):
    return x[np.arange(len(x))[:, None], ids]


def _weights(groups, weighting):
    n = len(groups)
    if weighting == "item":
        return np.full(n, 1. / n)
    _check(weighting == "group", "weighting must be item or group")
    size = np.bincount(groups)
    return 1. / (len(size) * size[groups])


def _text_features(raw, norm, passage, vocabulary):
    pat = " " + norm + " "
    pos = passage.find(pat) if norm and passage else -1
    tokens = norm.split()
    hits, loc = 0, pos
    while loc >= 0:
        hits += 1
        loc = passage.find(pat, loc + 1)
    return [pos >= 0, not norm, math.log1p(len(raw.strip())), math.log1p(len(tokens)),
            any(t.isdigit() for t in norm), norm in ("yes", "no"), "\n" in raw,
            pos / len(passage) if pos >= 0 else 1.,
            math.log1p(hits),
            sum(t in vocabulary for t in tokens) / max(1, len(tokens))]


def _bank(p, normalize):
    _check(isinstance(p, Panel), "expected Panel")
    for value in vars(p).values():
        _check(not np.ma.isMaskedArray(value), "masked arrays are unsupported")
    x = np.asarray(p.scores)
    _check(x.ndim == 3 and x.shape[1] == 3 and x.dtype.kind in "iuf", "invalid score bank")
    x = x.astype(float)
    n, _, k = x.shape
    _check(n and k >= 2 and np.isfinite(x).all(), "incomplete bank")
    a, d = np.asarray(p.answers, object), np.asarray(p.direct, object)
    _check(a.shape == (n, k) and d.shape == (n, 3), "check answer and solution shapes")
    b = np.asarray(p.fallback)
    _check(b.shape == (n,) and b.dtype.kind in "iu" and ((0 <= b) & (b < k)).all(),
           "fallback must be candidate indices")
    b = b[:, None].astype(np.intp)
    groups = np.asarray(p.groups)
    _check(groups.shape == (n,) and all(isinstance(g, (int, np.integer, str, bytes))
                                       for g in groups), "invalid component IDs")
    _, component = np.unique(groups, return_inverse=True)
    passages = [""] * n if p.passages is None else p.passages
    _check(not isinstance(passages, (str, bytes)) and len(passages) == n
           and all(isinstance(z, str) for z in passages), "invalid passages")
    labels = np.empty((n, k + 3), dtype=np.int32)
    features = np.empty((n, k + 3, 10))
    votes = np.empty((n, k + 3), dtype=np.int32)
    for i, row in enumerate(np.column_stack([a, d])):
        s = " " + normalize(passages[i]) + " " if passages[i] else ""
        vocab = set(s.split())
        seen = {"": 0}
        for j, raw in enumerate(row):
            _check(isinstance(raw, str), "non-string answer")
            z = normalize(raw)
            _check(isinstance(z, str), "normalizer must return strings")
            if not z.strip():
                z = ""
            labels[i, j] = seen.setdefault(z, len(seen))
            features[i, j] = _text_features(raw, z, s, vocab)
        counts = np.bincount(labels[i, :k], minlength=k + 4)
        counts[0] = 0
        votes[i] = counts[labels[i]]
    support = features[:, :, 0].astype(bool)
    winner = x.argmax(2)
    reduced = None
    if p.related is not None:
        remove = np.asarray(p.related)
        _check(remove.shape == (k,) and remove.dtype == bool and (~remove).any(),
               "related must be a length-k bool vector leaving at least one system")
        kept = np.flatnonzero(~remove)
        reduced = kept[x[:, :, kept].argmax(2)]
    top = x.max(2)
    rivals = labels[:, None, :k] != _pick(labels, winner)[:, :, None]
    second = np.where(rivals, x, -np.inf).max(2)
    margin = np.where(np.isfinite(second), np.clip(top - second, 0., 20.), 0.)
    share = votes[:, :k] / k
    priority = np.broadcast_to(1. / (1. + np.arange(k)), (n, k))
    extra = np.stack([share, share * support[:, :k], votes[:, :k] > 1, priority], axis=-1)
    candidate = np.concatenate([features[:, :k], extra], axis=-1)
    identity = np.broadcast_to(np.eye(3), (n, 3, 3))
    vf = np.concatenate([_pick(candidate, winner), identity, np.stack(
        [np.clip(top, -15., 15.), np.tanh(top / 6.), margin, np.isfinite(second),
         margin * _pick(share, winner)], axis=-1)], axis=-1)
    df = np.concatenate([features[:, k:], identity], axis=-1)
    direct = np.tile(np.arange(k, k + 3), (n, 1))
    return _Bank(component, k, labels, support, votes, winner, reduced, b, direct,
                 vf, df, _pick(candidate, b), x, margin)


def _grade(y, shape):
    z = np.asarray(y)
    _check(not np.ma.isMaskedArray(y) and z.shape == shape and z.dtype.kind in "biuf"
           and np.isin(z, [0., 1.]).all(), "expected aligned binary EM")
    return z.astype(float)


def _em(k, n, direct_y, y):
    g = _grade(y, (n, k))
    if direct_y is None:
        return g
    return np.column_stack([g, _grade(direct_y, (n, 3))])


def _agree(labels, x, z):
    a = _pick(labels, x)
    return (a > 0) & (a == _pick(labels, z))


def _pair(bank, name):
    j, t = np.array(PAIRS[name]).T
    d, v = bank.d[:, j], bank.winner[:, t]
    a = _agree(bank.labels, d, v)
    freq = _pick(bank.votes, d)
    share = freq / bank.k
    z = bank.score[:, t, :]
    match = bank.labels[:, None, :bank.k] == _pick(bank.labels, d)[:, :, None]
    best = np.where(match, z, -np.inf).max(2)
    gap = np.where(freq > 0, np.clip(z.max(2) - best, 0., 20.), 0.)
    more = np.stack([a, share, freq > 0, gap, a * share, a * bank.margin[:, t]], axis=-1)
    x = np.concatenate([bank.v_feat[:, t], bank.d_feat[:, j], more], axis=-1)
    route = np.concatenate([x, np.broadcast_to(bank.b_feat, (*v.shape, bank.b_feat.shape[2])),
                            _agree(bank.labels, d, bank.b)[:, :, None]], axis=-1)
    return v, a, x, route


def _dd(bank):
    j, t = np.array(PAIRS["cross"]).T
    x, z = bank.d[:, j], bank.d[:, t]
    agree = _agree(bank.labels, x, z)
    features = np.concatenate([bank.d_feat[:, j], bank.d_feat[:, t], agree[:, :, None]], axis=-1)
    return x, z, agree, features


def _rank(x, target, w, test, other=None):
    if other is None:
        clf = logistic(x, target, w, ridge=4.)
    else:
        keep = target != other
        weight = np.broadcast_to(w[:, None] / target.shape[1], target.shape)
        clf = logistic(x[keep], target[keep], weight[keep], ridge=4.)
    return np.rint(clf(test) * RES).astype(np.int64)


def _train(a, b, y, w):
    gates, full = {}, {"v": b.winner, "b": b.b}
    for name, ix, ox, x, xx in [("v", a.winner, b.winner, a.v_feat, b.v_feat),
                                 ("b", a.b, b.b, a.b_feat, b.b_feat)]:
        gates[name] = Gate(ox, _rank(x, _pick(y, ix), w, xx))
    gates["db"] = Gate(np.broadcast_to(b.b, b.d.shape), _agree(b.labels, b.d, b.b))
    for name in PAIRS:
        h, match, x, route = _pair(a, name)
        v, agree, xx, route_test = _pair(b, name)
        target = _pick(y, h)
        gates[name] = Gate(v, agree)
        gates["fit_" + name] = Gate(v, _rank(x, target, w, xx))
        vc = gates["v"].rank[:, np.asarray(PAIRS[name])[:, 1]]
        gates["first_" + name] = Gate(v, (RES + 1) * agree + vc)
        full[name] = np.where(agree, v, b.b)
        # Learn how to resolve a disagreement between the direct and
        # verifier outputs. Preserve every nonempty agreement by construction.
        outside = np.where(match, target, _pick(y, a.b))
        prefer = _rank(route, target, w, route_test, outside) > RES // 2
        full["fit_" + name] = np.where(agree | prefer, v, b.b)
    if y.shape[1] > a.k:
        dx, dz, _, x = _dd(a)
        d, e, agree, xx = _dd(b)
        full["d"] = b.d
        gates["d"] = Gate(b.d, _rank(a.d_feat, _pick(y, a.d), w, b.d_feat))
        gates["dd"] = Gate(d, agree)
        gates["fit_dd"] = Gate(d, _rank(x, _pick(y, dx), w, xx))
        # Two solve calls, no candidate bank, no verifier inputs.
        full["fit_dd"] = np.where(_rank(x, _pick(y, dx), w, xx, _pick(y, dz)) > RES // 2,
                                  d, e)
        mu = w @ _pick(y, a.d)
        j, t = np.array(PAIRS["cross"]).T
        full["dd_history"] = b.d[:, np.where((mu[j] > mu[t] + 1.e-12) |
                              ((np.abs(mu[j] - mu[t]) <= 1.e-12) & (j < t)), j, t)]
    return gates, full


def _allocation(ranks, w, quota):
    """Release probabilities, with a common probability throughout the boundary tie."""
    out = np.empty(ranks.shape)
    for col, z in enumerate(ranks.astype(np.int64).T):
        ii = np.argsort(-z, kind="stable")
        cut = z[ii[np.searchsorted(w[ii].cumsum(), quota)]]
        served, tied = z > cut, z == cut
        out[:, col] = served + tied * np.clip((quota - w[served].sum()) / w[tied].sum(), 0, 1)
    _check(np.allclose(w @ out, quota, atol=5.e-12, rtol=0), "allocation failed")
    return out


def _bound(mass, labels, w):
    """Pointwise extrema for arbitrarily graded slots, classes and single-reference EM."""
    pooled = np.zeros((len(w), labels.shape[1] + 1))
    np.add.at(pooled, (np.arange(len(w))[:, None], labels), mass)

    def bounds(x):
        return [float(w @ x.clip(max=0).sum(1)), float(w @ x.clip(min=0).sum(1))]
    return {"slot": bounds(mass), "class": bounds(pooled),
            "single": [float(w @ pooled.min(1)), float(w @ pooled.max(1))]}


def _caps(b, gates, full, w, quota):
    out = {}
    for mode, items in (("quota", gates), ("full", full)):
        for modifier in ("", "fit_", "first_"):
            if modifier + "same" not in items:
                continue
            mass = np.zeros(b.labels.shape)
            for assignment, sign in (("cross", 1.), ("same", -1.)):
                obj = items[modifier + assignment]
                ix, prob = ((obj.target, _allocation(obj.rank, w, quota)) if mode == "quota"
                            else (obj, 1.))
                np.add.at(mass, (np.arange(len(w))[:, None], ix), sign * prob / ix.shape[1])
            out[mode + "/" + modifier + "gain"] = _bound(mass, b.labels, w)
    return out


def _digest(a):
    """Bind all effective evaluation choices and inputs to values(), except outcomes."""
    h = hashlib.sha256()

    def header(data):
        h.update((json.dumps(data, sort_keys=True, allow_nan=False,
                             separators=(",", ":")) + "\n").encode())

    def add(name, x):
        header([name, x.shape])
        h.update(x.astype("<i8", copy=False).tobytes())

    header({k: v for k, v in a.receipt.items() if k != "actions"})
    header([a.tags, a.weighting, a.quota, a.k])
    for key in ("groups", "labels", "votes", "support", "winner", "reduced"):
        if getattr(a, key) is not None:
            add(key, getattr(a, key))
    for key, gate in sorted(a.gates.items()):
        add("target/" + key, gate.target)
        add("rank/" + key, gate.rank)
    for key, ix in sorted(a.full.items()):
        add("full/" + key, ix)
    return h.hexdigest()


def fit(train, test, train_direct_y, train_y, *, normalize, tags, weighting="item", quota=.25):
    """Fit using historical EM only. Seal the returned .receipt externally before grading.

    Caller supplies sorted candidates, fallback actions, score orientation,
    normalization, source authentication and real component IDs on both sides.
    Pass train_direct_y=None to omit policies that release a direct solution.
    """
    _check(not isinstance(tags, (str, bytes)) and callable(normalize), "invalid tags or normalizer")
    tags = tuple(tags)
    _check(len(tags) == len(set(tags)) == 3 and all(isinstance(t, str) and t and "/" not in t
                                                  for t in tags), "need three unique checkpoint tags")
    quota = float(quota)
    _check(0 < quota < 1, "quota must lie in (0,1)")
    a, b = _bank(train, normalize), _bank(test, normalize)
    _check(a.k == b.k and np.array_equal(train.related, test.related)
           and (train.passages is None) == (test.passages is None), "incompatible panels")
    _check(not set(train.groups).intersection(test.groups), "linked component crosses split")
    n = len(a.groups)
    y = _em(a.k, n, train_direct_y, train_y)
    w = _weights(b.groups, weighting)
    gates, full = _train(a, b, y, n * _weights(a.groups, weighting))
    receipt = {"schema": SCHEMA, "tags": list(tags), "weighting": weighting, "quota": quota,
               "k": a.k, "direct_grades": train_direct_y is not None,
               "passage_features": test.passages is not None,
               "related": None if test.related is None else np.asarray(test.related).tolist(),
               "history": {"items": n, "components": int(a.groups.max() + 1)},
               "assessment": {"items": len(w), "components": int(b.groups.max() + 1)},
               "caps": _caps(b, gates, full, w, quota), "cells": {}}
    for name, pairs in PAIRS.items():
        for (j, t), m in zip(pairs, w @ gates[name].rank):
            receipt["cells"][tags[j] + "/" + tags[t]] = {
                "role": name, "agreement": float(m), "fill": float(max(0., quota - m))}
    act = Actions(receipt, tags, b.groups, weighting, quota, b.k, b.labels, b.support,
                  b.votes, b.winner, b.reduced, gates, full)
    receipt["actions"] = _digest(act)
    return act


def _inputs(a, direct_y, y):
    _check(a.receipt.get("actions") == _digest(a), "actions altered after fitting")
    _check(direct_y is not None or "d" not in a.full, "direct EM required for these policies")
    return _em(a.k, len(a.groups), direct_y, y), _weights(a.groups, a.weighting)


def _mechanism(a, z, ix, prefix, out):
    """Diagnostic swaps condition on realized errors. A is indexed by solver, checker."""
    vd = _pick(a.labels, ix)
    dd = a.labels[:, a.k:]
    match = (dd[:, :, None] == vd[:, None, :]) & (dd[:, :, None] > 0)
    valid = _pick(z, ix).astype(bool)
    direct = z[:, a.k:].astype(bool) if z.shape[1] > a.k else None
    same_class = vd[:, :, None] == vd[:, None, :]
    retained = np.arange(a.k) if not prefix else np.flatnonzero(~np.array(a.receipt["related"]))
    counts = (vd[:, :, None] == a.labels[:, None, retained]).sum(2) * (vd > 0)
    strata = 2 * _pick(a.support, ix) + (counts > 1)
    diag = match.diagonal(axis1=1, axis2=2)
    for name in ("echo", "cofailure"):
        wrong = ~valid
        if name == "cofailure":
            if direct is None:
                continue
            wrong = wrong & ~direct
        for block in (False, True):
            eligible = wrong[:, :, None] & wrong[:, None, :]
            if block:
                eligible &= strata[:, :, None] == strata[:, None, :]
            # Empty permutation pools have diagonal contribution zero.
            expected = (match & eligible).sum(2) / np.maximum(eligible.sum(2), 1)
            contrast = ((diag & wrong) - expected).mean(1)
            opportunity = ((match & eligible).any(2) & (~same_class & eligible).any(2)).any(1)
            key = ("stratified" if name == "echo" else "cofailure_stratified") if block else name
            out[prefix + "mechanism/" + key] = contrast
            out[prefix + "mechanism/" + key + "_opportunity"] = opportunity.astype(float)
    for name, pairs in PAIRS.items():
        j, t = np.asarray(pairs).T
        agree, vy = match[:, j, t], valid[:, t]
        terms = {"agree": agree, "wrong": agree & ~vy, "correct": agree & vy,
                 "checker_error": ~vy}
        if direct is not None:
            dy = direct[:, j]
            terms.update({"cofail": ~dy & ~vy, "cofail_agree": ~dy & ~vy & agree,
                          "both_right": dy & vy, "direct_error": ~dy, "oracle": dy | vy,
                          "unequal_matched_grade": agree & (dy != vy),
                          "both_right_disagree": dy & vy & ~agree})
        for term, x in terms.items():
            out[prefix + "natural/" + name + "/" + term] = x.mean(1)
    for term in terms:
        if term in {"checker_error", "direct_error"}:
            continue
        base = prefix + "natural/"
        out[base + term + "_excess"] = out[base + "same/" + term] - out[base + "cross/" + term]


def _fixed(a, z):
    out = {"full/" + name: _pick(z, ix).mean(1) for name, ix in a.full.items()}
    # Check the assumptions needed to apply each restricted EM envelope.
    # Only candidate slots can contribute to the contrasts whose caps are reported.
    rows = np.arange(len(z))[:, None]
    labels = a.labels[:, :a.k]
    positives = np.zeros((len(z), a.k + 1), dtype=bool)
    negatives = np.zeros_like(positives)
    np.logical_or.at(positives, (rows, labels), z[:, :a.k] > 0.)
    np.logical_or.at(negatives, (rows, labels), z[:, :a.k] == 0.)
    out["diagnostic/class_conflict"] = (positives & negatives).any(1).astype(float)
    out["diagnostic/multiple_positive_classes"] = (positives.sum(1) > 1).astype(float)
    out["diagnostic/v_empty"] = (_pick(a.labels, a.winner) == 0).mean(1)
    out["diagnostic/d_empty"] = (a.labels[:, a.k:] == 0).mean(1)
    out["diagnostic/d_absent_from_slate"] = (a.votes[:, a.k:] == 0).mean(1)
    for name in PAIRS:
        gate = a.gates[name]
        b, v = _pick(z, a.full["b"]), _pick(z, gate.target)
        change = _pick(a.labels, gate.target) != _pick(a.labels, a.full["b"])
        out["full/" + name + "/repair"] = (gate.rank & (v > b)).mean(1)
        out["full/" + name + "/damage"] = (gate.rank & (v < b)).mean(1)
        out["full/" + name + "/change"] = (gate.rank & change).mean(1)
    _mechanism(a, z, a.winner, "", out)
    if a.reduced is not None:
        _mechanism(a, z, a.reduced, "reduced/", out)
    return out


def _contrasts(out, quota):
    for mode in ("quota/", "full/"):
        for mod in ("", "fit_", "first_"):
            if mode + mod + "cross" not in out:
                continue
            gain = out[mode + mod + "cross"] - out[mode + mod + "same"]
            out[mode + mod + "gain"] = gain
            if mode == "quota/":
                out[mode + mod + "precision_gain"] = gain / quota
            for ref in ("v", "b", "d", "db", "dd", "fit_dd", "dd_history"):
                if mode + ref in out:
                    out[mode + mod + "cross_minus_" + ref] = out[mode + mod + "cross"] - out[mode + ref]
    for mod in ("", "fit_", "first_"):
        for side in PAIRS:
            key = "quota/" + mod + side
            out[key + "/precision"] = out[key] / quota
    return out


def values(actions, direct_y, y):
    """Return per-question estimates. Aggregate with the registered weights.

    The precision keys divide releases by the *batch* quota. Use analyze()
    to propagate uncertainty in cutoffs and agreement rates.
    """
    a = actions
    z, w = _inputs(a, direct_y, y)
    out = _fixed(a, z)
    for key, g in a.gates.items():
        serve = _allocation(g.rank, w, a.quota)
        out["quota/" + key] = (serve * _pick(z, g.target)).mean(1)
    return _contrasts(out, a.quota)


def _order_plan(rank, grade):
    """Precompute rank order and all tie-block endpoints, including singleton blocks."""
    order = np.argsort(-rank.astype(np.int64), kind="stable")
    r = rank[order]
    edges = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1, len(r)]
    size = np.diff(edges)
    return order, grade[order], np.repeat(edges[:-1], size), np.repeat(edges[1:], size)


def _rescore(plan, weights, quota):
    """Recompute quota exactly under many resamplings. Entire ties split uniformly."""
    order, y, begin, end = plan
    z = weights[:, order]
    n = len(z)
    cum = np.zeros((n, len(y) + 1))
    np.cumsum(z, axis=1, out=cum[:, 1:])
    cut = np.argmax(cum[:, 1:] >= quota, 1)
    row = np.arange(n)
    lo, hi = begin[cut], end[cut]
    left, right = cum[row, lo], cum[row, hi]
    _check((right > left).all(), "empty quota boundary")
    keep = np.clip((quota - left) / (right - left), 0., 1.)
    np.cumsum(z * y, axis=1, out=cum[:, 1:])
    return cum[row, lo] + keep * (cum[row, hi] - cum[row, lo])


def _plans(a, z):
    """Represent natural cells by sufficient statistics and remaining gates by ordered ties."""
    fixed = _fixed(a, z)
    plans = {}
    for name, gate in a.gates.items():
        y = _pick(z, gate.target)
        if name not in PAIRS:
            plans[name] = [_order_plan(r, g) for r, g in zip(gate.rank.T, y.T)]
            continue
        for col, (j, t) in enumerate(PAIRS[name]):
            key = "cell/" + a.tags[j] + "/" + a.tags[t] + "/"
            m, g = gate.rank[:, col], y[:, col]
            fixed[key + "agreement"] = m
            fixed[key + "correct"] = m * g
            fixed[key + "wrong"] = m * (1. - g)
            fixed[key + "v"] = g
            if z.shape[1] > a.k:
                d = z[:, a.k + j]
                fixed[key + "d"] = d
                fixed[key + "cofail"] = (1. - g) * (1. - d)
                fixed[key + "cofail_agree"] = m * fixed[key + "cofail"]
    return tuple(fixed), np.column_stack(list(fixed.values())), plans


def _batch(a, plans, weights):
    keys, rows, orders = plans
    out = dict(zip(keys, (weights @ rows).T))
    quota = a.quota
    for name, cells in orders.items():
        q = [_rescore(plan, weights, quota) for plan in cells]
        out["quota/" + name] = np.mean(q, axis=0)
    cycles, short = {1: [], 2: []}, []
    for name, pairs in PAIRS.items():
        q = []
        for j, t in pairs:
            key = "cell/" + a.tags[j] + "/" + a.tags[t] + "/"
            m, g = out[key + "agreement"], out[key + "correct"]
            # Either thin confirmations or accept all and thin remaining requests.
            h = np.where(m >= quota, quota * g / np.maximum(m, quota),
                         g + (quota - m) * (out[key + "v"] - g) / np.maximum(1. - m, 1. - quota))
            q.append(h)
            out[key + "served_correct"] = h
            short.append(m < quota - 1.e-12)
            if j != t:
                cycles[(t - j) % 3].append(h)
        out["quota/" + name] = np.mean(q, axis=0)
    for k, q in cycles.items():
        out[f"quota/cycle{k}_gain"] = np.mean(q, axis=0) - out["quota/same"]
    out["quota/any_shortfall"] = np.any(short, axis=0).astype(float)
    return _contrasts(out, quota)


def _draws(groups, w, rng, method, batch):
    count = groups.max() + 1
    if method == "multinomial":
        z = rng.multinomial(count, np.full(count, 1. / count), size=batch)
    else:
        _check(method == "exponential", "unknown bootstrap")
        z = rng.exponential(size=(batch, count))
    raw = z[:, groups] * w
    return raw / raw.sum(1, keepdims=True)


def _ratios(out):
    def ratio(x, y):
        return np.divide(x, y, where=y > 0., out=np.full(x.shape, np.nan))

    for name in list(out):
        if name.startswith("cell/") and name.endswith("/agreement"):
            s = name[:-len("agreement")]
            out[s + "precision"] = ratio(out[s + "correct"], out[name])
            if s + "cofail" in out:
                out[s + "match_given_cofail"] = ratio(out[s + "cofail_agree"], out[s + "cofail"])
    for prefix in ("", "reduced/"):
        stem = prefix + "natural/"
        if stem + "same/agree" not in out:
            continue
        for key, x, y in [("precision", "correct", "agree"),
                          ("match_given_cofail", "cofail_agree", "cofail"),
                          ("match_given_v_error", "wrong", "checker_error")]:
            if stem + "same/" + x not in out:
                continue
            for name in PAIRS:
                s = stem + name + "/"
                out[s + key] = ratio(out[s + x], out[s + y])
            out[stem + key + "_excess"] = out[stem + "same/" + key] - out[stem + "cross/" + key]


def _influence(a, z, w):
    """Raw G influence. At exactly the quota the functional can have a kink."""
    phi = np.zeros(len(w))
    kink = False
    for name, sign in (("same", -1.), ("cross", 1.)):
        gate = a.gates[name]
        y = _pick(z, gate.target)
        for m, g in zip(gate.rank.T, y.T):
            p = w @ m
            kink |= abs(p - a.quota) < 1.e-12
            if p >= a.quota:
                loc = (a.quota / p) * m * (g - (w @ (m * g)) / p)
            else:
                r = ~m
                loc = g - w @ g - (1. - a.quota) / (1. - p) * r * (g - (w @ (r * g)) / (1. - p))
            phi += sign / y.shape[1] * loc
    return phi, bool(kink)


def _cluster(a, z, w, point, plans):
    from scipy.stats import t
    count = int(a.groups.max() + 1)
    df = count - 1
    cutoff = float(t.ppf(.975, df))
    simultaneous = float(t.ppf(1. - .025 / 9, df))

    def se(phi):
        u = np.bincount(a.groups, weights=w * phi)
        return math.sqrt(count * (u @ u) / df)

    bounds = {}
    for name, pairs in PAIRS.items():
        for c, (j, k) in enumerate(pairs):
            m = a.gates[name].rank[:, c]
            p = float(w @ m)
            bounds[a.tags[j] + "/" + a.tags[k]] = p - simultaneous * se(m - p)
    raw, kink = _influence(a, z, w)
    result = {"df": df, "simultaneous_lower": bounds,
              "slack": bool(min(bounds.values()) > a.quota + 1.e-12), "kink": kink}
    keys, rows, _ = plans
    for key in ("quota/gain", "mechanism/echo", "mechanism/cofailure", "full/gain"):
        if key not in point:
            continue
        est = float(point[key][0])
        if key == "quota/gain" and kink:
            result[key] = None
            continue
        if key == "quota/gain":
            phi = raw
        elif key == "full/gain":
            phi = rows[:, keys.index("full/cross")] - rows[:, keys.index("full/same")] - est
        else:
            phi = rows[:, keys.index(key)] - est
        s = se(phi)
        result[key] = {"se": s, "lower": est - cutoff * s, "upper": est + cutoff * s,
                       "p_greater": float(t.sf(est / s, df)) if s > 1.e-14 else None}
    return result


def analyze(actions, direct_y, y, *, draws=16384, seed=2026123243, bootstrap=None):
    """Return JSON aggregate estimates with linked paired uncertainty.

    No historical refits. Raw rates, uniform fill, ranking thresholds and
    all boundary tie probabilities are recomputed within every draw.
    """
    a = actions
    z, w = _inputs(a, direct_y, y)
    _check(isinstance(draws, int) and draws > 0 and a.groups.max() > 0,
           "positive draws and two or more assessment components required")
    if bootstrap is None:
        bootstrap = "multinomial" if a.weighting == "item" else "exponential"
    plans = _plans(a, z)
    point = _batch(a, plans, w[None, :])
    _ratios(point)
    rng = np.random.default_rng(seed)
    reps = {key: np.empty(draws) for key in point}
    batch = 32
    for pos in range(0, draws, batch):
        size = min(batch, draws - pos)
        weights = _draws(a.groups, w, rng, bootstrap, size)
        rep = _batch(a, plans, weights)
        _ratios(rep)
        for key, x in rep.items():
            reps[key][pos:pos + size] = x
    metrics = {}
    for key, value in point.items():
        x = reps[key]
        good = np.isfinite(x)
        # No conditioning on a nonempty denominator when any draw is undefined.
        p = float(value[0]) if np.isfinite(value[0]) else None
        lo, hi = np.quantile(x, [.025, .975]).tolist() if p is not None and good.all() else (None, None)
        metrics[key] = {"point": p, "lower": lo, "upper": hi}
        if not good.all():
            metrics[key]["undefined_draws"] = int((~good).sum())
    return {"actions": a.receipt["actions"], "draws": draws, "seed": int(seed),
            "bootstrap": bootstrap, "quota": a.quota,
            "shortfall_draws": int(reps["quota/any_shortfall"].sum()),
            "cluster": _cluster(a, z, w, point, plans), "metrics": metrics}
