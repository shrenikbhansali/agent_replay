"""Pure HotpotQA history training and held-out slot choices.

receipt, actions = fit(train, test, historical_em, tags)
rows = values(actions, held_out_grade)

The caller authenticates all inputs, seals the receipt and replays it before
opening any held-out grades. No loader, model calls or file access here.
Arrays retain ORIGINAL roster order. See hotpot_calibrate.md.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from rank2 import veto_nq as v
from rank2.hotpot_grade import normalize


SCHEMA = "hotpot-calibrate-1"
MODULES = ("hotpot_calibrate", "hotpot_grade", "veto_nq", "helm_controls")
MODES = ("c", "o")
ARMS = ("q", "r", "e")
WIDTHS = (4, 8)
CHEAP = ("H", "plurality", "containment", "supported_plurality", "weighted_vote", "learned")
RIDGE = 4.
FOLDS = 5


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _numeric(x, n, field):
    z = np.asarray(x)
    _check(not np.ma.isMaskedArray(x) and z.shape == (n, 8, 2) and z.dtype.kind in "biuf",
           f"invalid {field} array")
    z = z.astype(np.float64, copy=False)
    _check(np.isfinite(z).all(), f"nonfinite {field}")
    return z


def _validate(d, tags, seq):
    _check(isinstance(d, Mapping) and {"answers", "groups", "scores", "order", "passages"} <= d.keys(),
           "incomplete panel")
    order = np.asarray(d["order"])
    _check(not np.ma.isMaskedArray(d["order"]) and order.dtype.kind in "iu"
           and np.array_equal(order, seq), "expected common stable history EM priority")
    groups = np.asarray(d["groups"])
    _check(not np.ma.isMaskedArray(d["groups"]) and groups.ndim == 1 and len(groups)
           and all(isinstance(g, (str, int, np.integer, bytes)) for g in groups),
           "expected one component ID per question")
    n = len(groups)
    answers = np.asarray(d["answers"], dtype=object)
    _check(not np.ma.isMaskedArray(d["answers"]) and answers.shape == (n, 8, 2)
           and all(isinstance(t, str) for t in answers.flat), "invalid response table")
    passages = d["passages"]
    _check(not isinstance(passages, (str, bytes)) and len(passages) == n
           and all(isinstance(t, str) for t in passages), "expected a joined R string per question")
    keys = tuple((a, t) for a in ARMS for t in tags)
    _check(isinstance(d["scores"], Mapping) and set(d["scores"]) == set(keys),
           "missing or unrecognized judge score keys")
    scores = {key: _numeric(d["scores"][key], n, "score") for key in keys}
    return groups, answers, passages, scores


def _priority(y):
    total = y.sum((0, 2), dtype=np.int64)
    return np.argsort(-total, kind="stable"), total/(2*len(y)), total


def _bank(panel, mode):
    """The 11 NQ slot features on Hotpot-normalized text. Always use R."""
    groups, answers, passages, scores = panel
    n = len(groups)
    labels = np.empty((n, 8), dtype=np.int32)
    raw = np.empty((n, 8, 11))
    for i, paragraph in enumerate(passages):
        p = " "+normalize(paragraph)+" "
        vocab = set(p.split())
        classes = {"": 0}
        for j, text in enumerate(answers[i, :, mode]):
            a = normalize(text)
            words = a.split()
            labels[i, j] = classes.setdefault(a, len(classes))
            target = " "+a+" "
            start = p.find(target) if a else -1
            pos, count = start, 0
            while pos >= 0:
                count += 1
                pos = p.find(target, pos+1)
            raw[i, j] = (start >= 0, bool(a), not text.strip(),
                         math.log1p(len(text.strip())), math.log1p(len(words)),
                         len(words) == 1, any(ch.isdigit() for ch in a),
                         math.log1p(count), start/len(p) if start >= 0 else 1.,
                         sum(t in vocab for t in words)/max(1, len(words)), math.log(len(p)))
    return v.Bank(groups, labels, raw[:, :, 0].astype(bool), raw,
                  {k: a[:, :, mode] for k, a in scores.items()})


def _rules(data, menu, totals, learned_score):
    """Independent controls. Include normalized-empty labels in plurality."""
    ids = data.labels[:, menu]
    support = data.support[:, menu]
    same = ids[:, :, None] == ids[:, None, :]
    count = same.sum(2)
    allowed = support | ~support.any(1, keepdims=True)
    return dict(H=np.full(len(ids), menu[0]),
                plurality=menu[count.argmax(1)],
                containment=menu[support.argmax(1)],
                supported_plurality=menu[np.where(allowed, count, -1).argmax(1)],
                weighted_vote=menu[(same*totals[menu]).sum(2).argmax(1)],
                learned=menu[learned_score.argmax(1)])


def _folds(groups):
    # Use the original NQ salt and group assignment, with fewer folds only
    # for a small synthetic fixture. Ranking training and scoring are by item.
    names = set(groups)
    count = min(FOLDS, len(names))
    def key(t):
        return hashlib.sha256(("rank2-forecast-0"+str(t)).encode()).hexdigest()
    _check(len({key(g) for g in names}) == len(names), "component key collision")
    mapping = {g: i % count for i, g in enumerate(sorted(names, key=key))}
    return np.asarray([mapping[g] for g in groups]), count


def _portfolio(train, y, mode, fold, count):
    """Choose a fixed cheap policy on eight, reused at four. No adaptive gate."""
    if count == 1:
        return dict(choice="learned", hits=None)
    hits = dict.fromkeys(CHEAP, 0)
    plain = v.Bank(train.groups, train.labels, train.support, train.lexical, {})
    for g in range(count):
        val = fold == g
        seq, mu, totals = _priority(y[~val])
        target = y[~val, :, mode][:, seq]
        data, held = plain.rows(~val), plain.rows(val)
        x = v.features(data, seq, mu)[0]
        xx = v.features(held, seq, mu)[0]
        clf = v.logistic(x, target, np.ones(len(data.groups)), ridge=RIDGE)
        choices = _rules(held, seq, totals, clf(xx))
        observed = y[val, :, mode]
        for key in CHEAP:
            hits[key] += int(v.take(observed, choices[key]).sum(dtype=np.int64))
    return dict(choice=max(CHEAP, key=hits.get), hits=hits)


def _predict(train, held, y, seq, mu, totals, tags, selected):
    """Separate training by generator setting, arm and judge. One example
    weight per question, split over the candidate slots by v.logistic.
    """
    w = np.ones(len(y))
    menus = {k: seq[:k] for k in WIDTHS}
    x = {k: v.features(train, menu, mu)[0] for k, menu in menus.items()}
    xx = {k: v.features(held, menu, mu)[0] for k, menu in menus.items()}
    _check(x[8].shape == (len(y), 8, 28), "cheap feature drift")
    def fit_width(k, key=None):
        raw = x[k] if key is None else v.richer(train, menus[k], x[k], key)
        _check(raw.shape[2] == (28 if key is None else 35), "feature count mismatch")
        return v.logistic(raw, y[:, menus[k]], w, ridge=RIDGE)

    cheap = fit_width(8)
    out = {}
    for k, menu in menus.items():
        pred = cheap(xx[k])
        d = _rules(held, menu, totals, pred)
        d["cheap"] = d[selected]
        d["refit/learned"] = (d["learned"] if k == 8 else
                              menu[fit_width(4)(xx[k]).argmax(1)])
        if k == 8:
            d["core/learned"] = menu[pred[:, :4].argmax(1)]
        out[k] = d

    for arm in ARMS:
        columns = {k: {} for k in WIDTHS}
        for tag in tags:
            key = (arm, tag)
            full = fit_width(8, key)
            for k, menu in menus.items():
                rich = v.richer(held, menu, xx[k], key)
                pred = full(rich)
                best = menu[pred.argmax(1)]
                chosen = {"max": menu[held.scores[key][:, menu].argmax(1)], "full": best}
                if k == 8:
                    chosen["core/full"] = menu[pred[:, :4].argmax(1)]
                    chosen["refit"] = best
                else:
                    chosen["refit"] = menu[fit_width(4, key)(rich).argmax(1)]
                for name, ids in chosen.items():
                    columns[k].setdefault(name, []).append(ids)
        for k in WIDTHS:
            for name, ids in columns[k].items():
                out[k][name+"/"+arm] = np.column_stack(ids)
    return out


@dataclass(frozen=True)
class Actions:
    """Private arrays of original roster IDs. Never export alongside the receipt."""
    order: np.ndarray
    tags: tuple
    picks: dict
    n: int
    sha256: str


def _digest(seq, tags, picks, n):
    """Bind names, width, arm, judge order and exact integer choices."""
    def encode(x):
        return json.dumps(x, separators=(",", ":"), ensure_ascii=True).encode("ascii")+b"\n"
    _check(seq.shape == (8,) and seq.dtype.kind in "iu" and
           np.array_equal(np.sort(seq), np.arange(8)), "invalid private order")
    h = hashlib.sha256(encode([SCHEMA, n, seq.tolist(), tags]))
    for name in MODES:
        for k in WIDTHS:
            for key, a in sorted(picks[name][k].items()):
                limit = 4 if key.startswith("core/") else k
                _check(a.shape in ((n,), (n, len(tags))) and a.dtype.kind in "iu"
                       and np.isin(a, seq[:limit]).all(), "action outside menu")
                h.update(encode([name, k, key, a.shape]))
                h.update(np.ascontiguousarray(a, dtype=np.uint8).tobytes())
    return h.hexdigest()


def fit(train, test, y, tags):
    """Return a JSON-ready receipt and private Actions. No assessment grades.

    Inputs are described in hotpot_calibrate.md. The supplied order on both
    sides must be the stable descending sort of pooled historical EM totals.
    """
    _check(not isinstance(tags, (str, bytes, set, frozenset)), "expected ordered judge tags")
    tags = tuple(tags)
    _check(len(tags) == 3 and all(isinstance(t, str) and t for t in tags)
           and len(set(tags)) == 3, "three distinct judge tags required")
    target = _numeric(y, len(train["groups"]), "historical EM")
    _check(np.isin(target, (0., 1.)).all(), "expected binary historical EM")
    seq, mu, totals = _priority(target)
    a, b = _validate(train, tags, seq), _validate(test, tags, seq)
    _check(not set(a[0]) & set(b[0]), "group overlap across history and assessment")
    fold, count = _folds(a[0])
    selection, picks = {}, {}
    for i, mode in enumerate(MODES):
        train_data, held = _bank(a, i), _bank(b, i)
        selection[mode] = _portfolio(train_data, target, i, fold, count)
        picks[mode] = _predict(train_data, held, target[:, :, i], seq, mu, totals, tags,
                               selection[mode]["choice"])
        for k in WIDTHS:
            for key, ids in picks[mode][k].items():
                picks[mode][k][key] = np.ascontiguousarray(ids, dtype=np.intp)
    n = len(b[0])
    sha = _digest(seq, tags, picks, n)
    receipt = dict(schema=SCHEMA, tags=list(tags), order=seq.tolist(), totals=totals.tolist(),
                   denominator=2*len(target), history_n=len(target), assessment_n=n,
                   history_groups=len(set(a[0])), assessment_groups=len(set(b[0])),
                   folds=count, ridge=RIDGE, cheap=selection, actions=sha,
                   history_sha256=hashlib.sha256(np.ascontiguousarray(target, dtype=np.uint8)
                                                 .tobytes()).hexdigest())
    return receipt, Actions(seq, tags, picks, n, sha)


def _payoff(y, picked):
    if picked.ndim == 1:
        return y[np.arange(len(y)), picked]
    return y[np.arange(len(y))[:, None], picked].mean(1)


def values(actions, y):
    """One flat mapping of assessment payoff vectors in grade units, EM or F1.

    Example keys are c/8/full/r, o/delta/full/e-full/r, c/release/full/r.
    Positive contrasts favor the first rule. The caller pairs and resamples
    the resulting aligned question rows by linked component.
    """
    _check(isinstance(actions, Actions), "expected private actions returned by fit")
    seq = actions.order
    _check(_digest(seq, actions.tags, actions.picks, actions.n) == actions.sha256,
           "changed action record")
    grade = _numeric(y, actions.n, "assessment grade")
    _check(grade.min() >= 0 and grade.max() <= 1, "assessment grade outside [0,1]")
    out = {}
    comparisons = [("full/r", "full/q"), ("full/e", "full/q"), ("full/e", "full/r")]
    for i, mode in enumerate(MODES):
        bank = actions.picks[mode]
        levels = {}
        for k in WIDTHS:
            row = {key: _payoff(grade[:, :, i], ids) for key, ids in bank[k].items()
                   if not key.startswith("core/")}
            row["oracle"] = grade[:, seq[:k], i].max(1)
            levels[k] = row
        levels["delta"] = {key: levels[8][key]-v4 for key, v4 in levels[4].items()}
        for width, row in levels.items():
            prefix = f"{mode}/{width}/"
            out.update({prefix+key: z for key, z in row.items()})
            for arm in ARMS:
                full = "full/"+arm
                for other in ("learned", "cheap", "max/"+arm, "H", "plurality", "containment"):
                    out[prefix+full+"-"+other] = row[full]-row[other]
                out[prefix+"refit/"+arm+"-refit/learned"] = row["refit/"+arm]-row["refit/learned"]
            for l, r in comparisons:
                out[prefix+l+"-"+r] = row[l]-row[r]
                rl, rr = "refit/"+l[-1], "refit/"+r[-1]
                out[prefix+rl+"-"+rr] = row[rl]-row[rr]
        # All eight slots can affect features. Restrict release to the original
        # four to separate incumbent reranking and entrant eligibility.
        for key in ("learned", "full/q", "full/r", "full/e"):
            middle = _payoff(grade[:, :, i], bank[8]["core/"+key])
            rel = out[mode+"/release/"+key] = levels[8][key]-middle
            rer = out[mode+"/rerank/"+key] = middle-levels[4][key]
            _check(np.max(abs(rel+rer-levels["delta"][key])) < 1.e-12, "inconsistent decomposition")
        for term in ("release", "rerank"):
            prefix = f"{mode}/{term}/"
            for l, r in comparisons:
                out[prefix+l+"-"+r] = out[prefix+l]-out[prefix+r]
    return out
