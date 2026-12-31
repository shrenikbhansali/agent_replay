"""HotpotQA history-optimal assignment laws and sealed assessment, no IO.

All public inputs retain original roster order. See hotpot_law.md. The caller
authenticates the archive and forecast before supplying assessment grades.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import math

import numpy as np

from rank2 import hotpot_coord as co, hotpot_joint as joint
from rank2.hotpot_grade import normalize


SCHEMA = "hotpot-law-1"
MODULES = ("hotpot_law", "hotpot_joint", "hotpot_coord", "hotpot_grade")
FAMILIES = ("pair", "triple", "cohort")
ARMS = ("q", "r", "e")
LEVELS = ("high", "low", "product")
DIFFS = ("high-low", "high-product", "low-product")
METRICS = LEVELS + DIFFS
_CHECK = co._check


def _equations():
    # Variables are (incumbent, entrant) mask masses in row-major order.
    a = []
    for i in range(6):
        a.append([int(t // 6 == i) for t in range(36)])
    for j in range(5):  # last column marginal is redundant
        a.append([int(t % 6 == j) for t in range(36)])
    for p, q in joint.CLASSES:
        for r, s in joint.CLASSES:
            a.append([(int(i == p) - int(i == q)) * (int(j == r) - int(j == s))
                      for i in range(6) for j in range(6)])
    return tuple(map(tuple, a)), (F(1, 6),) * 11 + (F(0),) * 9


A, B = _equations()


def _pivot(t, i, j):
    """Gauss-Jordan on [A | I | b] using rational arithmetic."""
    t[i] = [x / t[i][j] for x in t[i]]
    for r, row in enumerate(t):
        if r != i and row[j]:
            t[r] = [x - row[j] * y for x, y in zip(row, t[i])]


@lru_cache(maxsize=1)
def _basis():
    # Start at fair same/complement. The twelve positive columns are
    # independent. Extend them to a basis in ascending variable order.
    t = [[F(x) for x in row] + [F(i == j) for j in range(20)] + [B[i]]
         for i, row in enumerate(A)]
    basis = []
    balanced = joint._triple((0, 1, 2)).ravel()
    for j in sorted(range(36), key=lambda j: (not balanced[j], j)):
        k = len(basis)
        i = next((i for i in range(k, 20) if t[i][j]), None)
        if i is None:
            continue
        t[i], t[k] = t[k], t[i]
        _pivot(t, k, j)
        basis.append(j)
        if len(basis) == 20:
            break
    _CHECK(len(basis) == 20 and all(t[i][-1] == F(int(balanced[j]), 36)
                                     for i, j in enumerate(basis)), "bad initial basis")
    return tuple(map(tuple, t)), tuple(basis)


def _integer(v):
    d = math.lcm(*(x.denominator for x in v))
    return [int(x * d) for x in v], d


def _verify_pair(table, sign, law, dual):
    """Verify a primal and a dual witness, independently of the pivot path."""
    _CHECK(sign in (-1, 1) and len(law) == 36 and len(dual) == 20, "bad witness shape")
    c = [sign * int(x) for x in np.asarray(table).flat]
    _CHECK(len(c) == 36 and min(law) >= 0, "bad primal")
    for row, b in zip(A, B):
        _CHECK(sum(k * x for k, x in zip(row, law)) == b, "primal feasibility")
    for column, cost in zip(zip(*A), c):
        _CHECK(sum(k * x for k, x in zip(column, dual)) >= cost, "dual feasibility")
    primal = sum(k * x for k, x in zip(c, law))
    _CHECK(primal == sum(b * x for b, x in zip(B, dual)), "nonzero LP gap")


def _pair(table, sign):
    """Solve max sign*<table,P> by exact Bland pivots and return its dual."""
    c = [sign * int(v) for v in np.asarray(table).flat]
    initial, base = _basis()
    t, base = list(map(list, initial)), list(base)
    steps = 0
    while True:
        # A basic column always has zero reduced cost.
        entering = next((j for j in range(36) if j not in base and
                         c[j] > sum(c[k] * t[i][j] for i, k in enumerate(base))), None)
        if entering is None:
            break
        _, _, leaving = min((row[-1] / row[entering], base[i], i)
                            for i, row in enumerate(t) if row[entering] > 0)
        _pivot(t, leaving, entering)
        base[leaving] = entering
        steps += 1
    primal = [F(0)] * 36
    for row, k in zip(t, base):
        primal[k] = row[-1]
    dual = [sum(c[k] * t[i][j] for i, k in enumerate(base)) for j in range(36, 56)]
    _verify_pair(table, sign, primal, dual)
    p, d = _integer(primal)
    u, v = _integer(dual)
    return np.asarray(p, dtype=np.int64).reshape(6, 6), d, dict(dual=u, denominator=v, pivots=steps)


def _solve(table, n, j):
    """All three legal sets optimize the same aggregate integer success table."""
    t = np.asarray(table, dtype=object)
    unit = n * j
    classic = co._solution(t, unit, "history", j)
    triple = joint._result(t, unit, j, n)
    pairs, certificates = {}, {}
    for name, sign in [("high", 1), ("low", -1)]:
        p, d, certificates[name] = _pair(t, sign)
        pairs[name] = p, d
    d = math.lcm(36, *(v[1] for v in pairs.values()))
    _CHECK(d * n * j < 1 << 56, "integer range exceeded")
    laws = {}
    for name, key in [("high", "pi"), ("low", "pi_low")]:
        pair, size = pairs[name]
        laws.setdefault("pair", {})[name] = pair * (d // size)
        laws.setdefault("triple", {})[name] = joint._triple(triple[key]).astype(np.int64) * (d // 36)
        laws.setdefault("cohort", {})[name] = co._law(classic[key]).astype(np.int64) * (d // 36)
    product = np.full((6, 6), d // 36, dtype=np.int64)
    values = {}
    for fam, rules in laws.items():
        rules["product"] = product
        for rule in rules.values():
            _CHECK((rule >= 0).all() and (rule.sum(0) == d // 6).all()
                   and (rule.sum(1) == d // 6).all(), "invalid cohort masses")
            if fam in ("pair", "triple"):
                _CHECK((co.MASKS.T @ rule @ co.MASKS == d // 4).all(), "cross-pair mismatch")
            if fam == "triple":
                _CHECK((rule @ co.MASKS == d // 12).all() and (rule.T @ co.MASKS == d // 12).all(),
                       "triple mismatch")
        val = {k: int((t * law).sum()) for k, law in rules.items()}
        values[fam] = _diffs(val)
    for side, sign in (("high", 1), ("low", -1)):
        _CHECK(sign * values["cohort"][side] >= sign * values["pair"][side] >=
               sign * values["triple"][side] >= sign * values["triple"]["product"],
               "inconsistent optimization hierarchy")
    meta = dict(table=np.asarray(t, dtype=np.int64).tolist(), law_denominator=d,
                objective_denominator=d * unit, objective=values, pair=certificates,
                permutations={k: {name: r[name] for name in ("pi", "pi_low", "ties", "ties_low")}
                              for k, r in [("cohort", classic), ("triple", triple)]})
    return laws, meta


def _diffs(values):
    return {**values, **{key: values[a] - values[b]
                         for key in DIFFS for a, b in [key.split("-")]}}


def _panel(side, seq, tags):
    _CHECK(isinstance(side, Mapping) and {"groups", "answers", "scores", "order"} <= side.keys(),
           "incomplete panel")
    groups = np.asarray(side["groups"])
    _CHECK(groups.ndim == 1 and len(groups) and not np.ma.isMaskedArray(side["groups"]),
           "invalid question groups")
    n = len(groups)
    _CHECK(np.asarray(side["order"]).dtype.kind in "iu" and np.array_equal(side["order"], seq),
           "different historical order")
    answers = np.asarray(side["answers"], dtype=object)
    _CHECK(answers.shape == (n, 8, 2) and not np.ma.isMaskedArray(side["answers"])
           and all(isinstance(v, str) for v in answers.flat), "invalid answer bank")
    scores = side["scores"]
    _CHECK(set(scores) == {(arm, tag) for arm in ARMS for tag in tags}, "unexpected score keys")
    for x in scores.values():
        _CHECK(co._array(x).shape == (n, 8, 2), "unaligned scores")
    return groups, answers[:, seq].reshape(n, 16), scores


def _labels(answers):
    labels = np.empty(answers.shape, dtype=np.uint8)
    for i, row in enumerate(answers):
        ids = {}
        for j, text in enumerate(row):
            labels[i, j] = ids.setdefault(normalize(text), len(ids))
    return labels


def _graded(y, order, labels):
    z = co._array(y, grades=True)
    _CHECK(len(z) == len(labels) and np.isin(z, [0., 1.]).all(), "unaligned EM")
    z = z[:, order].reshape(len(z), 16).astype(np.int64)
    # A single official reference accepts exactly one class or none.
    matched = labels[np.arange(len(z)), z.argmax(1)]
    _CHECK(np.array_equal(z, (labels == matched[:, None]) & z.any(1)[:, None]),
           "EM inconsistent with normalized classes")
    return z


def _slots(scores, arm, tags, seq):
    banks = [co._winners(co._array(scores[arm, tag])[:, seq]) for tag in tags]
    return tuple(np.stack(part).astype(np.uint8) for part in zip(*banks))


def _observed(slots, grades):
    return grades[np.arange(len(grades))[None, :, None, None], slots]


def _mass(slots, law):
    """Pooled signed integer mass of each original question's priority slots."""
    counts = np.zeros((slots.shape[1], 16), dtype=np.int64)
    np.add.at(counts, (np.arange(len(counts))[None, :, None, None], slots), law)
    return counts


def _cap(c, labels):
    _CHECK((c.sum(1) == 0).all(), "invalid signed mass")
    classes = np.zeros_like(c)
    np.add.at(classes, (np.arange(len(c))[:, None], labels), c)
    return dict(slot_tv=int(np.maximum(c, 0).sum()), class_tv=int(np.maximum(classes, 0).sum()),
                em_low=int(np.minimum(classes.min(1), 0).sum()),
                em_high=int(np.maximum(classes.max(1), 0).sum()))


def _caps(slots, laws, labels):
    out = {}
    for fam in FAMILIES:
        contrasts = _diffs(laws[fam])
        for key in DIFFS:
            mass = {a: _mass(slots[a], contrasts[key]) for a in ARMS}
            mass["r-q"] = mass["r"] - mass["q"]
            for arm, x in mass.items():
                out[f"{fam}/{arm}/{key}"] = _cap(x, labels)
    return out


@dataclass(frozen=True)
class Actions:
    receipt: dict
    order: np.ndarray
    tags: tuple
    labels: np.ndarray
    slots: dict
    inc: dict
    ent: dict
    laws: dict


def _digest(z):
    def encode(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")

    h = hashlib.sha256(encode({k: v for k, v in z.receipt.items() if k != "actions"}))
    h.update(encode([z.order.tolist(), list(z.tags)]))

    def add(key, values, dtype):
        h.update(encode([key, values.shape, dtype]))
        h.update(np.ascontiguousarray(values, dtype=dtype).tobytes())

    add("labels", z.labels, "u1")
    for k in ARMS:
        add(k + "/inc", z.inc[k], "u1")
        add(k + "/ent", z.ent[k], "u1")
        add(k + "/all", z.slots[k], "u1")
    for fam in FAMILIES:
        for name in LEVELS:
            add(fam + "/" + name, z.laws[fam][name], "<i8")
    return h.hexdigest()


def _validate(actions):
    _CHECK(isinstance(actions, Actions) and actions.receipt.get("actions") == _digest(actions),
           "changed assignment record")


def fit(train, test, y, tags, seq):
    """Return private Actions with a small JSONable receipt. Only history has y."""
    _CHECK(not isinstance(tags, (str, bytes, set, frozenset)), "ordered judge tags required")
    tags = tuple(tags)
    _CHECK(len(tags) == len(set(tags)) == 3 and all(isinstance(t, str) and t and "/" not in t
                                                  for t in tags), "expected three distinct judges")
    order = np.asarray(seq)
    _CHECK(not np.ma.isMaskedArray(seq) and order.dtype.kind in "iu" and
           np.array_equal(np.sort(order), np.arange(8)), "expected historical permutation")
    order = order.astype(np.intp, copy=True)
    train_groups, train_a, train_s = _panel(train, order, tags)
    test_groups, test_a, test_s = _panel(test, order, tags)
    _CHECK(not set(train_groups) & set(test_groups), "shared history and assessment component")
    grades = _graded(y, order, _labels(train_a))
    priority = np.argsort(-np.asarray(y, dtype=np.int64).sum((0, 2)), kind="stable")
    _CHECK(np.array_equal(order, priority), "wrong historical priority")
    hist = _slots(train_s, "r", tags, order)[2]
    table = _observed(hist, grades).sum((0, 1))
    laws, optimal = _solve(table, len(grades), len(tags))
    labels = _labels(test_a)
    inc, ent, slots = {}, {}, {}
    for arm in ARMS:
        inc[arm], ent[arm], slots[arm] = _slots(test_s, arm, tags, order)
    r = dict(schema=SCHEMA, tags=list(tags), order=order.tolist(), history_n=len(grades),
             assessment_n=len(labels), fit=optimal, masks=co.MASKS.tolist(),
             pair_laws={k: laws["pair"][k].tolist() for k in ("high", "low")},
             history_actions=joint._fingerprint(hist, "u1"),
             history_em=joint._fingerprint(grades, "u1"),
             caps_denominator=len(labels) * len(tags) * optimal["law_denominator"],
             caps=_caps(slots, laws, labels))
    z = Actions(r, order, tags, labels, slots, inc, ent, laws)
    r["actions"] = _digest(z)
    return z


def verify_certificate(receipt):
    """Check both pair optima against the published historical success table."""
    info = receipt["fit"]
    d = info["law_denominator"]
    table = info["table"]
    _CHECK(info["objective_denominator"] == d * receipt["history_n"] * len(receipt["tags"]),
           "objective denominator mismatch")
    for key, sign in [("high", 1), ("low", -1)]:
        z = info["pair"][key]
        p = [F(v, d) for row in receipt["pair_laws"][key] for v in row]
        u = [F(v, z["denominator"]) for v in z["dual"]]
        _verify_pair(table, sign, p, u)
        _CHECK(sum(x * int(c) for x, c in zip(p, np.asarray(table).flat)) * d ==
               info["objective"]["pair"][key], "wrong objective")
    return True


def _rows(actions, y):
    _validate(actions)
    return _graded(y, actions.order, actions.labels)


def _evaluate(table, lookup):
    # All grade tables have final axes (mask a, mask b). Output integer
    # utility numerators indexed by item, optionally by judge first.
    levels = {name: table.reshape(*table.shape[:-2], 36) @ law.ravel()
              for name, law in lookup.items()}
    return _diffs(levels)


def values(actions, y):
    """Flat per-item EM vectors in [0,1] units or signed differences.

    Key example pair/r/high-low, pair/r-q/high-product, pair/e/low/{judge}.
    coverage replaces the arm for the oracle under the fixed law.
    """
    grade = _rows(actions, y)
    n, j = len(grade), len(actions.tags)
    d = actions.receipt["fit"]["law_denominator"]
    oracle_slots = co._winners(grade.reshape(n, 8, 2))[2]
    coverage = co._get(grade, oracle_slots)
    tables = {k: _observed(actions.slots[k], grade) for k in ARMS}
    tables["r-q"] = tables["r"] - tables["q"]
    out = {}
    for fam, law in actions.laws.items():
        for metric, z in _evaluate(coverage, law).items():
            out[f"{fam}/coverage/{metric}"] = z / d
        for arm, table in tables.items():
            for metric, z in _evaluate(table, law).items():
                prefix = f"{fam}/{arm}/{metric}"
                avg = z.sum(0)
                out[prefix] = avg / (j * d)
                for tag, row in zip(actions.tags, z):
                    out[f"{prefix}/{tag}"] = row / d
                if metric in DIFFS:
                    cap = actions.receipt["caps"][prefix]
                    _CHECK(cap["em_low"] <= int(avg.sum()) <= cap["em_high"],
                           "EM outside pre-grade bounds")
    return out


def decomposition(actions, y):
    """Optional pooled repairs, damage, switching and coverage loss by law."""
    grades = _rows(actions, y)
    n, j = len(grades), len(actions.tags)
    d = actions.receipt["fit"]["law_denominator"]
    coverage = co._get(grades, co._winners(grades.reshape(n, 8, 2))[2])
    rows = {}
    for arm in ARMS:
        inc = grades[np.arange(n)[None, :, None], actions.inc[arm]]
        ent = grades[np.arange(n)[None, :, None], actions.ent[arm]]
        rows[arm + "/incumbent"] = inc.mean((0, 2))
        rows[arm + "/entrant"] = ent.mean((0, 2))
        actual = _observed(actions.slots[arm], grades)
        change = actual - inc[:, :, :, None]
        tables = dict(repair=np.maximum(change, 0), damage=np.maximum(-change, 0),
                      switch=actions.slots[arm] >= 8, loss=coverage[None, :] - actual)
        for fam, law in actions.laws.items():
            for name, table in tables.items():
                for metric, z in _evaluate(table.sum(0), law).items():
                    rows[f"{fam}/{arm}/{metric}/{name}"] = z / (j * d)
    return rows


def hindsight(actions, y):
    """Optional common-law post hoc optima on assessment, descriptive only.

    The r-q range allows optimization on the interaction table itself.
    Returns JSONable exact numerator records and decimal means.
    """
    grades = _rows(actions, y)
    n, j = len(grades), len(actions.tags)
    tables = {k: _observed(actions.slots[k], grades).sum((0, 1)) for k in ARMS}
    tables["r-q"] = tables["r"] - tables["q"]
    result = {}
    for arm, table in tables.items():
        # A positive affine transformation puts signed differences into
        # the [0,1] range required by the common utility optimizer.
        offset = n * j if arm == "r-q" else 0
        laws, info = _solve(table + offset, n * (1 + int(arm == "r-q")), j)
        den = n * j * info["law_denominator"]
        for fam, law in laws.items():
            num = {k: int(x) for k, x in _evaluate(table, law).items()}
            result[f"{fam}/{arm}"] = dict(denominator=den, numerator=num,
                                          **{k: x / den for k, x in num.items()})
    return result
