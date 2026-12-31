"""Triple-preserving HotpotQA assignment laws on the existing two-of-four masks.

All functions are pure. The caller handles data access, historical ordering,
identity and answer alignment, forecast locks and downstream inference.
See hotpot_joint.md for the information constraints and API.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from itertools import combinations, permutations
import json

import numpy as np

from rank2 import hotpot_coord as co


SCHEMA = "hotpot-joint-1"
CLASSES = ((0, 5), (1, 4), (2, 3))
PERMS = tuple(permutations(range(3)))
LABELS = tuple("p" + "".join(map(str, p)) for p in PERMS)
TRIPLES = ("history", "history_low", "balanced") + LABELS
CONTROLS = ("same", "complement")
TARGETS = TRIPLES + CONTROLS


def _banks(scores):
    co._check(not np.ma.isMaskedArray(scores), "masked judge inputs")
    x = tuple(co._array(bank) for bank in scores)
    co._check(len(x) > 0 and all(s.shape == x[0].shape for s in x), "unaligned judges")
    return x


def _fingerprint(z, dtype):
    return hashlib.sha256(np.ascontiguousarray(z, dtype=dtype).tobytes()).hexdigest()


def _digest(obj):
    payload = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _triple(pi):
    """Integer probability numerators over 36 cells, conditional orientation fair."""
    co._check(tuple(pi) in PERMS, "expected a permutation of three classes")
    z = np.zeros((6, 6), dtype=np.int32)
    for i, j in enumerate(pi):
        z[np.ix_(CLASSES[i], CLASSES[j])] = 3
    co._check((z.sum(0) == 6).all() and (z.sum(1) == 6).all(), "unbalanced cohorts")
    # Every opposite-cohort bit remains fair conditional on a complete mask.
    co._check((z @ co.MASKS == 3).all() and (z.T @ co.MASKS == 3).all(),
              "triple agreement failed")
    return z


def _fixed():
    co._check(all(co.COMPLEMENT[i] == j for i, j in CLASSES), "wrong mask ordering")
    laws = dict(uniform=co._law(None), same=co._law(co.SAME), complement=co._law(co.COMPLEMENT))
    laws.update({k: _triple(p) for k, p in zip(LABELS, PERMS)})
    laws["balanced"] = (laws["same"] + laws["complement"]) // 2
    co._check(np.array_equal(laws["balanced"], laws["p012"]), "incorrect balance control")
    return laws


def _result(table, d, judges, n):
    co._check(table.shape == (6, 6) and type(d) is int and d > 0 and type(n) is int and n > 0
              and type(judges) is int and judges > 0 and (table >= 0).all()
              and (table <= d).all(), "invalid fitted table")
    laws = _fixed()
    values = {k: int((table * law).sum()) for k, law in laws.items()}
    v = [values[k] for k in LABELS]
    hi, lo = max(v), min(v)
    uniform = values["uniform"]
    co._check(sum(v) == 6 * uniform and max(hi - uniform, uniform - lo) <= 3 * d
              and hi - lo <= 6 * d, "invalid triple objective")
    return dict(schema=SCHEMA, n=n, judges=judges, masks=co.MASKS.tolist(),
                classes=[list(z) for z in CLASSES],
                pi=list(PERMS[v.index(hi)]), pi_low=list(PERMS[v.index(lo)]),
                ties=v.count(hi), ties_low=v.count(lo), high=hi / (36 * d), low=lo / (36 * d),
                spread=(hi - lo) / (36 * d), gain=(hi - uniform) / (36 * d),
                uniform=uniform / (36 * d), values={k: s / (36 * d) for k, s in values.items()},
                objective_numerators={k: str(s) for k, s in values.items()},
                objective_denominator=str(36 * d),
                table_numerators=[[str(v) for v in row] for row in table],
                table_denominator=str(d))


def fit(history_scores, history_y, weights=None):
    """One common assignment maximizing weighted mean payoff across judges.

    A 4D (judges, questions, 8, 2) bank or list of 3D banks is required.
    Default question weights are all ones. Use R prompts and historical EM.
    """
    x = _banks(history_scores)
    y = co._array(history_y, True)
    co._check(x[0].shape == y.shape, "unaligned grades")
    w = co._weight_integers(np.ones(len(y), int) if weights is None else weights, len(y))
    grades, scale = co._grade_integers(y)
    table = np.zeros((6, 6), dtype=object)
    for s in x:
        z = co._get(grades, co._winners(s)[2])
        table += (w[:, None, None] * z).sum(0, dtype=object)
    tab = np.asarray([[int(v) for v in row] for row in table], dtype=object)
    return _result(tab, int(w.sum()) * len(x) * scale, len(x), len(y))


def _laws(f, judges):
    co._check(isinstance(f, dict) and f.get("judges") == judges, "wrong judge count")
    try:
        table = np.array([[int(z) for z in row] for row in f["table_numerators"]], dtype=object)
        expected = _result(table, int(f["table_denominator"]), judges, f["n"])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("invalid history fit") from exc
    co._check(_digest(f) == _digest(expected), "inconsistent history fit")
    return {**_fixed(), "history": _triple(f["pi"]), "history_low": _triple(f["pi_low"])}


def policies(scores, fit_result):
    """One condition's receipt and private actions, pooled over all judges.

    Each law's mass is integer-valued on (n,8,2) and totals 36*judges per
    item. The slot IDs in slots[j,i,a,b] are 2*system + generation mode.
    """
    x = _banks(scores)
    laws = _laws(fit_result, len(x))
    n = len(x[0])
    denom = 36 * len(x)
    actions = {k: np.zeros_like(x[0], dtype="<i4") for k in (*laws, "incumbent", "entrant")}
    slots = []
    ties = 0
    for s in x:
        inc, ent, full = co._winners(s)
        slots.append(full)
        ties += int((co._get(s, inc)[:, :, None] == co._get(s, ent)[:, None, :]).sum())
        for key, law in laws.items():
            actions[key] += co._mass(full, law)
        actions["incumbent"] += co._mass(inc, np.full(6, 6))
        actions["entrant"] += co._mass(ent, np.full(6, 6))
    co._check(all((v.sum((1, 2)) == denom).all() for v in actions.values()), "missing mass")
    co._check(np.array_equal(2 * actions["balanced"], actions["same"] + actions["complement"]),
              "balance identity failed")
    co._check(np.array_equal(sum(actions[k] for k in LABELS), 6 * actions["uniform"]),
              "assignment average failed")
    actions["slots"] = np.asarray(slots, dtype="<i4")
    receipt = dict(schema=SCHEMA, fit=_digest(fit_result), n=n, judges=len(x), tie_cells=ties,
                   denominator=denom, masks=co.MASKS.tolist(), classes=[list(z) for z in CLASSES],
                   law_denominator=36, laws={k: v.tolist() for k, v in laws.items()},
                   scores=[_fingerprint(s, "<f8") for s in x],
                   arrays={k: dict(shape=list(a.shape), sha=_fingerprint(a, "<i4"))
                           for k, a in actions.items()})
    return receipt, actions


def assess(scores, y, fit_result):
    """Per-question vectors. Never optimize an assessment-wide policy here."""
    rec, actions = policies(scores, fit_result)
    grades = co._array(y, True)
    co._check(grades.shape == actions["uniform"].shape, "unaligned grades")
    den = rec["denominator"]
    out = {k: (a * grades).sum((1, 2)) / den for k, a in actions.items() if k != "slots"}
    oa, ob, _ = co._winners(grades)
    coverage = np.maximum(co._get(grades, oa)[:, :, None], co._get(grades, ob)[:, None, :])
    for k, law in rec["laws"].items():
        out[k + "_oracle"] = co._expect(coverage, np.asarray(law))
        out[k + "_loss"] = out[k + "_oracle"] - out[k]
        out[k + "_expansion"] = ((actions[k] - actions["incumbent"]) * grades).sum((1, 2)) / den
        out[k + "_gain"] = ((actions[k] - actions["uniform"]) * grades).sum((1, 2)) / den
        out[k + "_oracle_gain"] = co._expect(coverage, np.asarray(law) - 1)
        co._check(np.allclose(out[k + "_gain"], out[k + "_expansion"] - out["uniform_expansion"],
                              rtol=0., atol=2.e-15), "different incumbent laws")
    # One law per item shared by all judges, clairvoyant in that item's grades.
    for suffix, gap, span in (("", 1 / 12, 1 / 6), ("_oracle", 1 / 18, 1 / 12)):
        values = np.stack([out[k + suffix] for k in LABELS])
        hi, lo = values.max(0), values.min(0)
        out["item_high" + suffix] = hi
        out["item_low" + suffix] = lo
        out["item_span" + suffix] = hi - lo
        base = out["uniform" + suffix]
        co._check((np.maximum(hi - base, base - lo) <= gap + 2.e-15).all()
                  and (hi - lo <= span + 2.e-15).all(), "triple bound failed")
    return out


def _classes(normalized_answers, n):
    if normalized_answers is None:
        return None
    a = np.asarray(normalized_answers, dtype=object)
    co._check(not np.ma.isMaskedArray(normalized_answers) and a.shape == (n, 8, 2),
              "unaligned normalized answers")
    labels = np.empty((n, 16), dtype="<i4")
    for i, row in enumerate(a.reshape(n, 16)):
        seen = {}
        for j, key in enumerate(row):
            co._check(isinstance(key, str), "expected normalized answer strings")
            labels[i, j] = seen.setdefault(key, len(seen))
    return labels


def _caps(coefficients, den, classes, w):
    c = np.asarray(coefficients)
    co._check(not np.ma.isMaskedArray(coefficients) and c.dtype.kind == "i" and
              c.shape == (len(w), 8, 2) and type(den) is int and den > 0, "invalid contrast")
    c = c.astype(np.int64, copy=False).reshape(len(w), 16)
    co._check((c > -(1 << 58)).all() and (c < 1 << 58).all(), "contrast too large")
    co._check((c.sum(1) == 0).all(), "contrast must have zero total mass per item")
    rows = dict(slot_tv=np.maximum(c, 0).sum(1))
    if classes is not None:
        by_class = np.zeros_like(c)
        np.add.at(by_class, (np.arange(len(w))[:, None], classes), c)
        rows.update(class_tv=np.maximum(by_class, 0).sum(1),
                    em_low=np.minimum(by_class.min(1), 0), em_high=np.maximum(by_class.max(1), 0))
        co._check((rows["class_tv"] <= rows["slot_tv"]).all(), "invalid quotient TV")
    numerator = {k: int(w @ v.astype(object)) for k, v in rows.items()}
    d = int(w.sum()) * den
    stats = dict(n=len(w), mass_denominator=den, denominator=str(d),
                 numerator={k: str(v) for k, v in numerator.items()},
                 nonzero={k: int(np.count_nonzero(v)) for k, v in rows.items()},
                 **{k: v / d for k, v in numerator.items()})
    return stats, {k: v / den for k, v in rows.items()}


def tv_caps(coefficients, denominator, *, normalized_answers=None, weights=None):
    """Exact grade-free bounds for any pre-pooled signed integer slot contrast.

    Return (JSONable weighted summary including exact fractions, private
    itemwise vectors in payoff units). Use 36*J for pooled fixed-law gains
    or differences of those gains. Optional labels must already be normalized.
    """
    n = len(coefficients)
    w = co._weight_integers(np.ones(n, int) if weights is None else weights, n)
    return _caps(coefficients, denominator, _classes(normalized_answers, n), w)


def seal(scores_by_condition, fit_result, *, normalized_answers=None, weights=None):
    """Seal all fixed-law gains and each condition pair's difference of gains.

    Pass an insertion-ordered mapping such as {"R": scores_R, "Q": scores_Q}.
    A single 4D score bank uses the key "single". Return (public receipt,
    private actions by condition). Within-item answer identities are shared
    across all provided conditions. No grades or reference answers accepted.
    """
    sources = (scores_by_condition if isinstance(scores_by_condition, Mapping)
               else {"single": scores_by_condition})
    co._check(len(sources) and all(isinstance(k, str) and k and "-" not in k for k in sources),
              "invalid condition names")
    receipts, actions = {}, {}
    for name, banks in sources.items():
        receipts[name], actions[name] = policies(banks, fit_result)
    first = next(iter(receipts.values()))
    n, den = first["n"], first["denominator"]
    co._check(all(v["n"] == n and v["denominator"] == den for v in receipts.values()),
              "unaligned judge conditions")
    w = co._weight_integers(np.ones(n, int) if weights is None else weights, n)
    classes = _classes(normalized_answers, n)
    caps = {}
    for left, right in [(k, None) for k in sources] + list(combinations(sources, 2)):
        label = left if right is None else left + "-" + right
        caps[label] = {}
        for k in TARGETS:
            c = actions[left][k] - actions[left]["uniform"]
            if right is not None:
                c -= actions[right][k] - actions[right]["uniform"]
            stats, _ = _caps(c, den, classes, w)
            # Per-law sharp departure applies to any [0,1] assignment. The
            # TV maximizer chooses positive-mass slots as the correct ones.
            factor = 12 if k in TRIPLES else 3
            co._check((np.maximum(c, 0).sum((1, 2)) * factor <= den * (1 + (right is not None))).all(),
                      "fixed-law TV cap exceeded")
            caps[label][k] = stats
    result = dict(schema=SCHEMA, fit=_digest(fit_result), denominator=den,
                  condition_order=list(sources), conditions=receipts, caps=caps,
                  weights=_digest([str(v) for v in w]),
                  classes=None if classes is None else _fingerprint(classes, "<i4"))
    return result, actions
