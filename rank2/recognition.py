"""Pure pre-grade actions and paired analyses for the direct-answer control.

Supply one bank in historical priority order, with aligned judge columns.
No model calls, scoring, archive access, confidence intervals or I/O here.
See recognition.md for keys, units, cost accounting and compatibility proofs.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np


SCHEMA = "recognition-1"
SMALL = 4
RIVALS = ("q", "solve_e", "solve_q", "H", "learned", "match_e", "match_eq")


def _check(ok, msg):
    if not ok:
        raise ValueError(msg)


def _array(x, shape, name, kind="biuf"):
    a = np.asarray(x)
    _check(not np.ma.isMaskedArray(x) and a.shape == shape and a.dtype.kind in kind
           and np.isfinite(a).all(), f"invalid {name}")
    return a


def _strings(x, shape):
    a = np.asarray(x, object)
    _check(not np.ma.isMaskedArray(x) and a.shape == shape and all(
        isinstance(t, str) for t in a.flat), "invalid response array")
    return a


def _at(y, ids):
    """Same grade row across judges. A missing action (-1) receives zero."""
    return np.where(ids < 0, 0., y[np.arange(len(y))[:, None], ids])


def _top(score, allowed=None):
    """Highest score through every prefix. Earliest wins ties, -1 if absent."""
    a = score if allowed is None else np.where(allowed, score, -np.inf)
    best = np.maximum.accumulate(a, axis=2)
    new = np.empty(a.shape, bool)
    new[:, :, 0] = np.isfinite(a[:, :, 0])
    new[:, :, 1:] = a[:, :, 1:] > best[:, :, :-1]
    return np.maximum.accumulate(np.where(new, np.arange(a.shape[2]), -1), axis=2)


def _match(p, marked):
    """Whether each judge's selected slot is marked."""
    return np.take_along_axis(marked, p[:, :, None], axis=2)[:, :, 0]


def _first(mask, backup):
    return np.where(mask.any(2), mask.argmax(2), backup)


@dataclass(frozen=True)
class Actions:
    """Private choices are original columns of the already priority-sorted bank."""
    n: int
    k: int
    tags: tuple
    picks: dict
    marked: np.ndarray
    fixed_path: np.ndarray
    evidence_path: np.ndarray
    stats: dict
    receipt: dict


def _digest(n, k, tags, picks, marked, fixed_path, evidence_path, stats):
    h = hashlib.sha256()
    def feed(x):
        h.update(json.dumps(x, separators=(",", ":"), ensure_ascii=True).encode()+b"\n")
    feed([SCHEMA, n, k, tags])
    def add(name, mat):
        dtype = "u1" if mat.dtype.kind == "b" else "<i4"
        feed([name, mat.shape, dtype])
        h.update(np.ascontiguousarray(mat, dtype=dtype).tobytes())
    add("marked", marked)
    add("fixed", fixed_path)
    add("evidence", evidence_path)
    for w in (SMALL, k):
        for name, a in sorted(picks[w].items()):
            add(f"{w}/pick/{name}", a)
        for name, a in sorted(stats[w].items()):
            add(f"{w}/stat/{name}", a)
    return h.hexdigest()


def _verify(a):
    _check(isinstance(a, Actions) and a.receipt["schema"] == SCHEMA
           and a.receipt["n"] == a.n and a.receipt["k"] == a.k and list(a.tags) == a.receipt["tags"]
           and a.receipt["sha256"] == _digest(a.n, a.k, a.tags, a.picks, a.marked, a.fixed_path,
                                              a.evidence_path, a.stats), "changed action record")


def fit(scores_q, scores_e, answers, direct_q, direct_e, fallback, *, normalize, tags):
    """Freeze choices from masked assessment inputs. No grading or fitting here.

    The generator axis must already be in historical priority order. Use Q/E as
    local aliases for the two information arms in the current comparison.
    """
    _check(not isinstance(tags, (str, set, frozenset, bytes)), "ordered judges required")
    tags = tuple(tags)
    _check(len(tags) == 3 and all(isinstance(t, str) and t and ":" not in t for t in tags)
           and len(set(tags)) == 3, "expected three distinct judge tags")
    _check(np.ndim(scores_q) == 3, "expected n by three by k")
    n, j, k = np.shape(scores_q)
    _check(n > 0 and j == 3 and k > SMALL and set(fallback) == {SMALL, k}, "bad widths or roster")
    sq = _array(scores_q, (n, j, k), "Q scores", "iuf")
    se = _array(scores_e, (n, j, k), "E scores", "iuf")
    a = _strings(answers, (n, k))
    q, e = _strings(direct_q, (n, j)), _strings(direct_e, (n, j))
    # Each normalized class gets one code per question. Preserve the distinction
    # between a raw blank and a nonblank normalized to zero for NQ diagnostics.
    raw = np.column_stack((a, q, e))
    classes = np.empty(raw.shape, int)
    blank = np.empty(raw.shape, bool)
    for i, row in enumerate(raw):
        ids = {"": 0}
        for slot, text in enumerate(row):
            s = normalize(text)
            _check(isinstance(s, str), "normalizer must return a string")
            classes[i, slot] = ids.setdefault(s, len(ids))
            blank[i, slot] = not text.strip()
    candidates = classes[:, None, :k]
    qid, eid = classes[:, k:k+j], classes[:, k+j:]
    hit_q = candidates == qid[:, :, None]
    hit_e = candidates == eid[:, :, None]
    marks = hit_e | hit_q
    collision = ((hit_e & (blank[:, None, :k] != blank[:, k+j:, None])) |
                 (hit_q & (blank[:, None, :k] != blank[:, k:k+j, None])))
    raw_q, raw_e = _top(sq), _top(se)
    fixed, non_e = _top(sq, ~marks), _top(se, ~marks)
    stats, picks = {}, {}
    for w in (SMALL, k):
        fb = _array(fallback[w], (n,), "fallback", "iu")
        _check(np.all((fb >= 0) & (fb < w)), "fallback outside current width")
        base = np.broadcast_to(fb.astype(int)[:, None], (n, j))
        mq, me, m = hit_q[:, :, :w], hit_e[:, :, :w], marks[:, :, :w]
        p = picks[w] = dict(q=raw_q[:, :, w-1], e=raw_e[:, :, w-1],
                            nonmatch_q=fixed[:, :, w-1], nonmatch_e=non_e[:, :, w-1],
                            H=np.zeros((n, j), int), learned=base,
                            match_e=_first(me, base), match_eq=_first(me, _first(mq, base)))
        eligible = (~m).any(2)
        _check(np.array_equal(p["nonmatch_e"] >= 0, eligible) and
               np.array_equal(p["nonmatch_q"] >= 0, eligible), "inconsistent exclusion")
        emarked = _match(p["e"], m)
        stats[w] = dict(eligible=eligible, eligible_slots=(~m).sum(2), union=m.any(2),
                        union_slots=m.sum(2), matched_q=mq.any(2), matched_e=me.any(2),
                        matched_both=mq.any(2) & me.any(2), overlap_slots=(mq & me).sum(2),
                        q_slots=mq.sum(2), e_slots=me.sum(2), direct_agree=qid == eid,
                        q_marked=_match(p["q"], m), e_marked=emarked,
                        e_matches_own=_match(p["e"], me), q_matches_own=_match(p["q"], mq),
                        e_reachable=emarked | (p["e"] == p["nonmatch_q"]),
                        blank_collision=collision[:, :, :w].any(2),
                        marked_empty=(m & (candidates[:, :, :w] == 0)).any(2),
                        nonmatch_changed=eligible & (p["nonmatch_e"] != p["nonmatch_q"]),
                        nonmatch_class_changed=eligible & (
                            _at(classes, p["nonmatch_e"]) != _at(classes, p["nonmatch_q"])))
    digest = _digest(n, k, tags, picks, marks, fixed, raw_e, stats)
    counts = {str(w): {name: int(x.sum()) for name, x in d.items()} for w, d in stats.items()}
    receipt = dict(schema=SCHEMA, n=n, k=k, tags=list(tags), sha256=digest, counts=counts)
    return Actions(n, k, tags, picks, marks, fixed, raw_e, stats, receipt)

def _extrema(cells, y):
    """Return +infinity and -infinity on empty supports, for min/max unions."""
    return (np.min(np.where(cells, y[:, None, :], np.inf), axis=2),
            np.max(np.where(cells, y[:, None, :], -np.inf), axis=2))


def _pair(a, y, supports, levels):
    """Exact expansion extrema at both widths under a single ranking."""
    full = supports[a.k]
    stay = full[:, :, :SMALL]
    entrant = full[:, :, SMALL:]
    lo, hi = _extrema(entrant, y[:, SMALL:])
    gain_lo = np.minimum(lo-levels[SMALL]["upper"], np.where(stay.any(2), 0., np.inf))
    gain_hi = np.maximum(hi-levels[SMALL]["lower"], np.where(stay.any(2), 0., -np.inf))
    _check(np.isfinite(gain_lo).all() and np.all(gain_lo <= gain_hi), "empty expansion range")
    small_y, full_y = levels[SMALL]["e"], levels[a.k]["e"]
    good_s = (supports[SMALL] & (y[:, None, :SMALL] == small_y[:, :, None])).any(2)
    same = (stay & (y[:, None, :SMALL] == small_y[:, :, None])).any(2) & (small_y == full_y)
    move = (entrant & (y[:, None, SMALL:] == full_y[:, :, None])).any(2) & good_s
    return gain_lo, gain_hi, same | move


def _paths(a, y):
    """Track whether the actual E trajectory can be matched at every prefix."""
    slot = np.ones((a.n, 3), bool)
    for j in range(SMALL-1, a.k):
        fixed_id = a.fixed_path[:, :, j]
        eid = a.evidence_path[:, :, j]
        target = _at(y, eid)
        fixed_match = (fixed_id >= 0) & (_at(y, fixed_id) == target)
        slot &= (eid == fixed_id) | _match(eid, a.marked)
        if j == SMALL-1:
            f = fixed_match
            m = (a.marked[:, :, :SMALL] & (y[:, None, :SMALL] == target[:, :, None])).any(2)
        else:
            alive = f | m
            f = np.where(fixed_id == j, alive, f) & fixed_match
            m = ((m & (previous == target)) |
                 (alive & a.marked[:, :, j] & (y[:, j, None] == target)))
        previous = target
    return slot, f | m


def _grade(x, shape, binary):
    x = _array(x, shape, "grades").astype(float)
    _check(np.all((x >= 0) & (x <= 1)), "grade outside unit range")
    if binary:
        _check(np.isin(x, (0., 1.)).all(), "nonbinary grade supplied for EM")
    return x


def values(actions, y, y_direct_q, y_direct_e, *, binary=True):
    """Flat paired vectors in grade units. Keep all arrays private.

    For w in (4,k), rows[f"{w}/nonmatch"] is E minus Q after removing both
    proposal classes. Rows without remaining candidates contribute zero.
    Append :tag for separate judge vectors. Use binary=False for partial credit.
    """
    _verify(actions)
    a = actions
    y = _grade(y, (a.n, a.k), binary)
    dq = _grade(y_direct_q, (a.n, 3), binary)
    de = _grade(y_direct_e, (a.n, 3), binary)
    levels, supports, out = {}, {}, {}

    def emit(key, data):
        v = np.asarray(data, dtype=float)
        _check(v.shape == (a.n, 3) and np.isfinite(v).all(), "invalid result "+key)
        out[key] = v.mean(1)
        for j, tag in enumerate(a.tags):
            out[key+":"+tag] = v[:, j]

    if binary:
        both_wrong = (de == 0) & (dq == 0)
        emit("both_wrong", both_wrong)
    for w in (SMALL, a.k):
        p = a.picks[w]
        v = {name: _at(y, ids) for name, ids in p.items()}
        v.update(solve_q=dq, solve_e=de)
        v["nonmatch"] = v["nonmatch_e"]-v["nonmatch_q"]
        v["restore_q"] = v["q"]-v["nonmatch_q"]
        v["restore_e"] = v["e"]-v["nonmatch_e"]
        v["restoration"] = v["restore_e"]-v["restore_q"]
        if binary:
            v["nonmatch_both_wrong"] = v["nonmatch"]*both_wrong
            v["eligible_both_wrong"] = both_wrong & a.stats[w]["eligible"]
        for rival in RIVALS:
            v["e-"+rival] = v["e"]-v[rival]
        reachable = a.marked[:, :, :w] | (np.arange(w) == p["nonmatch_q"][:, :, None])
        supports[w] = reachable
        lo, hi = _extrema(reachable, y[:, :w])
        v["lower"], v["upper"] = lo, hi
        v["augmented_upper"] = np.maximum(hi, np.maximum(de, dq))
        v["e-upper"] = v["e"]-hi
        v["e-augmented_upper"] = v["e"]-v["augmented_upper"]
        v["unreachable_gain"] = np.maximum(0., v["e-upper"])
        v["avoidable_loss"] = np.maximum(0., -v["e-upper"])
        _check(np.all(lo <= v["q"]) and np.all(v["q"] <= hi), "Q must be admissible")
        levels[w] = v
        for name, mat in {**a.stats[w], **v}.items():
            emit(f"{w}/{name}", mat)

    d = {key: levels[a.k][key]-levels[SMALL][key] for key in
         ("q", "e", "learned", "match_e", "match_eq", "nonmatch", "restoration",
          *("e-"+name for name in RIVALS))}
    d["lower"], d["upper"], joint = _pair(a, y, supports, levels)
    d["e-upper"] = d["e"]-d["upper"]
    d["e-lower"] = d["e"]-d["lower"]
    d["interaction_lower"] = d["lower"]-d["q"]
    d["interaction_upper"] = d["upper"]-d["q"]
    for key, mat in d.items():
        emit("delta/"+key, mat)
    joint_slot = a.stats[SMALL]["e_reachable"] & a.stats[a.k]["e_reachable"]
    path_slot, path_grade = _paths(a, y)
    _check(np.all(~path_slot | joint_slot) and np.all(~path_grade | joint)
           and np.all(~joint_slot | joint) and np.all(~path_slot | path_grade),
           "inconsistent path results")
    emit("joint_slot", joint_slot)
    emit("path_slot", path_slot)
    emit("joint_grade", joint)
    emit("path_grade", path_grade)
    if binary:
        # A marker for the binary six-bound diagnostic, not a constant column.
        emit("joint_fail_both_wrong", (~joint) & both_wrong)
    return out


def _weights(n, weights):
    if weights is None:
        return np.full(n, 1./n)
    w = _array(weights, (n,), "weights").astype(float)
    _check(np.all(w >= 0.) and 0 < w.sum() < np.inf, "expected positive weight sum")
    return w/w.sum()


def compatibility(rows, k, weights=None, *, tag=None):
    """Sharp simultaneous two-width feasibility allowing mixtures for EM."""
    suffix = "" if tag is None else ":"+tag
    _check("both_wrong"+suffix in rows, "aggregate criterion requires binary EM")
    w = _weights(len(rows["joint_grade"]), weights)
    def avg(key):
        return float(w @ rows[key+suffix])
    bands = {}
    for key in ("4", str(k), "delta"):
        lo, target, hi = [avg(key+"/"+name) for name in ("lower", "e", "upper")]
        bands[key] = dict(lower=lo, upper=hi, observed=target,
                          compatible=bool(lo-1e-12 <= target <= hi+1e-12))
    return dict(compatible=all(v["compatible"] for v in bands.values()), bands=bands,
                joint_slot=avg("joint_slot"), joint_grade=avg("joint_grade"),
                path_slot=avg("path_slot"), path_grade=avg("path_grade"))


def conditional(rows, width, weights=None, *, tag=None):
    """Contrast conditional on a remaining slot. A zero denominator gives None."""
    w = _weights(len(rows["joint_grade"]), weights)
    suffix = "" if tag is None else ":"+tag
    def avg(name):
        return float(w @ rows[f"{width}/{name}"+suffix])
    mass = avg("eligible")
    return dict(eligible=mass, nonmatch=avg("nonmatch")/mass if mass else None,
                nonmatch_e=avg("nonmatch_e")/mass if mass else None,
                nonmatch_q=avg("nonmatch_q")/mass if mass else None)

def chain_bounds(scores_q, marked, y, coefficients, widths=None):
    """Min/max of a linear combination of grades on one nested sequence.

    Candidates occur in admission order. A width of w admits columns 0,...,w-1.
    Ties are broken by column. For binary y there are at most three states.
    """
    n = len(scores_q)
    score = _array(scores_q, (n,), "scalar priorities", "iuf")
    mask = _array(marked, (n,), "marked", "b")
    grade = _grade(y, (n,), False)
    widths = tuple(range(1, n+1)) if widths is None else tuple(widths)
    _check(widths and all(type(w) is int or isinstance(w, np.integer) for w in widths)
           and 0 < widths[0] and widths[-1] <= n and sorted(set(widths)) == list(widths),
           "expected increasing positive widths")
    c = _array(coefficients, (len(widths),), "contrast").astype(float)
    # None denotes the current fixed winner. Other keys are marked grades.
    prev, start, best = {}, 0, None
    for stop, weight in zip(widths, c):
        lo = min((p[0] for p in prev.values()), default=0.)
        hi = max((p[1] for p in prev.values()), default=0.)
        new = set()
        old = best
        for idx in range(start, stop):
            if mask[idx]:
                new.add(grade[idx])
            elif best is None or score[idx] > score[best]:
                best = idx
        if best != old:
            new.add(None)
        states = {}
        for key in new | prev.keys():
            # A fresh record of this grade accepts every predecessor. The
            # aggregate interval already includes staying in the same state.
            left, right = (lo, hi) if key in new else prev[key]
            term = weight*(grade[best] if key is None else key)
            states[key] = left+term, right+term
        prev, start = states, stop
    return float(min(x[0] for x in prev.values())), float(max(x[1] for x in prev.values()))


def _distinct(ids, eligible):
    """First eligible occurrence within a question, arm and judge."""
    # Sorting avoids a quadratic slot-pair tensor.
    ordered = np.argsort(ids, axis=2, kind="stable")
    sorted_ids = np.take_along_axis(ids, ordered, axis=2)
    yes = np.take_along_axis(eligible, ordered, axis=2)
    first = np.zeros_like(yes)
    seen = np.zeros(yes.shape[:2], bool)
    for j in range(ids.shape[2]):
        if j:
            seen &= sorted_ids[:, :, j] == sorted_ids[:, :, j-1]
        first[:, :, j] = yes[:, :, j] & ~seen
        seen |= yes[:, :, j]
    out = np.empty_like(first)
    np.put_along_axis(out, ordered, first, axis=2)
    return out


def costs(actions, *, refs_q=None, refs_e=None, lengths_q=None, lengths_e=None,
          input_q=None, input_e=None, output_q=None, output_e=None,
          bank_input=None, bank_output=None, weights=None, tag=None):
    """JSON-ready mean calls and token exposures, pooled or one tag.

    Supply refs and raw input lengths for each verdict (n,3,k), direct input
    lengths and generated lengths (n,3), and generator input/output (n,k).
    Missing data fields are omitted, never imputed from normalized equality.
    """
    _verify(actions)
    a = actions
    n, k = a.n, a.k
    w = _weights(n, weights)
    j = None if tag is None else a.tags.index(tag)
    def avg(x):
        return float(w @ (x.mean(1) if j is None else x[:, j]))

    def nums(x, tail, field):
        if x is None:
            return None
        z = _array(x, (n,)+tail, field, "iuf")
        _check(np.all(z >= 0), "negative token count")
        return z.astype(float)
    refs, lengths, inputs, outputs = {}, {}, {}, {}
    for label, ref, length, i, o in (("q", refs_q, lengths_q, input_q, output_q),
                                    ("e", refs_e, lengths_e, input_e, output_e)):
        refs[label] = None if ref is None else _array(ref, (n, 3, k), "token references", "iu")
        lengths[label] = nums(length, (3, k), "verdict tokens")
        inputs[label] = nums(i, (3,), "solution inputs")
        outputs[label] = nums(o, (3,), "solution outputs")
    bi = nums(bank_input, (k,), "bank inputs")
    bo = nums(bank_output, (k,), "bank outputs")
    result = {}
    for width in (SMALL, k):
        rec = result[str(width)] = {}
        for label in ("q", "e"):
            for exclude in (False, True):
                use = ~a.marked[:, :, :width] if exclude else np.ones((n, 3, width), bool)
                d = rec[("nonmatch_" if exclude else "")+label] = dict(
                    candidates=width, verdicts=avg(use.sum(2)), solves=2 if exclude else 0)
                h = refs[label]
                if h is not None:
                    first = _distinct(h[:, :, :width], use)
                    d["distinct_verdicts"] = avg(first.sum(2))
                z = lengths[label]
                if z is not None:
                    raw = z[:, :, :width]
                    token = np.minimum(raw, 8192)
                    d.update(verdict_input=avg((token*use).sum(2)),
                             unclipped_input=avg((raw*use).sum(2)))
                    if h is not None:
                        d["distinct_verdict_input"] = avg((token*first).sum(2))
                if exclude:
                    for side, token in (("input", inputs), ("output", outputs)):
                        if token["q"] is not None and token["e"] is not None:
                            d["solve_"+side] = avg(sum(
                                np.minimum(x, 8160) if side == "input" else x for x in token.values()))
        one = np.ones((n, 3))
        for policy, size, how in (("H", 1, {}), ("learned", width, {}),
                                  ("solve_q", 0, {"q": one}), ("solve_e", 0, {"e": one}),
                                  ("match_e", width, {"e": one}),
                                  ("match_eq", width, {"e": one, "q": ~a.stats[width]["matched_e"]})):
            d = rec[policy] = dict(candidates=size, verdicts=0, solves=sum(avg(z) for z in how.values()))
            for side, token in (("input", inputs), ("output", outputs)):
                if how and all(token[t] is not None for t in how):
                    d["solve_"+side] = avg(sum(how[t]*(np.minimum(token[t], 8160)
                                                       if side == "input" else token[t]) for t in how))
        for d in rec.values():
            for key, z in (("bank_input", bi), ("bank_output", bo)):
                if z is not None:
                    d[key] = float(w @ z[:, :d["candidates"]].sum(1))
    return result
