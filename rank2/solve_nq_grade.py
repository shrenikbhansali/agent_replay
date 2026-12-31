"""HELM Lite Natural Questions scoring, repeated on the authenticated legacy bank.

check_archived() validates all three metrics for both original generator banks.
grades(indices, answers) grades an ordered matrix of supplied response strings.
Indices are zero-based positions in the original 1,000-question stage.
No new response files or new study records are opened. The caller owns the
release gate for grading new predictions. See solve_nq_grade.md.
"""
from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import string

import numpy as np

from rank2 import helm_enroll as enrollment, helm_stage as stage


METRICS = ("exact_match", "quasi_exact_match", "f1_score")
_MODES = ("closedbook", "openbook_longans")
_N = 1000
_DELETE = str.maketrans("", "", string.punctuation)
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
_TOL = 1.e-12


def _check(test, message):
    if not test:
        raise ValueError(message)


def _ordered(values):
    _check(not isinstance(values, (Mapping, Set, str, bytes)) and not np.ma.isMaskedArray(values),
           "expected an ordered, unmasked collection")
    try:
        return tuple(values)
    except TypeError:
        raise ValueError("expected a collection") from None


def normalize(text: str) -> str:
    """HELM v0.4.0 text normalization. No Unicode compatibility fold."""
    _check(isinstance(text, str), "expected response text")
    return " ".join(_ARTICLES.sub(" ", text.lower().translate(_DELETE)).split())


def _one(answer, references):
    text = answer.strip()
    if not text:
        return 0., 0., 0.
    norm = normalize(text)
    words = set(norm.split())
    em = qem = f1 = 0.
    for raw, clean, tokens in references:
        if text == raw:
            em = 1.
        if norm == clean:
            qem = 1.
        hits = len(words & tokens)
        if hits:
            # Match nltk.metrics.scores.f_measure on sets with alpha = 1/2.
            p, r = hits/len(words), hits/len(tokens)
            f1 = max(f1, 1./(.5/p+.5/r))
    return em, qem, f1


def _prepared(refs):
    refs = _ordered(refs)
    _check(refs and all(isinstance(x, str) for x in refs), "expected correct reference strings")
    out = []
    for x in refs:
        clean = normalize(x)
        out.append((x.strip(), clean, set(clean.split())))
    return out


def _matrix(answers):
    rows = tuple(_ordered(v) for v in _ordered(answers))
    width = len(rows[0]) if rows else 0
    _check(width and all(len(row) == width and all(isinstance(a, str) for a in row) for row in rows),
           "expected a nonempty rectangular string matrix")
    return rows


def grade_strings(answers, references):
    """Pure scoring on supplied rows. Maximize each metric over its references."""
    rows = _matrix(answers)
    refs = _ordered(references)
    _check(len(rows) == len(refs), "reference alignment")
    result = np.empty((len(rows), len(rows[0]), 3), dtype=np.float64)
    for i, row in enumerate(rows):
        targets = _prepared(refs[i])
        cache = {a: _one(a, targets) for a in dict.fromkeys(row)}
        result[i] = [cache[a] for a in row]
    return {key: result[:, :, j].copy() for j, key in enumerate(METRICS)}


def _unique(items):
    d = dict(items)
    _check(len(d) == len(items), "duplicate JSON field")
    return d


def _parse(body):
    return json.loads(body, object_pairs_hook=_unique)


def _authority():
    if not __debug__:
        raise RuntimeError("enable assertions to authenticate archived inputs")
    old = stage.ROOT/"prereg/rank2_helm_forecast.json"
    report = stage.ROOT/"rank2/evidence/helm_assessment.json"
    _check(not old.is_symlink() and not report.is_symlink(), "unexpected symlink")
    raw, checked = old.read_bytes(), report.read_bytes()
    before, after = _parse(raw), _parse(checked)
    _check(before["sealed"] is True and after["forecast"] == stage.digest(raw)
           and before["pins"] == after["pins"], "unverified legacy HELM release")
    for p in (stage.MANIFEST, enrollment.MANIFEST, Path(stage.__file__), Path(enrollment.__file__)):
        rel = str(p.resolve().relative_to(stage.ROOT))
        _check(before["pins"][rel] == stage.sha(p), "changed legacy HELM inputs")
    return (dict(forecast=stage.digest(raw), assessment=stage.digest(checked)),
            (before["history"]["grades"], after["assessment"]["grades"]))


@dataclass(frozen=True)
class _Archive:
    pins: dict
    digests: tuple
    files: dict
    ids: tuple
    select: np.ndarray
    prompts: dict
    banks: dict


def _archive():
    pins, digests = _authority()
    _, ids = enrollment.enrollment()
    manifest = stage.check_manifest()
    q, context, complete, masks, banks = enrollment.read_banks()
    _check(tuple(stage.MODES) == _MODES and len(stage.MODELS) == 31
           and tuple(stage.METRICS) == tuple(manifest["metrics"]) == METRICS,
           "unexpected archived experiment")
    _check(ids["indices"] == list(range(_N)) and len(q) == _N and all(complete)
           and len(complete) == _N and ids["select"].count(True) == 333, "changed enrollment")
    for labels, rows in (("questions", q), ("passages", context)):
        _check(ids[labels] == [stage.identifier(x) for x in rows], "enrollment key mismatch")
    names = masks["c"]["ids"]
    _check(names == sorted(set(names)) == masks["o"]["ids"] and len(names) == _N, "ID alignment")
    prompts = {"c": q, "o": ["Passage: "+p+"\n\nQuestion: "+s for p, s in zip(context, q)]}
    _check(_authority()[0] == pins, "release changed")
    return _Archive(pins, digests, manifest["files"], tuple(names), np.array(ids["select"]),
                    prompts, banks)


def _load(a, mode, model, name):
    # Stage validates the fixed public object against the pinned GCS index.
    raw = stage.raw_path(mode, model, name)
    _check(not raw.is_symlink() and stage.sha(raw) == a.files[mode][model][name],
           "archived object hash mismatch")
    return _parse(stage.payload(mode, model, name))


def _references(a, view, mode, model):
    rows = _load(a, mode, model, "instances.json")
    keyed = {r["id"]: r for r in rows}
    _check(len(rows) == len(keyed) and set(keyed) == set(a.ids), "missing or duplicate instance")
    refs = []
    for i, name in enumerate(a.ids):
        r = keyed[name]
        _check(r["input"]["text"] == a.prompts[view][i] and r.get("perturbation") is None,
               "reference ID or question mismatch")
        texts = []
        for option in r["references"]:
            tags = option["tags"]
            _check(isinstance(tags, list) and all(isinstance(k, str) for k in tags), "reference tags")
            if "correct" in tags:
                s = option["output"]["text"]
                _check(isinstance(s, str) and stage.norm(s) != "[redacted]", "invalid reference")
                texts.append(s)
        _check(texts, "no correct reference")
        refs.append(tuple(sorted(texts)))
    return tuple(refs)


def grades(indices, answers):
    """Grade (n,m) new strings against the legacy reference texts, in caller order."""
    pos = _ordered(indices)
    rows = _matrix(answers)
    _check(len(pos) == len(rows) and all((type(j) is int or isinstance(j, np.integer))
           and 0 <= j < _N for j in pos), "expected original HELM row positions")
    pos = tuple(map(int, pos))
    _check(len(set(pos)) == len(pos), "duplicate HELM row position")
    a = _archive()
    refs = _references(a, "c", _MODES[0], stage.MODELS[0])
    _check(refs == _references(a, "o", _MODES[1], stage.MODELS[0]), "reference disagreement")
    result = grade_strings(rows, [refs[i] for i in pos])
    _check(_authority()[0] == a.pins, "release changed")
    return result

def _trials(a, mode, model, filename):
    index, status = stage.index_records(_load(a, mode, model, filename), set(a.ids))
    _check(status["usable"] == len(a.ids) and set(index) == set(a.ids)
           and status["duplicated"] == 0, "bad unperturbed trial alignment")
    return [index[name] for name in a.ids]


def _original(a, view, mode, model, j):
    predictions = _trials(a, mode, model, "display_predictions.json")
    stats = _trials(a, mode, model, "per_instance_stats.json")
    z = np.empty((len(a.ids), len(METRICS)), float)
    for i, (pred, row) in enumerate(zip(predictions, stats, strict=True)):
        _check(pred["predicted_text"] == a.banks[view][i][1][j], "display prediction drift")
        for col, metric in enumerate(METRICS):
            matches = [v for v in row["stats"] if v["name"]["name"] == metric]
            _check(len(matches) == 1 and type(matches[0]["count"]) in (int, float)
                   and matches[0]["count"] == 1, "bad archived metric count")
            value = matches[0]["mean"]
            _check(type(value) in (int, float) and 0 <= value <= 1
                   and (col == 2 or value in (0, 1)), "bad archived grade")
            z[i, col] = value
    return z


def _digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()


def check_archived():
    """Audit every legacy cell. Reject any grade difference above tolerance."""
    a = _archive()
    refs = None
    views = {}
    for view, mode in zip("co", _MODES, strict=True):
        columns = []
        for j, model in enumerate(stage.MODELS):
            texts = _references(a, view, mode, model)
            if refs is None:
                refs = texts
            _check(texts == refs, "correct reference sets differ across generators or views")
            columns.append(_original(a, view, mode, model, j))
        archived = np.stack(columns, axis=1)
        responses = [row[1] for row in a.banks[view]]
        recomputed = grade_strings(responses, refs)
        metrics = {}
        for j, key in enumerate(METRICS):
            actual = archived[:, :, j]
            for use, lock in zip((a.select, ~a.select), a.digests, strict=True):
                _check(_digest(actual[use]) == lock[view][key], "archived grade digest mismatch")
            diff = np.abs(actual-recomputed[key])
            tolerance = _TOL if key == "f1_score" else 0.
            bad = int(np.count_nonzero(diff > tolerance))
            if bad:
                raise ValueError(f"{mode} {key} differs on {bad} of {diff.size} archived slots")
            metrics[key] = dict(checked=int(diff.size), mismatches=bad,
                                max_abs_error=float(diff.max()), tolerance=tolerance)
        views[mode] = dict(metrics=metrics, blanks=sum(
            not x.strip() for row in responses for x in row),
            normalized_empty=sum(not normalize(x) for row in responses for x in row))
    _check(_authority()[0] == a.pins, "release changed")
    return dict(schema="solve-nq-grade-1", rows=len(a.ids), models=len(stage.MODELS),
                multi_reference=sum(len(r) > 1 for r in refs), views=views, **a.pins)
