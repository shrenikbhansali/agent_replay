"""HotpotQA answer-only EM and F1 on supplied strings or one authorized side.

The caller owns the forecast gate, output parsing and response alignment.
grades() takes original validation Parquet row numbers in caller order.
No printing, caching, output files, support grades or model calls.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Set
import re
import string

import numpy as np


_COUNT = 7405
_ARTICLE = re.compile(r"\b(?:a|an|the)\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)
_ATOMIC = frozenset(("yes", "no", "noanswer"))


def normalize(text: str) -> str:
    """Official answer normalization, including deletion of ASCII punctuation."""
    if not isinstance(text, str):
        raise TypeError("expected a string")
    stripped = text.lower().translate(_PUNCTUATION)
    return " ".join(_ARTICLE.sub(" ", stripped).split())


def score(prediction: str, reference: str) -> tuple[int, float]:
    """Official answer EM and token F1 for a single present answer."""
    p, r = normalize(prediction), normalize(reference)
    em = int(p == r)
    if not em and (p in _ATOMIC or r in _ATOMIC):
        return 0, 0.
    tokens, ref = p.split(), r.split()
    counts = Counter(ref)
    matches = sum(min(n, counts[word]) for word, n in Counter(tokens).items())
    if not matches:
        return em, 0.
    # Match reference floating-point operation order, even when EM is zero.
    precision, recall = matches / len(tokens), matches / len(ref)
    return em, (2 * precision * recall) / (precision + recall)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _ordered(values):
    _check(not isinstance(values, (str, bytes, Mapping, Set)), "expected an ordered collection")
    try:
        return tuple(values)
    except TypeError:
        raise ValueError("expected an ordered collection") from None


def _matrix(answers):
    if isinstance(answers, np.ndarray):
        _check(answers.ndim == 2 and not np.ma.isMaskedArray(answers), "expected an unmasked matrix")
    rows = tuple(_ordered(row) for row in _ordered(answers))
    width = len(rows[0]) if rows else (answers.shape[1] if isinstance(answers, np.ndarray) else 0)
    _check((not rows or width > 0) and all(
        len(row) == width and all(isinstance(x, str) for x in row) for row in rows),
        "expected rectangular nonempty rows of response strings")
    return rows, width


def _grade(rows, width, refs):
    _check(len(rows) == len(refs) and all(isinstance(r, str) for r in refs),
           "expected one reference string per row")
    em = np.empty((len(rows), width), dtype=np.float64)
    f1 = np.empty_like(em)
    for i, (row, ref) in enumerate(zip(rows, refs)):
        for j, text in enumerate(row):
            em[i, j], f1[i, j] = score(text, ref)
    _check(((em == 0.) | (em == 1.)).all() and ((f1 >= 0.) & (f1 <= 1.)).all(),
           "grade outside expected range")
    return {"em": em, "f1": f1}


def grade_strings(answers, references) -> dict[str, np.ndarray]:
    """Pure n-by-k grading against n supplied strings, no archive access."""
    return _grade(*_matrix(answers), _ordered(references))


def _stage():
    from rank2 import hotpot_stage
    return hotpot_stage


def _enrollment():
    from rank2 import hotpot_enroll
    return hotpot_enroll.read()


def _dataset(path):
    import pyarrow.dataset as ds
    return ds.dataset(path, format="parquet")


def _project(indices, history):
    _, panel = _enrollment()  # Only the tightened enrollment authorizes a side.
    enrolled, assigned = panel["indices"], panel["select"]
    _check(len(enrolled) == len(assigned)
           and all(type(j) is int and 0 <= j < _COUNT for j in enrolled)
           and enrolled == sorted(set(enrolled))
           and all(type(h) is bool for h in assigned), "invalid enrollment")
    valid = {j: pos for pos, j in enumerate(enrolled) if assigned[pos] is history}
    _check(all(j in valid for j in indices), "row outside requested side")
    stage = _stage()
    stage.check_raw()
    if "questions" in panel:
        _check(len(panel["questions"]) == len(enrolled), "invalid enrolled metadata")
        expected = [panel["questions"][valid[j]] for j in indices]
    else:
        # Compact enrollments may keep the question strings in the prior
        # masked stage. Use only its question mapping, never its old split.
        _, original = stage.read()
        by_index = dict(zip(original["indices"], original["questions"], strict=True))
        _check(all(j in by_index for j in indices), "missing masked question")
        expected = [by_index[j] for j in indices]
    _check(all(isinstance(q, str) and q.strip() for q in expected), "invalid enrolled question")

    # No whole-column conversion. The scanner receives the exact requested
    # indices. Parquet pages can contain other rows internally in Arrow.
    dataset = _dataset(stage.RAW)
    _check(dataset.count_rows() == _COUNT, "unexpected source size")
    table = dataset.take(list(indices), columns=["question", "answer"], use_threads=False)
    _check(table.num_rows == len(indices) and table.column_names == ["question", "answer"],
           "unexpected projection")
    _check(table.column("question").to_pylist() == expected, "projected question mismatch")
    stage.check_raw()
    return table.column("answer").to_pylist()


def grades(indices, answers, *, history: bool) -> dict[str, np.ndarray]:
    """Grade a distinct subset of original validation indices from one side.

    Use history=True for enrolled history and False for authorized assessment.
    Supply n rows, each with k present responses, in the same order as indices.
    Returns em and f1 float64 arrays of shape (n, k). Caller controls the lock.
    """
    if not __debug__:
        raise RuntimeError("enable assertions for stage authentication")
    _check(type(history) is bool, "specify one side with a boolean")
    rows, width = _matrix(answers)
    requested = _ordered(indices)
    _check(len(requested) == len(rows) and all(
        (type(i) is int or isinstance(i, np.integer)) and 0 <= i < _COUNT for i in requested),
        "expected one original integer row number per question")
    requested = tuple(int(i) for i in requested)
    _check(len(set(requested)) == len(requested), "duplicate requested row")
    refs = _project(requested, history) if requested else []
    return _grade(rows, width, refs)
